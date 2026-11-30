"""End-to-end plug-and-play tests for the vLLM V1 general plugin and OutputProcessor hooks."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import enum
import importlib
import json
import sys
import tomllib
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from repetition_monitor.config import FINISH_REASON, MonitorConfig, STOP_REASON
from repetition_monitor.vllm_plugin import install_on_class, register, reset
from repetition_monitor.vllm_plugin.output_processor import _CTX_ATTR

_FINISH_REASON_STRINGS = ("stop", "length", "abort", "error", "repetition")


class FinishReason(enum.IntEnum):
    STOP = 0
    LENGTH = 1
    ABORT = 2
    ERROR = 3
    REPETITION = 4

    def __str__(self) -> str:
        return _FINISH_REASON_STRINGS[self.value]


class SlotsDetokenizer:
    """Mimics vLLM's FastIncrementalDetokenizer using __slots__ (no __dict__)."""

    __slots__ = ("token_ids", "output_text", "_stop_at_len", "_stop_str")

    def __init__(self, stop_at_len: Optional[int] = None, stop_str: Optional[str] = None) -> None:
        self.token_ids: List[int] = []
        self.output_text: str = ""
        self._stop_at_len = stop_at_len
        self._stop_str = stop_str

    @property
    def output_token_ids(self) -> List[int]:
        return self.token_ids

    def num_output_tokens(self) -> int:
        return len(self.token_ids)

    def get_next_output_text(self, finished: bool, delta: bool) -> str:
        return self.output_text

    def update(self, new_token_ids: List[int], stop_terminated: bool) -> Optional[str]:
        if not new_token_ids:
            return None
        self.token_ids.extend(new_token_ids)
        self.output_text += f"[{len(new_token_ids)}]"
        if self._stop_at_len is not None and len(self.token_ids) >= self._stop_at_len:
            return self._stop_str
        return None


@dataclass
class FakeRequestOutput:
    request_id: str
    finished: bool
    finish_reason: Optional[str]
    stop_reason: Optional[str]
    token_ids: List[int]


@dataclass
class FakeOutputProcessorOutput:
    request_outputs: List[FakeRequestOutput]
    reqs_to_abort: List[str]


@dataclass
class FakeEngineCoreOutput:
    request_id: str
    new_token_ids: List[int]
    finish_reason: Optional[str] = None
    stop_reason: Optional[str] = None

    @property
    def finished(self) -> bool:
        return self.finish_reason is not None


class FakeRequestState:
    def __init__(
        self,
        request_id: str,
        detokenizer: Any,
        *,
        external_req_id: Optional[str] = None,
        queue: Optional[List[FakeRequestOutput]] = None,
    ) -> None:
        self.request_id = request_id
        self.detokenizer = detokenizer
        self.external_req_id = external_req_id
        self.queue = queue
        self.errors: List[Exception] = []

    def _new_completion_output(
        self,
        token_ids: List[int],
        finish_reason: Optional[FinishReason],
        stop_reason: Optional[str],
    ) -> FakeRequestOutput:
        finished = finish_reason is not None
        return FakeRequestOutput(
            self.request_id,
            finished,
            str(finish_reason) if finished else None,
            stop_reason if finished else None,
            token_ids,
        )


@dataclass
class FakeEngineCoreRequest:
    request_id: str
    external_req_id: Optional[str] = None
    pooling: bool = False
    stop_at_len: Optional[int] = None
    stop_str: Optional[str] = None
    queue: Optional[List[FakeRequestOutput]] = None


class FakeOutputProcessor:
    """Mirrors vLLM V1 OutputProcessor control flow for AsyncLLM and LLMEngine."""

    def __init__(self, tokenizer: Any, *, log_stats: bool = False) -> None:
        self.tokenizer = tokenizer
        self.log_stats = log_stats
        self.request_states: dict[str, FakeRequestState] = {}
        self.external_req_ids: defaultdict[str, List[str]] = defaultdict(list)
        self.stats_finished: dict[FinishReason, int] = {r: 0 for r in FinishReason}

    def _update_stats_from_finished(
        self,
        req_state: FakeRequestState,
        finish_reason: FinishReason,
        iteration_stats: Any = None,
    ) -> None:
        assert isinstance(finish_reason, FinishReason)
        self.stats_finished[finish_reason] += 1

    def add_request(self, request: FakeEngineCoreRequest) -> None:
        detok = None if request.pooling else SlotsDetokenizer(request.stop_at_len, request.stop_str)
        state = FakeRequestState(
            request.request_id,
            detok,
            external_req_id=request.external_req_id,
            queue=request.queue,
        )
        self.request_states[request.request_id] = state
        if request.external_req_id:
            self.external_req_ids[request.external_req_id].append(request.request_id)

    def process_outputs(self, engine_core_outputs: List[FakeEngineCoreOutput]) -> FakeOutputProcessorOutput:
        request_outputs: List[FakeRequestOutput] = []
        reqs_to_abort: List[str] = []
        for eco in engine_core_outputs:
            req_id = eco.request_id
            req_state = self.request_states.get(req_id)
            if req_state is None:
                continue
            finish_reason = eco.finish_reason
            stop_reason = eco.stop_reason
            if req_state.detokenizer is not None:
                stop_string = req_state.detokenizer.update(eco.new_token_ids, finish_reason == FinishReason.STOP)
                if stop_string:
                    finish_reason = FinishReason.STOP
                    stop_reason = stop_string
                out_ids = list(req_state.detokenizer.output_token_ids)
                _ = req_state.detokenizer.get_next_output_text(finish_reason is not None, True)
                ro = req_state._new_completion_output(out_ids, finish_reason, stop_reason)
            else:
                out_ids = list(eco.new_token_ids)
                finished = finish_reason is not None
                ro = FakeRequestOutput(req_id, finished, str(finish_reason) if finished else None, stop_reason, out_ids)

            finished = ro.finished
            if req_state.queue is not None:
                req_state.queue.append(ro)
            else:
                request_outputs.append(ro)

            if finished:
                self.request_states.pop(req_id, None)
                if req_state.external_req_id and req_id in self.external_req_ids[req_state.external_req_id]:
                    self.external_req_ids[req_state.external_req_id].remove(req_id)
                    if not self.external_req_ids[req_state.external_req_id]:
                        del self.external_req_ids[req_state.external_req_id]
                if not eco.finished:
                    reqs_to_abort.append(req_id)
                self._update_stats_from_finished(req_state, finish_reason)

        return FakeOutputProcessorOutput(request_outputs=request_outputs, reqs_to_abort=reqs_to_abort)

    def abort_requests(self, request_ids) -> List[str]:
        aborted: List[str] = []
        for rid in request_ids:
            st = self.request_states.pop(rid, None)
            if st is not None:
                aborted.append(rid)
                if st.external_req_id and rid in self.external_req_ids[st.external_req_id]:
                    self.external_req_ids[st.external_req_id].remove(rid)
                    if not self.external_req_ids[st.external_req_id]:
                        del self.external_req_ids[st.external_req_id]
            elif child_ids := self.external_req_ids.pop(rid, []):
                for cid in child_ids:
                    if self.request_states.pop(cid, None) is not None:
                        aborted.append(cid)
        return aborted

    def propagate_error(self, exc: Exception) -> None:
        for st in self.request_states.values():
            st.errors.append(exc)


def _make_processor_cls():
    class Proc(FakeOutputProcessor):
        pass

    return Proc


def _fake_vllm_tokenizer():
    vocab = {f"Ġt{i}": i for i in range(300)}
    vocab["</think>"] = 300
    vocab["<tool_call>"] = 301
    vocab["</tool_call>"] = 302

    class _Inner:
        all_special_ids = [300, 301, 302]

        def get_vocab(self):
            return vocab

    class _CachedVllmWrapper:
        def __init__(self) -> None:
            self.tokenizer = _Inner()
            self.all_special_ids = [300, 301, 302]

    return _CachedVllmWrapper()


def _loop_seq(period: int = 40, repeats: int = 8) -> List[int]:
    return np.tile(np.random.default_rng(7).integers(0, 250, size=period), repeats).tolist()


def test_pyproject_declares_vllm_general_plugins_entry_point():
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    eps = data["project"]["entry-points"]["vllm.general_plugins"]
    assert eps["repetition_monitor"] == "repetition_monitor.vllm_plugin:register"


def test_register_off_adds_zero_meta_path_hooks(monkeypatch):
    reset()
    monkeypatch.setenv("REP_MONITOR_MODE", "off")
    before = list(sys.meta_path)
    try:
        assert register() is False
        assert list(sys.meta_path) == before
    finally:
        reset()


def test_post_import_patcher_hooks_lazy_vllm_module(tmp_path, monkeypatch):
    reset()
    pkg = tmp_path / "vllm" / "v1" / "engine"
    pkg.mkdir(parents=True)
    for d in (tmp_path / "vllm", tmp_path / "vllm" / "v1", pkg):
        (d / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "output_processor.py").write_text(
        "class OutputProcessor:\n"
        "    def __init__(self, tokenizer):\n"
        "        self.tokenizer = tokenizer\n"
        "        self.request_states = {}\n"
        "    def add_request(self, req): pass\n"
        "    def process_outputs(self, outs): return outs\n",
        encoding="utf-8",
    )

    saved_mods = {k: v for k, v in sys.modules.items() if k == "vllm" or k.startswith("vllm.")}
    for k in list(saved_mods):
        sys.modules.pop(k, None)
    monkeypatch.syspath_prepend(str(tmp_path))

    try:
        assert register(config=MonitorConfig(mode="intercept")) is True
        assert any(getattr(f, "target", None) == "vllm.v1.engine.output_processor" for f in sys.meta_path)

        mod = importlib.import_module("vllm.v1.engine.output_processor")
        assert not any(getattr(f, "target", None) == "vllm.v1.engine.output_processor" for f in sys.meta_path)

        proc = mod.OutputProcessor(_fake_vllm_tokenizer())
        ctx = getattr(proc, _CTX_ATTR)
        assert ctx is not None and ctx.service.bundle.vocab_size == 303
        ctx.service.close()
    finally:
        reset()
        for k in list(sys.modules):
            if k == "vllm" or k.startswith("vllm."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_mods)


def test_intercept_reuses_native_stop_string_and_reqs_to_abort():
    cls = _make_processor_cls()
    install_on_class(cls, config=MonitorConfig(mode="intercept"))
    proc = cls(_fake_vllm_tokenizer())
    ctx = getattr(proc, _CTX_ATTR)
    assert ctx is not None

    async_queue: List[FakeRequestOutput] = []
    proc.add_request(FakeEngineCoreRequest("sync_req"))
    proc.add_request(FakeEngineCoreRequest("async_req", queue=async_queue))
    proc.add_request(FakeEngineCoreRequest("pool_req", pooling=True))

    assert "pool_req" not in ctx.tracked
    assert ctx.tracked == {"sync_req", "async_req"}

    seq = _loop_seq(40, 8)
    sync_final = None
    aborted_all: List[str] = []
    for i in range(0, len(seq), 2):
        batch = []
        if "sync_req" in proc.request_states:
            batch.append(FakeEngineCoreOutput("sync_req", seq[i : i + 2]))
        if "async_req" in proc.request_states:
            batch.append(FakeEngineCoreOutput("async_req", seq[i : i + 2]))
        if not batch:
            break
        out = proc.process_outputs(batch)
        aborted_all.extend(out.reqs_to_abort)
        for ro in out.request_outputs:
            if ro.request_id == "sync_req" and ro.finished:
                sync_final = ro

    assert sync_final is not None
    assert sync_final.finish_reason == FINISH_REASON
    assert sync_final.stop_reason == STOP_REASON and type(sync_final.stop_reason) is str
    assert async_queue and async_queue[-1].finished
    assert async_queue[-1].finish_reason == FINISH_REASON
    assert async_queue[-1].stop_reason == STOP_REASON and type(async_queue[-1].stop_reason) is str
    assert proc.stats_finished[FinishReason.REPETITION] == 2
    assert proc.stats_finished[FinishReason.STOP] == 0
    assert set(aborted_all) == {"sync_req", "async_req"}
    assert ctx.tracked == set()
    assert ctx.service.counters["intercepts"] == 2
    assert ctx.service.counters["finished"] == 2
    ctx.service.close()


def test_user_stop_string_and_engine_finish_reason_take_precedence():
    cls = _make_processor_cls()
    install_on_class(cls, config=MonitorConfig(mode="intercept"))
    proc = cls(_fake_vllm_tokenizer())
    ctx = getattr(proc, _CTX_ATTR)
    seq = _loop_seq(40, 8)

    # 1) EngineCore finishes with LENGTH on the exact triggering boundary (token 128)
    proc.add_request(FakeEngineCoreRequest("r_len"))
    proc.process_outputs([FakeEngineCoreOutput("r_len", seq[:64])])
    out_len = proc.process_outputs([FakeEngineCoreOutput("r_len", seq[64:128], finish_reason=FinishReason.LENGTH)])
    assert out_len.request_outputs[0].finish_reason == "length"
    assert out_len.request_outputs[0].stop_reason is None
    assert out_len.reqs_to_abort == []

    # 2) User stop string (even matching STOP_REASON text) triggers on the exact same step as repetition
    proc.add_request(FakeEngineCoreRequest("r_user_stop", stop_at_len=128, stop_str=STOP_REASON))
    proc.process_outputs([FakeEngineCoreOutput("r_user_stop", seq[:64])])
    out_usr = proc.process_outputs([FakeEngineCoreOutput("r_user_stop", seq[64:128])])
    assert out_usr.request_outputs[0].finish_reason == "stop"
    assert out_usr.request_outputs[0].stop_reason == STOP_REASON
    assert proc.stats_finished[FinishReason.LENGTH] == 1
    assert proc.stats_finished[FinishReason.STOP] == 1
    assert proc.stats_finished[FinishReason.REPETITION] == 0

    assert ctx.service.counters["alerts"] == 2
    assert ctx.service.counters["intercepts"] == 0
    assert ctx.tracked == set()
    ctx.service.close()


def test_lifecycle_cleanup_has_zero_leaks():
    cls = _make_processor_cls()
    install_on_class(cls, config=MonitorConfig(mode="intercept"))
    proc = cls(_fake_vllm_tokenizer())
    ctx = getattr(proc, _CTX_ATTR)

    proc.add_request(FakeEngineCoreRequest("r_clean"))
    out = proc.process_outputs([FakeEngineCoreOutput("r_clean", [1, 2, 3, 4], finish_reason=FinishReason.STOP)])
    assert out.reqs_to_abort == []
    assert out.request_outputs[0].finish_reason == "stop"
    assert out.request_outputs[0].stop_reason is None
    assert ctx.service.counters["alerts"] == 0

    proc.add_request(FakeEngineCoreRequest("parent_0", external_req_id="parent"))
    proc.add_request(FakeEngineCoreRequest("parent_1", external_req_id="parent"))
    assert {"parent_0", "parent_1"} <= ctx.tracked
    aborted = proc.abort_requests(["parent"])
    assert set(aborted) == {"parent_0", "parent_1"}
    assert ctx.tracked == set()
    assert ctx.service.counters["aborted"] == 2

    proc.add_request(FakeEngineCoreRequest("r_err_1"))
    proc.add_request(FakeEngineCoreRequest("r_err_2"))
    proc.propagate_error(RuntimeError("engine died"))
    assert ctx.tracked == set()
    assert ctx.service.counters["aborted"] == 4
    ctx.service.close()


def test_skip_tokenizer_init_fails_open_and_accepts_env_override(tmp_path):
    cls1 = _make_processor_cls()
    install_on_class(cls1, config=MonitorConfig(mode="intercept"))
    proc_none = cls1(tokenizer=None)
    assert getattr(proc_none, _CTX_ATTR) is None
    proc_none.add_request(FakeEngineCoreRequest("r1"))
    out = proc_none.process_outputs([FakeEngineCoreOutput("r1", [1, 2, 3], finish_reason=FinishReason.STOP)])
    assert out.request_outputs[0].finished

    tok_json = tmp_path / "tokenizer.json"
    tok_json.write_text(
        json.dumps(
            {
                "model": {"type": "BPE", "vocab": {f"Ġw{i}": i for i in range(260)}},
                "decoder": {"type": "ByteLevel"},
                "added_tokens": [],
            }
        ),
        encoding="utf-8",
    )
    cls2 = _make_processor_cls()
    install_on_class(cls2, config=MonitorConfig(mode="intercept", tokenizer=str(tok_json)))
    proc_ov = cls2(tokenizer=None)
    ctx = getattr(proc_ov, _CTX_ATTR)
    assert ctx is not None and ctx.service.bundle.vocab_size == 260
    proc_ov.add_request(FakeEngineCoreRequest("r_ov"))
    out_ov = proc_ov.process_outputs([FakeEngineCoreOutput("r_ov", _loop_seq(40, 6))])
    assert out_ov.request_outputs[0].finish_reason == FINISH_REASON
    assert out_ov.request_outputs[0].stop_reason == STOP_REASON
    assert out_ov.reqs_to_abort == ["r_ov"]
    ctx.service.close()


def test_legacy_finish_reason_without_repetition_enum_keeps_stats_safe(monkeypatch):
    class LegacyFinishReason(enum.IntEnum):
        STOP = 0
        LENGTH = 1
        ABORT = 2

        def __str__(self) -> str:
            return ("stop", "length", "abort")[self.value]

    monkeypatch.setattr(sys.modules[__name__], "FinishReason", LegacyFinishReason)
    cls = _make_processor_cls()
    install_on_class(cls, config=MonitorConfig(mode="intercept"))
    proc = cls(_fake_vllm_tokenizer())
    proc.add_request(FakeEngineCoreRequest("r_leg"))
    out = proc.process_outputs([FakeEngineCoreOutput("r_leg", _loop_seq(40, 6))])
    assert out.request_outputs[0].finish_reason == FINISH_REASON
    assert out.request_outputs[0].stop_reason == STOP_REASON
    assert proc.stats_finished[LegacyFinishReason.STOP] == 1
    getattr(proc, _CTX_ATTR).service.close()
