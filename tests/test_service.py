"""Tests for MonitorConfig, synchronous MonitorService, fail-open isolation, and standard logging."""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest

from repetition_monitor import (
    DEFAULT_CONFIG_PATH,
    FINISH_REASON,
    MonitorConfig,
    MonitorService,
    RepDetector,
    STOP_REASON,
    load_env_config,
)


def _make_tokenizer(n_words: int = 200):
    vocab = {f"Ġw{i}": i for i in range(n_words)}
    vocab["</think>"] = n_words
    vocab["<tool_call>"] = n_words + 1
    vocab["</tool_call>"] = n_words + 2

    class VllmTokenizer:
        all_special_ids = [n_words, n_words + 1, n_words + 2]

        def get_vocab(self):
            return vocab

    return VllmTokenizer()


def _loop_tokens(period: int = 40, repeats: int = 8) -> np.ndarray:
    base = np.random.default_rng(17).integers(0, 180, size=period, dtype=np.int64)
    return np.tile(base, repeats)


def test_env_config_validation(tmp_path):
    assert not load_env_config({}).enabled
    assert load_env_config({"REP_MONITOR_MODE": "off"}).mode == "off"

    custom_cfg = tmp_path / "custom.json"
    custom_cfg.write_text(json.dumps({"components": [{"kind": "RUN", "min_chars": 500}]}), encoding="utf-8")

    cfg = load_env_config(
        {
            "REP_MONITOR_MODE": "intercept",
            "REP_MONITOR_TOOL_CALL": "off",
            "REP_MONITOR_THINK_END": "none",
        }
    )
    assert cfg.enabled
    assert cfg.mode == "intercept"
    assert cfg.tool_spans_arg is None
    assert cfg.think_end is None
    assert cfg.config == DEFAULT_CONFIG_PATH
    assert load_env_config({"REP_MONITOR_MODE": "intercept", "REP_MONITOR_CONFIG": "m4_2"}).config == DEFAULT_CONFIG_PATH
    assert load_env_config({"REP_MONITOR_MODE": "intercept", "REP_MONITOR_CONFIG": str(custom_cfg)}).config == str(custom_cfg)

    for bad_env in (
        {"REP_MONITOR_MODE": "invalid"},
        {"REP_MONITOR_MODE": "shadow"},
        {"REP_MONITOR_MODE": "intercept", "REP_MONITOR_TOOL_CALL": "yes"},
        {"REP_MONITOR_MODE": "intercept", "REP_MONITOR_THINK_END": "-1"},
        {"REP_MONITOR_MODE": "intercept", "REP_MONITOR_THINK_END": "abc"},
        {"REP_MONITOR_MODE": "intercept", "REP_MONITOR_CONFIG": str(tmp_path / "missing.json")},
    ):
        with pytest.raises((ValueError, FileNotFoundError)):
            load_env_config(bad_env)


def test_sync_service_intercept_and_logging(caplog):
    tok_obj = _make_tokenizer()
    seq = _loop_tokens(40, 8)
    det = RepDetector(tok_obj)
    st = det.start()
    expected = det.feed(st, seq) or det.finish(st)
    assert expected.is_ill

    caplog.set_level(logging.WARNING, logger="repetition_monitor")
    svc = MonitorService(MonitorConfig(mode="intercept"), tok_obj)
    svc.register("r1")
    stop = None
    seen = 0
    for i in range(0, len(seq), 3):
        step = seq[i : i + 3].tolist()
        seen += len(step)
        stop = svc.feed("r1", step)
        if stop is not None:
            break
    svc.finish("r1", FINISH_REASON)
    svc.close()

    assert stop == STOP_REASON
    assert expected.fired_at <= seen < expected.fired_at + 3
    assert svc.counters["intercepts"] == 1
    assert f"intercept repetition alert: request_id=r1 fired_at={expected.fired_at}" in caplog.text
    assert f"reason={expected.reason}" in caplog.text


def test_tail_partial_block_and_fail_open_isolation(caplog):
    tok_obj = _make_tokenizer()
    seq = _loop_tokens(40, 3)  # 120 tokens (not a multiple of 64 -> triggers on finish() partial block)
    assert len(seq) == 120 and len(seq) % 64 != 0

    caplog.set_level(logging.WARNING, logger="repetition_monitor")
    svc = MonitorService(MonitorConfig(mode="intercept"), tok_obj)
    svc.register("r_tail")
    for t in seq.tolist():
        assert svc.feed("r_tail", [t]) is None
    svc.finish("r_tail", "length")
    assert svc.counters["alerts_after_end"] == 1
    assert "alert after_end: request_id=r_tail fired_at=120" in caplog.text

    # Fail-open: injected error on r_err must not break r_ok
    svc.register("r_err")
    svc.register("r_ok")
    bad_state = svc.states["r_err"]
    orig_feed = svc.det.feed

    def flaky_feed(st, block):
        if st is bad_state:
            raise RuntimeError("boom")
        return orig_feed(st, block)

    svc.det.feed = flaky_feed
    loop_long = _loop_tokens(40, 6).tolist()
    assert svc.feed("r_err", loop_long[:64]) is None
    stop_ok = None
    for i in range(0, len(loop_long), 64):
        stop_ok = svc.feed("r_ok", loop_long[i : i + 64])
        if stop_ok is not None:
            break
    svc.finish("r_err", "length")
    svc.finish("r_ok", FINISH_REASON)
    svc.close()

    assert stop_ok == STOP_REASON
    assert svc.counters["errors"] == 1
    assert "fail-open error in feed for request r_err: RuntimeError: boom" in caplog.text


def test_service_intercepts_m4_2_cross_tool_reflection_circling(caplog):
    vocab = {f"Ġw{i}": i for i in range(280)}
    vocab["wait"] = 280
    vocab["."] = 281
    vocab["</think>"] = 282
    vocab["<tool_call>"] = 283
    vocab["</tool_call>"] = 284

    class Tok:
        all_special_ids = [282, 283, 284]

        def get_vocab(self):
            return vocab

    lead16 = [280, *range(15), 281]
    seq = [t for i in range(240) for t in (*lead16, 283, 20 + (i % 250), 284)]

    caplog.set_level(logging.WARNING, logger="repetition_monitor")
    svc = MonitorService(MonitorConfig(mode="intercept"), Tok())
    svc.register("r_circling")
    stop = None
    seen = 0
    for i in range(0, len(seq), 8):
        step = seq[i : i + 8]
        seen += len(step)
        stop = svc.feed("r_circling", step)
        if stop is not None:
            break
    svc.finish("r_circling", FINISH_REASON if stop else "length")
    svc.close()

    assert stop == STOP_REASON
    assert "reason=sdup_N16" in caplog.text
    assert seen < len(seq)
