"""Cross-repo parity tests verifying 0-diff equivalence against self_evolving_inference_detector (m4_2)."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

from repetition_monitor import DEFAULT_CONFIG_PATH, RepDetector

_V35_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "self_evolving_inference_detector")
)
_V35_SRC = os.path.join(_V35_ROOT, "src")
_V35_TESTS = os.path.join(_V35_ROOT, "tests")

pytestmark = pytest.mark.skipif(
    not os.path.isdir(_V35_SRC),
    reason="sibling self_evolving_inference_detector repo not present",
)


def _import_v35():
    for p in (_V35_SRC, _V35_TESTS):
        if p not in sys.path:
            sys.path.insert(0, p)
    import synth  # type: ignore[import-not-found]
    import v35_detector  # type: ignore[import-not-found]
    from v35_detector import tool_spans as v35_ts  # type: ignore[import-not-found]
    from v35_detector import vocab as v35_vocab  # type: ignore[import-not-found]

    return v35_detector, v35_vocab, v35_ts, synth


@pytest.mark.parametrize(
    "corpus,kind",
    [
        ("qwen3", "loop40"),
        ("qwen3", "loop300"),
        ("qwen3", "noisy150"),
        ("qwen3", "random"),
        ("glm", "circling"),
        ("glm", "restate"),
        ("dsv4", "answer"),
        ("dsv4", "loop40"),
    ],
)
def test_exact_parity_with_v35_m4_2(corpus, kind):
    v35, v35_vocab, v35_ts, synth = _import_v35()
    tok = synth.make(corpus, kind, 1)

    v35_det = v35.RepDetector(corpus, v35.CONFIG_M4_2, think_end="auto", tool_spans="auto")
    st_ref = v35_det.start()
    ref_res = v35_det.feed(st_ref, tok) or v35_det.finish(st_ref)

    npz_path = os.path.join(v35_vocab.TABLES, f"{corpus}.npz")
    new_det = RepDetector(
        npz_path,
        think_end=v35_vocab.THINK_END[corpus],
        tool_spans=v35_ts.SHIPPED_TOOL_SPANS[corpus],
        think_pairs=v35_ts.SHIPPED_THINK_PAIRS[corpus],
    )
    st_new = new_det.start()
    new_res = new_det.feed(st_new, tok) or new_det.finish(st_new)

    assert (new_res.is_ill, new_res.fired_at, new_res.reason) == (ref_res.is_ill, ref_res.fired_at, ref_res.reason)


def test_tool_spans_and_config_parity_with_v35():
    v35, v35_vocab, v35_ts, synth = _import_v35()
    with open(DEFAULT_CONFIG_PATH, encoding="utf-8") as f1, open(v35.CONFIG_M4_2, encoding="utf-8") as f2:
        assert json.load(f1)["components"] == json.load(f2)["components"]

    loop = synth.make("qwen3", "loop40", 1)
    clean = synth.make("qwen3", "random", 1)[:120]
    tc_open, tc_close = 151657, 151658
    th_open, th_close = 151667, 151668
    seq = np.concatenate(
        [
            [th_open],
            clean[:60],
            [th_close],
            [tc_open],
            loop,
            [th_close],  # literal </think> inside tool args must not break exclusion
            loop,
            [tc_close],
            clean[60:],
            loop,
        ]
    )

    v35_det = v35.RepDetector("qwen3", v35.CONFIG_M4_2, think_end="auto", tool_spans="auto")
    st_ref = v35_det.start()
    ref_res = v35_det.feed(st_ref, seq) or v35_det.finish(st_ref)

    npz_path = os.path.join(v35_vocab.TABLES, "qwen3.npz")
    new_det = RepDetector(
        npz_path,
        think_end=v35_vocab.THINK_END["qwen3"],
        tool_spans=v35_ts.SHIPPED_TOOL_SPANS["qwen3"],
        think_pairs=v35_ts.SHIPPED_THINK_PAIRS["qwen3"],
    )
    st_new = new_det.start()
    new_res = new_det.feed(st_new, seq) or new_det.finish(st_new)

    assert ref_res.is_ill and new_res.is_ill
    assert (new_res.fired_at, new_res.reason) == (ref_res.fired_at, ref_res.reason)


def test_m4_2_cross_tool_parity_with_v35():
    from v35_detector.rare_vocab import load as load_rare  # type: ignore[import-not-found]

    v35, v35_vocab, v35_ts, _ = _import_v35()
    T = v35_vocab.load("qwen3")
    T_rare = load_rare("qwen3")
    n, ids = T["norm"], np.arange(len(T["norm"]))
    plain = ids[(n > 0) & T["letter"] & ~T["marker"] & ~T["send"] & (T["run_char"] < 0) & (T["chars"] >= 3) & (T["chars"] <= 8)]
    _, uniq = np.unique(n[plain], return_index=True)
    words = plain[uniq[:260]].astype(np.int64)
    wait_id = int(next(i for i in ids[T["marker"] & ~T["send"]] if b"wait" in T_rare["bytes"][i].lower()))
    dot_id = T_rare["bytes"].index(b".")
    tc_s, tc_e = 151657, 151658

    lead16 = [wait_id, *words[:15].tolist(), dot_id]
    core_turns = [t for i in range(210) for t in (*lead16, tc_s, int(words[30 + (i % 200)]), tc_e)]
    seq = np.array([tc_s, int(words[0]), tc_e, *lead16, tc_s, 1, tc_e, tc_s, 2, tc_e, *core_turns], dtype=np.int64)

    v35_det = v35.RepDetector("qwen3", v35.CONFIG_M4_2, think_end="auto", tool_spans="auto")
    st_ref = v35_det.start()
    ref_res = v35_det.feed(st_ref, seq) or v35_det.finish(st_ref)
    assert ref_res.is_ill and ref_res.reason.startswith("sdup_N16")

    npz_path = os.path.join(v35_vocab.TABLES, "qwen3.npz")
    new_det = RepDetector(
        npz_path,
        think_end=v35_vocab.THINK_END["qwen3"],
        tool_spans=v35_ts.SHIPPED_TOOL_SPANS["qwen3"],
        think_pairs=v35_ts.SHIPPED_THINK_PAIRS["qwen3"],
    )
    for step in (1, 7, 64, 129, len(seq)):
        st_new = new_det.start()
        res = None
        for i in range(0, len(seq), step):
            res = new_det.feed(st_new, seq[i : i + step])
            if res is not None:
                break
        res = res or new_det.finish(st_new)
        assert (res.is_ill, res.fired_at, res.reason) == (ref_res.is_ill, ref_res.fired_at, ref_res.reason)
