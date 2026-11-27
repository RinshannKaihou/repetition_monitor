"""Tests for streaming RepDetector: chunk invariance, novelty guard, tool_spans, bounded memory, OOB safety, and m4_2 cross-tool."""

from __future__ import annotations

import sys
import tracemalloc

import numpy as np

from repetition_monitor import BLOCK, RepDetector, Result
from repetition_monitor.detector import load_config


def _synth_vocab(n_words: int = 400):
    """Build a synthetic 5-column vocabulary dict with words, punctuation, markers, run_char, think, and tool markers."""
    vocab_size = n_words + 20
    norm = np.full(vocab_size, -1, dtype=np.int32)
    chars = np.zeros(vocab_size, dtype=np.int16)
    run_char = np.full(vocab_size, -1, dtype=np.int32)
    marker = np.zeros(vocab_size, dtype=bool)
    send = np.zeros(vocab_size, dtype=bool)

    for i in range(n_words):
        norm[i] = i + 1
        chars[i] = 5

    SEP_PUNCT = n_words + 0
    SENT_END = n_words + 1
    RUN_DASH = n_words + 2
    MARKER_WAIT = n_words + 3
    MARKER_HMM = n_words + 4
    THINK_START = n_words + 5
    THINK_END = n_words + 6
    TOOL_START = n_words + 7
    TOOL_END = n_words + 8

    chars[SEP_PUNCT] = 1
    chars[SENT_END] = 1
    send[SENT_END] = True

    run_char[RUN_DASH] = ord("-")
    chars[RUN_DASH] = 10

    norm[MARKER_WAIT] = n_words + 10
    chars[MARKER_WAIT] = 4
    marker[MARKER_WAIT] = True

    norm[MARKER_HMM] = n_words + 11
    chars[MARKER_HMM] = 3
    marker[MARKER_HMM] = True

    for sp_id in (THINK_START, THINK_END, TOOL_START, TOOL_END):
        norm[sp_id] = sp_id + 100
        chars[sp_id] = 10

    tables = {
        "norm": norm,
        "chars": chars,
        "run_char": run_char,
        "marker": marker,
        "send": send,
        "think_end": THINK_END,
        "chat": False,
        "tool_spans": [((TOOL_START,), (TOOL_END,))],
        "think_pairs": [((THINK_START,), (THINK_END,))],
    }
    ids = {
        "sep": SEP_PUNCT,
        "send": SENT_END,
        "run": RUN_DASH,
        "wait": MARKER_WAIT,
        "hmm": MARKER_HMM,
        "think_start": THINK_START,
        "think_end": THINK_END,
        "tool_start": TOOL_START,
        "tool_end": TOOL_END,
    }
    return tables, ids


def _run_chunked(det: RepDetector, seq: np.ndarray, chunk_sizes) -> Result:
    st = det.start()
    i = 0
    idx = 0
    while i < len(seq):
        k = chunk_sizes[idx % len(chunk_sizes)]
        idx += 1
        res = det.feed(st, seq[i : i + k])
        i += k
        if res is not None:
            return res
    return det.finish(st)


def test_chunk_size_invariance_across_loop_types():
    tables, ids = _synth_vocab(500)
    det = RepDetector(tables)
    rng = np.random.default_rng(42)

    period = rng.integers(0, 400, size=40)
    loop40 = np.tile(period, 10)
    r_full = _run_chunked(det, loop40, [len(loop40)])
    assert r_full.is_ill and r_full.reason == "vllm[32,2000]x3"
    for sizes in ([1], [3], [1, 2, 4, 7], [63], [64], [100]):
        assert _run_chunked(det, loop40, sizes) == r_full

    run_seq = np.concatenate([rng.integers(0, 400, size=30), np.full(55, ids["run"])])
    r_run = _run_chunked(det, run_seq, [1, 3, 5])
    assert r_run.is_ill and r_run.reason == "run>=500"
    assert r_run == _run_chunked(det, run_seq, [len(run_seq)])

    clean = rng.integers(0, 450, size=1200)
    r_clean = _run_chunked(det, clean, [1, 2, 1, 4])
    assert not r_clean.is_ill and r_clean.fired_at == -1 and r_clean.reason == ""


def test_novelty_guard_suppresses_vocab_saturation_false_positive():
    """High word reuse (wrep_W2048 >= 0.99) with fresh 4-gram combinations (N_n4_W512 > 0.2) must NOT fire."""
    tables, _ = _synth_vocab(80)
    det = RepDetector(tables)
    rng = np.random.default_rng(7)
    seq = np.concatenate([np.arange(80, dtype=np.int64), rng.integers(0, 80, size=5000, dtype=np.int64)])
    res = _run_chunked(det, seq, [64])
    assert not res.is_ill, f"unexpected false positive: {res}"


def test_tool_span_exclusion_and_think_protection():
    tables, ids = _synth_vocab(400)
    det_excl = RepDetector(tables, tool_spans="auto")
    det_off = RepDetector(tables, tool_spans=None)
    rng = np.random.default_rng(99)

    loop_block = np.tile(rng.integers(0, 300, size=40), 6)
    prefix = rng.integers(0, 300, size=50)
    suffix = rng.integers(0, 300, size=50)
    with_tool = np.concatenate(
        [
            prefix,
            [ids["tool_start"]],
            loop_block[:100],
            [ids["think_end"]],  # literal </think> inside tool args must NOT exit tool_call
            loop_block[100:],
            [ids["tool_end"]],
            suffix,
        ]
    )
    assert not _run_chunked(det_excl, with_tool, [1, 3, 7]).is_ill
    assert _run_chunked(det_off, with_tool, [64]).is_ill

    after_tool = np.concatenate([with_tool, loop_block])
    r_after = _run_chunked(det_excl, after_tool, [1, 2, 5])
    assert r_after.is_ill and r_after.fired_at > len(with_tool)
    assert r_after == _run_chunked(det_excl, after_tool, [len(after_tool)])

    in_think = np.concatenate(
        [
            [ids["think_start"]],
            [ids["tool_start"]],  # quoted tool marker inside explicit <think> is protected
            loop_block,
            [ids["think_end"]],
        ]
    )
    assert _run_chunked(det_excl, in_think, [1, 4]).is_ill


def test_oob_padded_token_ids_fail_safe():
    """Padded lm_head token IDs (>= vocab_size) or negative IDs must never raise IndexError."""
    tables, _ = _synth_vocab(200)
    det = RepDetector(tables)
    rng = np.random.default_rng(123)
    seq = rng.integers(0, 200, size=300, dtype=np.int64)
    seq[10], seq[70], seq[150] = 999_999, -5, det.vocab_size
    assert not _run_chunked(det, seq, [1, 7, 13]).is_ill

    loop = np.tile(np.arange(det.vocab_size, det.vocab_size + 40, dtype=np.int64), 5)
    res_loop = _run_chunked(det, loop, [16])
    assert res_loop.is_ill and res_loop.reason == "vllm[32,2000]x3"


def test_per_request_state_memory_is_bounded():
    """Per-request state stays bounded even after 20,000 generated tokens."""
    tables, _ = _synth_vocab(2000)
    det = RepDetector(tables)
    stream = np.random.default_rng(1).integers(0, 2000, size=20_000, dtype=np.int64)

    tracemalloc.start()
    try:
        st = det.start()
        for i in range(0, 5_000, BLOCK):
            det.feed(st, stream[i : i + BLOCK])
        mem_5k = tracemalloc.get_traced_memory()[0]
        for i in range(5_000, 20_000, BLOCK):
            det.feed(st, stream[i : i + BLOCK])
        mem_20k = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()

    assert st._cross is None
    assert mem_20k - mem_5k < 64 * 1024
    assert sys.getsizeof(st) < 1024


def test_m4_2_cross_tool_call_sdup_reflection_circling_and_guards():
    tables, ids = _synth_vocab(400)
    det_m4_2 = RepDetector(tables)
    cfg_no_cross = {"components": [{k: v for k, v in c.items() if k != "cross_tool"} for c in load_config()["components"]]}
    det_no_cross = RepDetector(tables, config=cfg_no_cross)
    tc_s, tc_e = ids["tool_start"], ids["tool_end"]
    wait_id, dot_id = ids["wait"], ids["send"]
    turns = 240

    # 1) Sentence-end-only batch calls with distinct or identical 40-token payloads -> clean.
    nl_distinct = np.array([t for i in range(turns) for t in (tc_s, i % 250, tc_e, dot_id)], dtype=np.int64)
    payload40 = list(range(40))
    nl_same = np.array([0, dot_id] + [t for _ in range(turns) for t in (tc_s, *payload40, tc_e, dot_id)], dtype=np.int64)
    assert not _run_chunked(det_m4_2, nl_distinct, [64]).is_ill
    assert not _run_chunked(det_m4_2, nl_same, [64]).is_ill

    # 2) Unpunctuated 16-word lead-in starting with 'wait' drops incomplete fragments at tool boundaries -> clean.
    lead16 = [wait_id, *range(15)]
    unpunct = np.array([t for i in range(turns) for t in (*lead16, tc_s, 20 + (i % 250), tc_e)], dtype=np.int64)
    assert not _run_chunked(det_m4_2, unpunct, [37]).is_ill

    # 3) Punctuated 16-word operational lead-in without reflection markers is guarded by mark_W1024 >= 0.03 -> clean.
    plain16 = [*range(16), dot_id]
    punct_plain = np.array([t for i in range(turns) for t in (*plain16, tc_s, 20 + (i % 250), tc_e)], dtype=np.int64)
    assert not _run_chunked(det_m4_2, punct_plain, [53]).is_ill

    # 4) Completed reflective sentences (exact, paraphrased, and with OOB padding IDs) fire sdup_N16 under m4_2 only.
    refl_exact = np.array([t for i in range(turns) for t in (*lead16, dot_id, tc_s, 20 + (i % 250), tc_e)], dtype=np.int64)
    rng = np.random.default_rng(19)
    base14 = np.arange(14, dtype=np.int64)
    refl_paraphrase = np.array(
        [
            t
            for i in range(turns)
            for t in (wait_id, *rng.permutation(base14).tolist(), 30 + (i % 200), dot_id, tc_s, 20 + (i % 250), tc_e)
        ],
        dtype=np.int64,
    )
    refl_oob = refl_exact.copy()
    refl_oob[5], refl_oob[45] = 999_999, -7

    for seq in (refl_exact, refl_paraphrase, refl_oob):
        assert not _run_chunked(det_no_cross, seq, [64]).is_ill
        res_full = _run_chunked(det_m4_2, seq, [len(seq)])
        assert res_full.is_ill and res_full.reason.startswith("sdup_N16")
        assert _run_chunked(det_m4_2, seq[: res_full.fired_at], [64]) == res_full
        for sizes in ([1], [3, 7], [31], [64], [129]):
            assert _run_chunked(det_m4_2, seq, sizes) == res_full
