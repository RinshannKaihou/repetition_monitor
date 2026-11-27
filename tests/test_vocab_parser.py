"""Tests for tokenizer parsing, vLLM tokenizer unwrapping, and 5-column lookup tables."""

from __future__ import annotations

import json

import numpy as np
import pytest

from repetition_monitor.vocab import SEP, VOCAB_FIELDS, VocabBundle, load_vocab


def _make_bytelevel_spec(*, extra_added=(), merges=()):
    vocab = {
        "!": 0,
        "Ġhello": 1,
        "Ġworld": 2,
        "wait": 3,
        "----": 4,
        ".": 5,
        "Ċ": 6,          # GPT-2 ByteLevel '\n'
        "Ġ": 7,          # GPT-2 ByteLevel ' '
        "ã": 8,          # single UTF-8 lead byte 0xE3 -> partial UTF-8
        "Ġfoo": 9,
        "Ġbar": 10,
        "function": 11,
        "_": 12,
        "calls": 13,
        "Ġcalls": 14,
        "tool": 15,
        "tools": 16,
        "think": 17,
    }
    added = [
        {"id": 18, "content": "<think>", "special": True},
        {"id": 19, "content": "</think>", "special": True},
        {"id": 20, "content": "<tool_call>", "special": True},
        {"id": 21, "content": "</tool_call>", "special": True},
        *extra_added,
    ]
    return {
        "version": "1.0",
        "model": {"type": "BPE", "vocab": vocab, "merges": list(merges)},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": added,
    }


def test_parse_bytelevel_json_and_auto_markers(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(_make_bytelevel_spec()), encoding="utf-8")

    b = load_vocab(path)
    assert isinstance(b, VocabBundle)
    assert b.vocab_size == 22
    assert b.think_end == 19
    assert ((20,), (21,)) in b.tool_spans
    assert ((18,), (19,)) in b.think_pairs
    assert set(b.tables.keys()) == VOCAB_FIELDS

    t = b.tables
    assert t["norm"][0] == SEP                          # '!' punctuation
    assert t["norm"][7] == SEP                          # ' ' whitespace
    assert t["norm"][1] > 0                             # ' hello'
    assert t["marker"][3]                               # 'wait'
    assert t["run_char"][4] == ord("-") and t["chars"][4] == 4
    assert t["send"][5] and t["send"][6]                # '.' and '\n'
    assert t["norm"][8] > 0 and t["chars"][8] == 1      # partial UTF-8
    assert t["norm"][18] > 0 and t["norm"][18] != t["norm"][17]  # special <think> != word 'think'


def test_parse_dsml_and_kimi_k3_multitoken_markers(tmp_path):
    base = _make_bytelevel_spec(
        extra_added=[
            {"id": 22, "content": "｜DSML｜", "special": False},
            {"id": 23, "content": "<dsml:", "special": False},
            {"id": 24, "content": "</dsml:", "special": False},
            {"id": 25, "content": "<|open|>", "special": True},
            {"id": 26, "content": "<|close|>", "special": True},
            {"id": 27, "content": "<|sep|>", "special": True},
        ],
    )
    v = base["model"]["vocab"]
    next_id = 28
    for ch in "fucntio_als":
        if ch not in v:
            v[ch] = next_id
            next_id += 1
    base["model"]["merges"] = [
        "f u", "fu n", "fun c", "func t", "funct i", "functi o", "functio n",
        "t o", "to o", "too l",
        "Ġ c", "Ġc a", "Ġca l", "Ġcal l", "Ġcall s",
        "c a", "ca l", "cal l", "call s",
    ]
    for tok_s in ("fu", "fun", "func", "funct", "functi", "functio", "to", "too", "ca", "cal", "call", "Ġc", "Ġca", "Ġcal", "Ġcall"):
        if tok_s not in v:
            v[tok_s] = next_id
            next_id += 1

    path = tmp_path / "dsml.json"
    path.write_text(json.dumps(base), encoding="utf-8")
    b = load_vocab(path)
    # Kimi-K3: <|open|>tools<|sep|> .. <|close|>tools<|sep|>
    assert ((25, 16, 27), (26, 16, 27)) in b.tool_spans
    assert ((25, 17, 27), (26, 17, 27)) in b.think_pairs
    # DeepSeek DSML V3.2 / V4 / V4.1
    assert ((22, 11, 12, 13), (22, 11, 12, 13)) in b.tool_spans
    assert ((22, 15, 12, 13), (22, 15, 12, 13)) in b.tool_spans
    assert ((22, 14), (22, 14)) in b.tool_spans
    assert ((23, 14), (24, 14)) in b.tool_spans


def test_parse_sentencepiece_unigram_and_bytefallback(tmp_path):
    spm_spec = {
        "model": {
            "type": "Unigram",
            "vocab": [
                ["<unk>", 0.0],
                ["\u2581hello", -1.0],
                ["<0xE3>", -2.0],
                ["[TOOL_CALLS]", -3.0],
                ["[/THINK]", -3.0],
            ],
        },
        "decoder": {"type": "Sequence", "decoders": [{"type": "Metaspace"}, {"type": "ByteFallback"}]},
        "added_tokens": [{"id": 0, "content": "<unk>", "special": True}],
    }
    p_spm = tmp_path / "spm.json"
    p_spm.write_text(json.dumps(spm_spec), encoding="utf-8")
    b_spm = load_vocab(p_spm)
    assert b_spm.think_end == 4
    assert ((3,), None) in b_spm.tool_spans
    assert b_spm.tables["norm"][1] > 0
    assert b_spm.tables["norm"][2] > 0 and b_spm.tables["chars"][2] == 1  # byte fallback 0xE3


def test_parse_model_dir_reads_tokenizer_config(tmp_path):
    spec = {
        "model": {"type": "BPE", "vocab": {"Ġhi": 0, "think": 1, "<tool_call>": 2, "</tool_call>": 3, "</think>": 4}},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [],
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(spec), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "added_tokens_decoder": {
                    "4": {"content": "</think>", "special": True},
                    "2": {"content": "<tool_call>", "special": True},
                    "3": {"content": "</tool_call>", "special": True},
                }
            }
        ),
        encoding="utf-8",
    )
    b = load_vocab(tmp_path)
    assert b.think_end == 4
    assert ((2,), (3,)) in b.tool_spans
    assert b.tables["norm"][4] != b.tables["norm"][1]  # special '</think>' isolated from plain 'think'


def test_unwrap_vllm_tokenizer_wrappers_and_in_memory_backends():
    spec_str = json.dumps(_make_bytelevel_spec())

    class FakeBackend:
        def __init__(self, raw: str) -> None:
            self._raw = raw

        def to_str(self) -> str:
            return self._raw

        def get_vocab_size(self) -> int:
            return 22

    class FakeHFFast:
        def __init__(self) -> None:
            self.backend_tokenizer = FakeBackend(spec_str)
            self.all_special_ids = [18, 19, 20, 21]

    class FakeVllmCachedHfWrapper:
        def __init__(self, inner) -> None:
            self.tokenizer = inner
            self.all_special_ids = [18, 19, 20, 21]

    b = load_vocab(FakeVllmCachedHfWrapper(FakeHFFast()))
    assert b.think_end == 19
    assert ((20,), (21,)) in b.tool_spans

    class FakeTiktoken:
        def __init__(self) -> None:
            self._mergeable_ranks = {b" hello": 0, b" wait": 1, b"\x80": 2, b"====": 3}
            self._special_tokens = {"</think>": 4, "<tool_call>": 5, "</tool_call>": 6}

    b_tik = load_vocab(FakeTiktoken())
    assert b_tik.vocab_size == 7
    assert b_tik.think_end == 4
    assert ((5,), (6,)) in b_tik.tool_spans
    assert b_tik.tables["marker"][1]
    assert b_tik.tables["run_char"][3] == ord("=")

    class FakeSlow:
        all_special_ids = [2]

        def get_vocab(self):
            return {"Ġalpha": 0, "Ġbeta": 1, "</think>": 2}

    b_slow = load_vocab(FakeSlow())
    assert b_slow.vocab_size == 3
    assert b_slow.think_end == 2
    assert b_slow.tables["norm"][0] > 0


def test_real_rust_tokenizers_object():
    tokenizers = pytest.importorskip("tokenizers")
    spec = _make_bytelevel_spec()
    tk = tokenizers.Tokenizer(tokenizers.models.BPE(vocab=spec["model"]["vocab"], merges=[]))
    tk.decoder = tokenizers.decoders.ByteLevel()
    tk.add_special_tokens(["<think>", "</think>", "<tool_call>", "</tool_call>"])
    b = load_vocab(tk)
    assert b.vocab_size == 22
    assert b.think_end == 19
    assert ((20,), (21,)) in b.tool_spans
    assert ((18,), (19,)) in b.think_pairs


def test_load_npz_and_think_end_override(tmp_path):
    p_json = tmp_path / "tok.json"
    p_json.write_text(json.dumps(_make_bytelevel_spec()), encoding="utf-8")
    b = load_vocab(p_json)

    p_npz = tmp_path / "vocab.npz"
    np.savez_compressed(p_npz, **b.tables, chat=np.array(False), think_end=np.array(19))
    b_npz = load_vocab(p_npz)
    assert b_npz.think_end == 19
    assert np.array_equal(b_npz.tables["norm"], b.tables["norm"])

    assert load_vocab(p_npz, think_end=None).think_end is None
    with pytest.raises(ValueError):
        load_vocab(p_npz, think_end=99999)
