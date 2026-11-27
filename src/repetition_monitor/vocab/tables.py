"""Per-tokenizer 5-column repetition lookup tables and VocabBundle representation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..detector.tool_spans import ThinkPair, ToolSpan

SEP = -1
THINK_MARKERS: Tuple[str, ...] = ("</think>", "<|end_of_thought|>", "[/THINK]", "<|thought_end|>")
MARKERS = frozenset({
    "wait", "hmm", "alternatively", "actually", "maybe", "perhaps", "but",
    "however", "reconsider", "again", "no", "ok", "okay", "let",
    "不过", "或者", "等等", "嗯", "但是", "可能", "再", "重新", "还是", "对吗",
})
VOCAB_FIELDS = frozenset({"norm", "chars", "run_char", "marker", "send"})


@dataclass(frozen=True)
class VocabBundle:
    """Compact lookup tables and auto-detected markers for a tokenizer."""

    tables: Dict[str, np.ndarray]
    think_end: Optional[int] = None
    tool_spans: Tuple[ToolSpan, ...] = ()
    think_pairs: Tuple[ThinkPair, ...] = ()

    @property
    def vocab_size(self) -> int:
        return int(len(self.tables["norm"]))


def validate_tables(tables: Mapping[str, Any], source: str = "<memory>") -> Dict[str, np.ndarray]:
    """Validate that `tables` holds the 5 required 1D aligned lookup arrays."""
    missing = VOCAB_FIELDS - set(tables.keys())
    if missing:
        raise ValueError(f"{source}: missing vocabulary column(s): {', '.join(sorted(missing))}")
    out: Dict[str, np.ndarray] = {}
    vocab_size = len(tables["norm"])
    for key in VOCAB_FIELDS:
        arr = np.asarray(tables[key])
        if arr.ndim != 1 or len(arr) != vocab_size or arr.dtype.kind not in "biuf":
            raise ValueError(f"{source}: invalid column {key!r} (shape={arr.shape}, dtype={arr.dtype})")
        out[key] = arr
    return out


def build_repetition_tables(
    chunks: Sequence[bytes],
    piece_lens: np.ndarray,
    missing_ids: Iterable[int],
    special_ids: Iterable[int],
) -> Dict[str, np.ndarray]:
    """Build the 5 1D lookup arrays (`norm`, `chars`, `run_char`, `marker`, `send`) from raw token bytes."""
    vocab_size = len(chunks)
    missing_set, special_set = set(missing_ids), set(special_ids)
    norm = np.full(vocab_size, SEP, dtype=np.int32)
    chars = np.zeros(vocab_size, dtype=np.int16)
    run_char = np.full(vocab_size, -1, dtype=np.int32)
    marker = np.zeros(vocab_size, dtype=bool)
    send = np.zeros(vocab_size, dtype=bool)
    ids: Dict[Any, int] = {}

    for i, (raw_bytes, plen) in enumerate(zip(chunks, piece_lens.tolist())):
        if i in missing_set:
            continue
        if i in special_set:
            norm[i] = ids.setdefault(("special", i), len(ids) + 1)
            chars[i] = min(int(plen), 32767)
            continue
        try:
            s = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            norm[i] = ids.setdefault(("bytes", raw_bytes), len(ids) + 1)
            chars[i] = 1
            continue
        chars[i] = min(len(s), 32767)
        send[i] = any(c in ".?!。？！\n" for c in s)
        if s and not s[0].isspace() and s == s[0] * len(s):
            run_char[i] = ord(s[0])
        key = "".join(c for c in s.lower() if c.isalnum())
        if key:
            norm[i] = ids.setdefault(key, len(ids) + 1)
            marker[i] = key in MARKERS

    return {"norm": norm, "chars": chars, "run_char": run_char, "marker": marker, "send": send}
