"""Core feature definitions for streaming repetition detection (m4_2 / taxonomy v3.5).

Normalised stream x: tokens whose vocabulary `norm` != SEP, in order; position j indexes it.
n-gram at j (j >= NG-1): norm[j-NG+1..j]; key_j = (hash >> POSBITS) << POSBITS | j.
Position flags: A3 (c >= 3), A5 (c >= 5), P (c >= 2 and |d2 - 2*d1| <= d1 >> 3), N (c == 0).
Lexical & sentence features: wrep_W{w}, mark_W{w}, sdup_N{n} (4-seed MinHash agreement >= 3).
"""

from __future__ import annotations

import numpy as np

BLOCK = 64
H = 4096                 # history of n-gram counts, in normalised positions
POSBITS = 24             # position bits in a composite uint64 key (up to 2^24 normalised tokens)
POSMASK = (1 << POSBITS) - 1
CCAP = 255
WINS = (256, 512, 1024)
RAW_W = 256

SENT_MIN = 4
SENT_MAX = 256
SENT_HIST = 512
SENT_AGREE = 3
SEEDS = np.array([0x51ED27, 0x9E3779, 0x7F4A7C, 0x2545F4], dtype=np.uint64)
SDUP_NS = (16,)
WREP_WINS = (1024, 2048)
MARK_WINS = (1024,)

_M1 = np.uint64(0x9E3779B97F4A7C15)
_M2 = np.uint64(0xBF58476D1CE4E5B9)
_M3 = np.uint64(0x94D049BB133111EB)
_PRIME = np.uint64(0x100000001B3)
_HI = np.uint64(~POSMASK & 0xFFFFFFFFFFFFFFFF)
_SEED_MUL = SEEDS | np.uint64(1)


def mix(x: np.ndarray) -> np.ndarray:
    """SplitMix64 64-bit integer mixer."""
    u = np.asarray(x, dtype=np.int64).view(np.uint64) + _M1
    u = (u ^ (u >> np.uint64(30))) * _M2
    u = (u ^ (u >> np.uint64(27))) * _M3
    return u ^ (u >> np.uint64(31))


def ngram_hi(ids_window: np.ndarray, m: int, ng: int) -> np.ndarray:
    """High 40-bit rolling hashes of the m ng-grams ending at the last m positions of ids_window."""
    x = mix(ids_window)
    h = np.zeros(m, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for i in range(ng):
            h = h * _PRIME + x[i : i + m]
    return h & _HI


def flags(c: np.ndarray, d1: np.ndarray, d2: np.ndarray) -> dict[str, np.ndarray]:
    """Per-position n-gram flags from history count c and last two distances d1, d2."""
    c_arr = np.asarray(c, dtype=np.int64)
    d1_arr = np.asarray(d1, dtype=np.int64)
    d2_arr = np.asarray(d2, dtype=np.int64)
    return {
        "A3": c_arr >= 3,
        "A5": c_arr >= 5,
        "P": (c_arr >= 2) & (np.abs(d2_arr - 2 * d1_arr) <= (d1_arr >> 3)),
        "N": c_arr == 0,
    }


def minhash(ids: list[int] | np.ndarray) -> np.ndarray:
    """4-seed MinHash signature of a sentence's normalised token ID set."""
    x = mix(np.asarray(ids, dtype=np.int64))
    with np.errstate(over="ignore"):
        return (x[:, None] * _SEED_MUL + SEEDS).min(0)
