"""Bounded-state streaming repetition detector (m4_2 / taxonomy v3.5)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import core as C
from . import tool_spans as TS
from ..vocab.parser import load_vocab
from ..vocab.tables import SEP, VocabBundle

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.normpath(os.path.join(_HERE, "..", "configs", "m4_2.json"))
_SUPPORTED_KINDS = frozenset({"M", "V", "RUN"})


@dataclass
class Result:
    is_ill: bool = False
    fired_at: int = -1          # 1-based original raw-token boundary at which the alert fired
    reason: str = ""


class Ring:
    """Last `keep` values of a 1-D series addressed by absolute index (compacted once per `slack` appends)."""

    __slots__ = ("a", "base", "end", "keep")

    def __init__(self, keep: int, dtype: Any, slack: int = 256) -> None:
        self.a = np.zeros(keep + slack, dtype=dtype)
        self.base, self.end, self.keep = 0, 0, keep

    def append(self, x: np.ndarray) -> None:
        n = len(x)
        if not n:
            return
        if self.end - self.base + n > len(self.a):
            k = min(self.keep, self.end - self.base)
            self.a[:k] = self.a[self.end - self.base - k : self.end - self.base]
            self.base = self.end - k
        s = self.end - self.base
        self.a[s : s + n] = x
        self.end += n

    def at(self, i: int) -> Any:
        return self.a[i - self.base]

    def copy(self) -> "Ring":
        r = Ring.__new__(Ring)
        r.a, r.base, r.end, r.keep = self.a.copy(), self.base, self.end, self.keep
        return r


def _zero_ring(keep: int) -> Ring:
    r = Ring(keep, np.int32)
    r.append(np.zeros(1, dtype=np.int64))
    return r


class NgramStream:
    """Bounded streaming c / d1 / d2 counts and cumulative flag rings for one n-gram size."""

    def __init__(self, ng: int, flags: Sequence[str], wmax: int) -> None:
        self.ng, self.M = ng, 0
        self.keys = np.zeros(0, dtype=np.uint64)
        self.ctx = np.zeros(0, dtype=np.int64)
        self.cum = {f: _zero_ring(wmax + 1) for f in flags}

    def push(self, x: np.ndarray, answer_at: Optional[int] = None) -> None:
        ng, m, m0 = self.ng, len(x), self.M
        c = np.zeros(m, dtype=np.int64)
        d1 = np.zeros(m, dtype=np.int64)
        d2 = np.zeros(m, dtype=np.int64)
        w = np.concatenate([self.ctx, x])
        j0 = max(m0, ng - 1)
        k = m0 + m - j0
        if k > 0:
            j = np.arange(j0, m0 + m, dtype=np.int64)
            hi = C.ngram_hi(w[len(w) - k - ng + 1 :], k, ng)
            kn = hi | j.astype(np.uint64)
            ks = kn[np.argsort(kn, kind="stable")]
            keys = np.insert(self.keys, np.searchsorted(self.keys, ks), ks)
            h = np.searchsorted(keys, kn)
            floor = np.maximum(j - C.H, 0)
            if answer_at is not None:
                floor = np.where(j >= answer_at, np.maximum(floor, answer_at), floor)
            cnt = h - np.searchsorted(keys, hi | floor.astype(np.uint64))
            pos = (keys & np.uint64(C.POSMASK)).astype(np.int64)
            s = j0 - m0
            c[s:] = np.minimum(cnt, C.CCAP)
            d1[s:] = np.where(cnt >= 1, j - pos[np.maximum(h - 1, 0)], 0)
            d2[s:] = np.where(cnt >= 2, j - pos[np.maximum(h - 2, 0)], 0)
            cut = m0 + m - C.H
            self.keys = keys[pos >= cut] if cut > 0 else keys
        self.ctx = w[max(len(w) - (ng - 1), 0) :] if ng > 1 else self.ctx
        self.M = m0 + m
        fl = C.flags(c, d1, d2)
        for f, r in self.cum.items():
            r.append(r.at(r.end - 1) + np.cumsum(fl[f]))

    def share(self, f: str, w: int) -> float:
        if self.M < w:
            return float("nan")
        r = self.cum[f]
        return float(r.at(self.M) - r.at(self.M - w)) / w


def exact_block(buf: np.ndarray, base: int, end: int, n_new: int, pmin: int, pmax: int, c: int) -> bool:
    """Exact equivalence to vLLM check_sequence_repetition([pmin, pmax] x c) ending in the last n_new tokens."""
    b0, hi_p = end - n_new, min(pmax, (end - base) // c)
    if n_new <= 0 or hi_p < pmin:
        return False
    ps = np.arange(pmin, hi_p + 1)
    if (c - 1) * pmin >= n_new:
        if b0 - hi_p < base:
            return False if b0 - pmin < base else exact_block(buf, base, end, n_new, pmin, b0 - base, c)
        ps = ps[buf[b0 - hi_p - base : b0 - pmin + 1 - base][::-1] == buf[b0 - base]]
        for k in range(1, 6):
            if not ps.size:
                return False
            x = b0 - (((c - 1) * ps - n_new) * k) // 5
            src = x - ps
            ps = ps[(src >= base) & (buf[np.maximum(src, base) - base] == buf[np.maximum(x, base) - base])]
    for p in ps.tolist():
        need = (c - 1) * p
        lo = max(b0 - need + 1, base + p)
        q = np.arange(lo, end)
        if len(q) < need:
            continue
        cs = np.concatenate(([0], np.cumsum(buf[q - base] == buf[q - p - base])))
        e = np.arange(max(b0, lo + need - 1), end) - lo
        if e.size and (cs[e + 1] - cs[e + 1 - need] == need).any():
            return True
    return False


def _pad_sentinel(tables: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    sentinels = {"norm": SEP, "chars": 0, "run_char": -1, "marker": False, "send": False}
    return {k: np.concatenate([tables[k], np.array([v], dtype=tables[k].dtype)]) for k, v in sentinels.items()}


def _push_lexical(seen: np.ndarray, repcum: Ring, markcum: Ring, x: np.ndarray, markers: np.ndarray) -> None:
    rep = np.ones(len(x), dtype=bool)
    if len(x):
        u, first = np.unique(x, return_index=True)
        unseen = ((seen[u >> 3] >> (u & 7).astype(np.uint8)) & 1) == 0
        rep[first[unseen]] = False
        np.bitwise_or.at(seen, u >> 3, (np.uint8(1) << (u & 7).astype(np.uint8)))
    repcum.append(repcum.at(repcum.end - 1) + np.cumsum(rep))
    markcum.append(markcum.at(markcum.end - 1) + np.cumsum(markers))


def _lex_sent_val(holder: Any, f: str) -> float:
    if f.startswith("wrep_"):
        w = int(f[6:])
        return float(holder.repcum.at(holder.nx) - holder.repcum.at(holder.nx - w)) / w if holder.nx >= w else float("nan")
    if f.startswith("mark_"):
        w = int(f[6:])
        return float(holder.markcum.at(holder.t) - holder.markcum.at(holder.t - w)) / w if holder.t >= w else float("nan")
    n = int(f[6:])
    return float(holder.dupcum.at(holder.nh) - holder.dupcum.at(holder.nh - n)) / n if holder.nh >= n else float("nan")


def _check_ands(clauses: Sequence[Mapping[str, Any]], val_fn: Callable[[str], float]) -> bool:
    for a in clauses:
        v_a = val_fn(a["feat"])
        if np.isnan(v_a):
            return False
        v32 = float(np.float32(v_a))
        if not (v32 >= a["min"] if "min" in a else v32 <= a["max"]):
            return False
    return True


def load_config(config: Any = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Load and validate a repetition detector configuration."""
    if isinstance(config, Mapping):
        cfg = dict(config)
    else:
        path = os.fspath(config)
        with open(DEFAULT_CONFIG_PATH if path == "m4_2" else path, encoding="utf-8") as f:
            cfg = json.load(f)
    comps = cfg.get("components")
    if not isinstance(comps, list) or any(c.get("kind") not in _SUPPORTED_KINDS for c in comps if isinstance(c, dict)):
        raise ValueError("invalid repetition detector configuration")
    return cfg


class _CrossState:
    __slots__ = ("t", "nx", "pending", "pending_pos", "pending_brk", "brk_next", "cur", "shist", "nh", "dupcum", "seen", "repcum", "markcum", "streak")

    def __init__(self, det: "RepDetector", st: "State") -> None:
        r = len(st.pending)
        self.t, self.nx, self.brk_next = st.t, st.nx, True
        self.pending = st.pending.copy()
        self.pending_pos = np.arange(st.seg_start + st.t, st.seg_start + st.t + r, dtype=np.int64)
        self.pending_brk = np.zeros(r, dtype=bool)
        self.cur = list(st.cur) if det.sentences else []
        self.shist = st.shist.copy() if det.sentences else None
        self.nh = st.nh if det.sentences else 0
        self.dupcum = st.dupcum.copy() if det.sentences else None
        self.seen = st.seen.copy() if det.lexical else None
        self.repcum = st.repcum.copy() if det.lexical else None
        self.markcum = st.markcum.copy() if det.lexical else None
        self.streak: Dict[int, int] = {i: st.streak[i] for i in det.cross_idxs}


class State:
    """Bounded per-request streaming state (<= 166 KB single-segment, <= 220 KB across tool calls)."""

    def __init__(self, det: "RepDetector") -> None:
        self.answer_seen = self.done = self._need_reset = self._seg_started = False
        self.result: Optional[Result] = None
        self._tool_state = det._tool_matcher.start() if det._tool_matcher is not None else None
        self._cross: Optional[_CrossState] = None
        self._init_segment(det, 0)

    def _init_segment(self, det: "RepDetector", seg_start: int) -> None:
        self.seg_start, self.t, self.nx = seg_start, 0, 0
        self.pending = np.zeros(0, dtype=np.int64)
        self.streams = {ng: NgramStream(ng, det.need[ng], max(C.WINS)) for ng in det.need}
        self.raw = Ring(det.raw_keep, np.int32) if det.raw_keep else None
        self.sepcum = _zero_ring(C.RAW_W + 1)
        self.run_char, self.run_len, self.run_max = -1, 0, 0
        self.answer_at: Optional[int] = 0 if self.answer_seen else None
        if det.sentences:
            self.cur: List[int] = []
            self.shist = np.zeros((C.SENT_HIST, len(C.SEEDS)), dtype=np.uint64)
            self.nh = 0
            self.dupcum = _zero_ring(max(C.SDUP_NS) + 1)
        if det.lexical:
            self.seen = np.zeros(det.nbits // 8 + 1, dtype=np.uint8)
            self.repcum = _zero_ring(max(C.WREP_WINS) + 1)
            self.markcum = _zero_ring(max(C.MARK_WINS) + 1)
        self.streak = [0] * len(det.comps)


class RepDetector:
    """Immutable, shareable streaming repetition detector (thread-safe across distinct State objects)."""

    def __init__(
        self, target: Any, config: Any = DEFAULT_CONFIG_PATH,
        think_end: Any = "auto", tool_spans: Any = "auto", think_pairs: Any = "auto",
    ) -> None:
        self.bundle: VocabBundle = load_vocab(target, think_end=think_end)
        self.vocab_size: int = self.bundle.vocab_size
        self.think_end: Optional[int] = self.bundle.think_end
        self._T: Dict[str, np.ndarray] = _pad_sentinel(self.bundle.tables)

        self.config = load_config(config)
        self.comps: List[Dict[str, Any]] = list(self.config["components"])
        self.need: Dict[int, List[str]] = {}
        self.lexical = self.sentences = False
        for comp in self.comps:
            if comp["kind"] != "M":
                continue
            feats = [comp["feat"]] + ([comp["nov"]["feat"]] if comp.get("nov") else []) + [a["feat"] for a in comp.get("and", [])]
            for feat in feats:
                if feat.startswith(("wrep_", "mark_")):
                    self.lexical = True
                elif feat.startswith("sdup_"):
                    self.sentences = True
                elif feat not in ("sep", "run"):
                    fl, ng_s, _ = feat.split("_")
                    ng = int(ng_s[1:])
                    if fl not in self.need.setdefault(ng, []):
                        self.need[ng].append(fl)

        self.cross_idxs: Tuple[int, ...] = tuple(i for i, c in enumerate(self.comps) if c.get("cross_tool"))
        max_norm = int(self.bundle.tables["norm"].max()) if self.vocab_size > 0 else 0
        self.nbits = max(max_norm, 0) + 1
        vs = [c for c in self.comps if c["kind"] == "V"]
        self.raw_keep = max((c["c"] * c["mx"] for c in vs), default=0) + C.BLOCK if vs else 0

        self.tool_spans, self.think_pairs = TS.resolve_tool_spans(
            self.bundle.tool_spans, self.bundle.think_pairs, tool_spans=tool_spans, think_pairs=think_pairs,
        )
        self._tool_matcher = TS.ToolSpanMatcher(self.tool_spans, self.think_pairs, vocab_size=self.vocab_size) if self.tool_spans else None

    def start(self) -> State:
        return State(self)

    def _feed_segment(self, st: State, tok: np.ndarray) -> None:
        if len(st.pending):
            tok = np.concatenate([st.pending, tok])
        i = 0
        while len(tok) - i >= C.BLOCK and not st.done:
            self._block(st, tok[i : i + C.BLOCK])
            i += C.BLOCK
        st.pending = tok[i:].copy() if not st.done else tok[:0]

    def _flush_segment(self, st: State) -> None:
        if not st.done and len(st.pending):
            blk, st.pending = st.pending, st.pending[:0]
            self._block(st, blk)

    def _feed_cross(self, st: State, orig_offset: int, tok: np.ndarray) -> None:
        cs = st._cross
        assert cs is not None
        m = len(tok)
        if not m or st.done:
            return
        pos = np.arange(orig_offset, orig_offset + m, dtype=np.int64)
        brk = np.zeros(m, dtype=bool)
        if cs.brk_next:
            brk[0], cs.brk_next = True, False
        if len(cs.pending):
            tok = np.concatenate([cs.pending, tok])
            pos = np.concatenate([cs.pending_pos, pos])
            brk = np.concatenate([cs.pending_brk, brk])
        i = 0
        while len(tok) - i >= C.BLOCK and not st.done:
            self._cross_block(st, tok[i : i + C.BLOCK], pos[i : i + C.BLOCK], brk[i : i + C.BLOCK])
            i += C.BLOCK
        sl = slice(i, None) if not st.done else slice(0, 0)
        cs.pending, cs.pending_pos, cs.pending_brk = tok[sl].copy(), pos[sl].copy(), brk[sl].copy()

    def _flush_cross(self, st: State) -> None:
        cs = st._cross
        if not st.done and cs is not None and len(cs.pending):
            blk, pos, brk = cs.pending, cs.pending_pos, cs.pending_brk
            cs.pending, cs.pending_pos, cs.pending_brk = blk[:0], pos[:0], brk[:0]
            self._cross_block(st, blk, pos, brk)

    def _feed_data(self, st: State, orig_offset: int, seg_tok: np.ndarray) -> None:
        if st._need_reset:
            st._init_segment(self, orig_offset)
            st._need_reset, st._seg_started = False, True
        elif not st._seg_started:
            st.seg_start, st._seg_started = orig_offset, True
        if st._cross is None:
            self._feed_segment(st, seg_tok)
            return
        i, n_seg = 0, len(seg_tok)
        while i < n_seg and not st.done:
            step = min(n_seg - i, C.BLOCK - len(st.pending), C.BLOCK - len(st._cross.pending))
            sub = seg_tok[i : i + step]
            self._feed_segment(st, sub)
            if not st.done:
                self._feed_cross(st, orig_offset + i, sub)
            i += step

    def feed(self, st: State, tokens: Sequence[int] | np.ndarray) -> Optional[Result]:
        if st.done:
            return st.result
        tok = np.asarray(tokens, dtype=np.int64)
        if not len(tok):
            return st.result
        if self._tool_matcher is None:
            self._feed_segment(st, tok)
            return st.result
        for ev in self._tool_matcher.feed(st._tool_state, tok):
            if st.done:
                break
            if ev[0] == "break":
                if self.cross_idxs and (st.t > 0 or st._seg_started):
                    if st._cross is None:
                        st._cross = _CrossState(self, st)
                    else:
                        st._cross.brk_next = True
                self._flush_segment(st)
                if st.t > 0 or st._seg_started:
                    st._need_reset = True
            else:
                self._feed_data(st, ev[1], ev[2])
        return st.result

    def finish(self, st: State) -> Result:
        if not st.done:
            if self._tool_matcher is not None:
                for ev in self._tool_matcher.finish(st._tool_state):
                    if st.done:
                        break
                    self._feed_data(st, ev[1], ev[2])
            self._flush_segment(st)
            self._flush_cross(st)
        st.done = True
        return st.result if st.result is not None else Result()

    @staticmethod
    def _close_sentence(st: Any) -> None:
        if len(st.cur) >= C.SENT_MIN:
            mh = C.minhash(st.cur)
            h = st.shist[: min(st.nh, C.SENT_HIST)]
            dup = bool(((h == mh).sum(1) >= C.SENT_AGREE).any()) if len(h) else False
            st.shist[st.nh % C.SENT_HIST] = mh
            st.nh += 1
            st.dupcum.append(np.array([st.dupcum.at(st.dupcum.end - 1) + dup], dtype=np.int64))
        st.cur = []

    def _clamp(self, tok: np.ndarray) -> np.ndarray:
        v = self.vocab_size
        return np.where((tok >= 0) & (tok < v), tok, v) if (int(tok.min()) < 0 or int(tok.max()) >= v) else tok

    def _block(self, st: State, tok: np.ndarray) -> None:
        T = self._T
        idx = self._clamp(tok)
        norm = T["norm"][idx]
        keep = norm != SEP
        x = norm[keep].astype(np.int64)
        if st.answer_at is None and self.think_end is not None:
            hit = np.flatnonzero(tok == self.think_end)
            if len(hit):
                st.answer_at = st.nx + int(np.count_nonzero(keep[: hit[0]]))
                st.answer_seen = True
        for s in st.streams.values():
            s.push(x, st.answer_at)
        if self.lexical:
            _push_lexical(st.seen, st.repcum, st.markcum, x, T["marker"][idx])
        if self.sentences:
            for nid, is_end in zip(norm.tolist(), T["send"][idx].tolist()):
                if nid != SEP:
                    st.cur.append(nid)
                if is_end or len(st.cur) >= C.SENT_MAX:
                    self._close_sentence(st)
        st.nx += len(x)
        if st.raw is not None:
            st.raw.append(tok)
        st.sepcum.append(st.sepcum.at(st.sepcum.end - 1) + np.cumsum(~keep))
        for c_val, n_ch in zip(T["run_char"][idx].tolist(), T["chars"][idx].tolist()):
            st.run_char, st.run_len = (-1, 0) if c_val < 0 else (c_val, st.run_len + n_ch if c_val == st.run_char else n_ch)
            if st.run_len > st.run_max:
                st.run_max = st.run_len

        n_new = len(tok)
        st.t += n_new
        t = st.t
        lo_raw = max(t - C.RAW_W, 0)
        sep_val = float(st.sepcum.at(t) - st.sepcum.at(lo_raw)) / max(t - lo_raw, 1)
        run_val = float(st.run_max)
        memo: Dict[str, float] = {}

        def val(f: str) -> float:
            if f not in memo:
                if f == "sep":
                    memo[f] = sep_val
                elif f == "run":
                    memo[f] = run_val
                elif f.startswith(("wrep_", "mark_", "sdup_N")):
                    memo[f] = _lex_sent_val(st, f)
                else:
                    fl, ng_s, w_s = f.split("_")
                    memo[f] = st.streams[int(ng_s[1:])].share(fl, int(w_s[1:]))
            return memo[f]

        for i, comp in enumerate(self.comps):
            k = comp["kind"]
            if k == "M":
                v_feat = val(comp["feat"])
                ok = (not np.isnan(v_feat)) and float(np.float32(v_feat)) >= comp["theta"]
                if ok and comp.get("guard") is not None:
                    ok = float(np.float32(sep_val)) <= comp["guard"]
                if ok and comp.get("nov"):
                    v_nov = val(comp["nov"]["feat"])
                    ok = (not np.isnan(v_nov)) and float(np.float32(v_nov)) <= comp["nov"]["max"]
                if ok and comp.get("and"):
                    ok = _check_ands(comp["and"], val)
            elif k == "V":
                assert st.raw is not None
                ok = exact_block(st.raw.a, st.raw.base, st.raw.end, n_new, comp["mn"], comp["mx"], comp["c"])
            else:
                ok = run_val >= comp["min_chars"]

            st.streak[i] = st.streak[i] + 1 if ok else 0
            if st.streak[i] >= comp.get("S", 1):
                st.result = Result(True, st.seg_start + t, describe(comp))
                st.done = True
                return

    def _cross_block(self, st: State, tok: np.ndarray, pos_blk: np.ndarray, brk_blk: np.ndarray) -> None:
        cs = st._cross
        assert cs is not None
        T = self._T
        idx = self._clamp(tok)
        norm = T["norm"][idx]
        x = norm[norm != SEP].astype(np.int64)
        if self.lexical:
            assert cs.seen is not None and cs.repcum is not None and cs.markcum is not None
            _push_lexical(cs.seen, cs.repcum, cs.markcum, x, T["marker"][idx])
        if self.sentences:
            for nid, is_end, is_brk in zip(norm.tolist(), T["send"][idx].tolist(), brk_blk.tolist()):
                if is_brk:
                    cs.cur.clear()
                if nid != SEP:
                    cs.cur.append(nid)
                if is_end or len(cs.cur) >= C.SENT_MAX:
                    self._close_sentence(cs)
        cs.nx += len(x)
        cs.t += len(tok)
        orig_at = int(pos_blk[-1]) + 1

        for i in self.cross_idxs:
            comp = self.comps[i]
            v_feat = _lex_sent_val(cs, comp["feat"])
            ok = (not np.isnan(v_feat)) and float(np.float32(v_feat)) >= comp["theta"]
            if ok and comp.get("and"):
                ok = _check_ands(comp["and"], lambda f: _lex_sent_val(cs, f))
            cs.streak[i] = cs.streak[i] + 1 if ok else 0
            if cs.streak[i] >= comp.get("S", 1):
                st.result = Result(True, orig_at, describe(comp))
                st.done = True
                return


def describe(comp: Mapping[str, Any]) -> str:
    k = comp["kind"]
    if k == "M":
        ands = "".join(f" & {a['feat']}{'>=' if 'min' in a else '<='}{a.get('min', a.get('max'))}" for a in comp.get("and", []))
        return (
            f"{comp['feat']}>={comp['theta']}"
            + (f" S{comp['S']}" if comp.get("S", 1) > 1 else "")
            + (f" sep<={comp['guard']}" if comp.get("guard") is not None else "")
            + (f" {comp['nov']['feat']}<={comp['nov']['max']}" if comp.get("nov") else "")
            + ands
        )
    return f"vllm[{comp['mn']},{comp['mx']}]x{comp['c']}" if k == "V" else f"run>={comp['min_chars']}"
