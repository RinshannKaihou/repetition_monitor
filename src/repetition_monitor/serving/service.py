"""Synchronous fail-open per-OutputProcessor streaming repetition monitor service."""

from __future__ import annotations

from collections import Counter
import logging
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..config import MonitorConfig
from ..detector.core import BLOCK
from ..detector.stream import RepDetector, State
from ..vocab.tables import VocabBundle

log = logging.getLogger("repetition_monitor")


class MonitorService:
    """Per-request BLOCK-aligned (64-token) streaming repetition monitor for one vLLM OutputProcessor."""

    def __init__(self, cfg: MonitorConfig, tokenizer_target: Any) -> None:
        self.cfg = cfg
        self.det = RepDetector(tokenizer_target, config=cfg.config, think_end=cfg.think_end, tool_spans=cfg.tool_spans_arg)
        self.bundle: VocabBundle = self.det.bundle
        self.think_end = self.det.think_end
        self.tool_spans = self.det.tool_spans
        self.states: Dict[str, State] = {}
        self.pending: Dict[str, List[int]] = {}
        self.tokens: Dict[str, int] = {}
        self.counters: Counter[str] = Counter()
        log.info(
            "[repetition_monitor] initialized: mode=%s vocab_size=%d think_end=%s tool_spans=%d",
            cfg.mode, self.bundle.vocab_size, self.think_end, len(self.tool_spans),
        )

    def _fail(self, rid: str, error: Exception, where: str) -> None:
        self.counters["errors"] += 1
        log.warning("[repetition_monitor] fail-open error in %s for request %s: %s: %s", where, rid, type(error).__name__, error)
        self.pending.pop(rid, None)
        self.states.pop(rid, None)

    def register(self, rid: str) -> None:
        self.tokens[rid] = 0
        self.counters["requests"] += 1
        try:
            self.states[rid] = self.det.start()
            self.pending[rid] = []
        except Exception as exc:
            self._fail(rid, exc, "register")

    def feed(self, rid: str, token_ids: Sequence[int], *, can_intercept: bool = True) -> Optional[str]:
        if not token_ids:
            return None
        if rid in self.tokens:
            self.tokens[rid] += len(token_ids)
        buf = self.pending.get(rid)
        if buf is None:
            return None
        try:
            buf.extend(token_ids)
            if len(buf) < BLOCK:
                return None
            k = len(buf) - len(buf) % BLOCK
            res = self.det.feed(self.states[rid], np.asarray(buf[:k], dtype=np.int64))
            del buf[:k]
        except Exception as exc:
            self._fail(rid, exc, "feed")
            return None
        if res is None:
            return None

        self.pending.pop(rid, None)
        self.states.pop(rid, None)
        self.counters["alerts"] += 1
        action = "intercept" if can_intercept else "already_finished"
        log.warning(
            "[repetition_monitor] %s repetition alert: request_id=%s fired_at=%d tokens_seen=%d reason=%s",
            action, rid, res.fired_at, self.tokens.get(rid, 0), res.reason,
        )
        if not can_intercept:
            return None
        self.counters["intercepts"] += 1
        return self.cfg.stop_prefix + res.reason

    def finish(self, rid: str, finish_reason: str) -> None:
        buf, st = self.pending.pop(rid, None), self.states.pop(rid, None)
        if buf is not None and st is not None:
            try:
                res = (self.det.feed(st, np.asarray(buf, dtype=np.int64)) if buf else None) or self.det.finish(st)
                if res.is_ill:
                    self.counters["alerts_after_end"] += 1
                    log.warning(
                        "[repetition_monitor] alert after_end: request_id=%s fired_at=%d finish_reason=%s reason=%s",
                        rid, res.fired_at, finish_reason, res.reason,
                    )
            except Exception as exc:
                self._fail(rid, exc, "finish")
        self.counters["tokens"] += self.tokens.pop(rid, 0)
        self.counters["finished"] += 1

    def abort(self, rid: str) -> None:
        self.pending.pop(rid, None)
        self.states.pop(rid, None)
        if self.tokens.pop(rid, None) is not None:
            self.counters["aborted"] += 1

    def close(self) -> None:
        self.pending.clear()
        self.states.clear()
        self.tokens.clear()
