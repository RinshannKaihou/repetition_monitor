"""Environment-based configuration and validation for repetition_monitor."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Mapping, Optional

from .detector.stream import DEFAULT_CONFIG_PATH, load_config

MODES = ("off", "intercept")
TOOL_CALL_MODES = ("exclude", "off")
DEFAULT_STOP_PREFIX = "repetition_monitor: "


@dataclass(frozen=True)
class MonitorConfig:
    """Validated runtime settings for MonitorService and the vLLM plugin."""

    mode: str = "off"
    tool_call: str = "exclude"
    think_end: Any = "auto"                  # "auto" | None | int
    config: Any = DEFAULT_CONFIG_PATH        # path or dict
    tokenizer: Optional[str] = None          # optional explicit tokenizer / model dir / .npz override
    stop_prefix: str = DEFAULT_STOP_PREFIX

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @property
    def tool_spans_arg(self) -> Any:
        return "auto" if self.tool_call == "exclude" else None


def _parse_think_end(raw: str) -> Any:
    val = raw.strip()
    low = val.lower()
    if not val or low == "auto":
        return "auto"
    if low == "none":
        return None
    try:
        tid = int(val)
    except ValueError as exc:
        raise ValueError(f"REP_MONITOR_THINK_END={raw!r}: expected 'auto', 'none', or a non-negative integer") from exc
    if tid < 0:
        raise ValueError(f"REP_MONITOR_THINK_END={raw!r}: token id must be >= 0")
    return tid


def load_env_config(env: Optional[Mapping[str, str]] = None) -> MonitorConfig:
    """Parse and validate REP_MONITOR_* environment variables."""
    src = os.environ if env is None else env
    mode = (src.get("REP_MONITOR_MODE", "off") or "off").strip().lower()
    if mode not in MODES:
        raise ValueError(f"REP_MONITOR_MODE={mode!r}: expected one of {MODES}")
    if mode == "off":
        return MonitorConfig(mode="off")

    tool_call = (src.get("REP_MONITOR_TOOL_CALL", "exclude") or "exclude").strip().lower()
    if tool_call not in TOOL_CALL_MODES:
        raise ValueError(f"REP_MONITOR_TOOL_CALL={tool_call!r}: expected one of {TOOL_CALL_MODES}")

    think_end = _parse_think_end(src.get("REP_MONITOR_THINK_END", "auto") or "auto")
    raw_cfg = (src.get("REP_MONITOR_CONFIG", "") or "").strip()
    cfg_path = DEFAULT_CONFIG_PATH if not raw_cfg or raw_cfg == "m4_2" else os.path.expanduser(raw_cfg)
    load_config(cfg_path)

    raw_tok = (src.get("REP_MONITOR_TOKENIZER", "") or "").strip()
    tokenizer = os.path.expanduser(raw_tok) if raw_tok else None
    stop_prefix = src.get("REP_MONITOR_STOP_PREFIX") or DEFAULT_STOP_PREFIX
    return MonitorConfig(mode=mode, tool_call=tool_call, think_end=think_end, config=cfg_path, tokenizer=tokenizer, stop_prefix=stop_prefix)
