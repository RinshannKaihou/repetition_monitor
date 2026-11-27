"""Streaming repetition detection core."""

from .core import BLOCK
from .stream import DEFAULT_CONFIG_PATH, RepDetector, Result, State, describe, load_config
from .tool_spans import ToolSpanMatcher, ToolSpanState, detect_span_markers

__all__ = [
    "BLOCK", "DEFAULT_CONFIG_PATH", "RepDetector", "Result", "State",
    "ToolSpanMatcher", "ToolSpanState", "describe", "detect_span_markers", "load_config",
]
