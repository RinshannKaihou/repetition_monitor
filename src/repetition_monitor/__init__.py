"""Plug-and-play streaming repetition monitor and interceptor for vLLM V1."""

from .config import MonitorConfig, load_env_config
from .detector import BLOCK, DEFAULT_CONFIG_PATH, RepDetector, Result, State
from .serving import MonitorService
from .vocab import VocabBundle, load_vocab

__version__ = "0.2.0"

__all__ = [
    "BLOCK", "DEFAULT_CONFIG_PATH", "MonitorConfig", "MonitorService",
    "RepDetector", "Result", "State", "VocabBundle", "__version__",
    "load_env_config", "load_vocab",
]
