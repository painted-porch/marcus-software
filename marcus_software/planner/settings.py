"""
Which language model the planner asks, and with which key.

The planner reads the ``ai`` section of the configuration file of the Marcus
server, ``config_marcus.json``, so that there is one place to say it. No other
section is read.
"""

import json
import logging
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

#: The file read when nobody names one.
DEFAULT_FILE = "config_marcus.json"
#: The model when the file names none. The kernel's own default was retired by
#: Anthropic on 2026-04-20.
DEFAULT_MODEL = "claude-haiku-4-5-20251001"
#: The variables a key is taken from when the file has none.
KEY_VARIABLES = {
    "anthropic_api_key": ("CLAUDE_API_KEY",),
    "openai_api_key": ("OPENAI_API_KEY",),
}


@dataclass
class AISettings:
    """The ``ai`` section, with the defaults the Marcus server has."""

    provider: str = "anthropic"
    anthropic_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    local_model: Optional[str] = None
    local_url: Optional[str] = None
    local_key: Optional[str] = None
    cloud_api_key: Optional[str] = None
    cloud_url: Optional[str] = None
    model: Optional[str] = DEFAULT_MODEL
    temperature: float = 0.7
    max_tokens: int = 4096
    enabled: bool = True


@dataclass
class Settings:
    """What the planner knows of the configuration."""

    ai: AISettings = field(default_factory=AISettings)


_settings: Optional[Settings] = None


def _value(raw: Any) -> Any:
    """Return a value of the file, ``"${NAME}"`` standing for that variable."""
    if isinstance(raw, str) and raw.startswith("${") and raw.endswith("}"):
        return os.environ.get(raw[2:-1])
    return raw


def load(path: Optional[str] = None) -> Settings:
    """
    Read the settings and use them from now on.

    Parameters
    ----------
    path : Optional[str]
        The configuration file. None takes the one ``MARCUS_CONFIG`` names, or
        ``config_marcus.json`` in the working directory.

    Returns
    -------
    Settings
        The settings; the defaults when nobody named a file and there is none.

    Raises
    ------
    FileNotFoundError
        When a file was named and is not there.
    ValueError
        When the file is not a JSON object, or ``MARCUS_AI_ENABLED`` is
        neither true nor false.
    """
    global _settings
    named = path or os.environ.get("MARCUS_CONFIG")
    file = Path(named or DEFAULT_FILE).expanduser()
    section: Dict[str, Any] = {}
    if named or file.exists():
        content = json.loads(file.read_text())
        if not isinstance(content, dict):
            raise ValueError(f"{file} does not hold a JSON object")
        section = content.get("ai") or {}
    known = {f.name for f in fields(AISettings)}
    ai = AISettings(**{k: _value(v) for k, v in section.items() if k in known})
    for key, variables in KEY_VARIABLES.items():
        if not getattr(ai, key):
            found = (os.environ[name] for name in variables if os.environ.get(name))
            setattr(ai, key, next(found, None))
    switch = os.environ.get("MARCUS_AI_ENABLED")
    if switch is not None:
        if switch.lower() not in ("true", "false"):
            raise ValueError(f"MARCUS_AI_ENABLED is {switch!r}; use true or false")
        ai.enabled = switch.lower() == "true"
    _settings = Settings(ai)
    return _settings


def get_config() -> Settings:
    """Return the settings, read once."""
    return _settings or load()
