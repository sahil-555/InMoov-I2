"""Tiny YAML config loader. PyYAML is imported lazily so this module imports fine
even before the venv is populated (the test suite only needs the import to succeed).
"""
from __future__ import annotations

import os
from pathlib import Path


def load_yaml(path: str | Path) -> dict:
    import yaml  # lazy: only needed when actually loading a config at runtime

    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def repo_root() -> Path:
    # src/inmoov_grasp/common/config.py -> repo root is 4 parents up.
    return Path(__file__).resolve().parents[3]


def load_dotenv(path: str | Path | None = None) -> dict[str, str]:
    """Parse a gitignored ``.env`` (KEY=VALUE per line) into a dict WITHOUT mutating
    os.environ and with no third-party dependency. Missing file -> empty dict.
    Blank lines and '#' comments are ignored; surrounding quotes are stripped.
    """
    p = Path(path) if path is not None else repo_root() / ".env"
    out: dict[str, str] = {}
    if not p.exists():
        return out
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        out[key.strip()] = val.strip().strip('"').strip("'")
    return out


def get_secret(name: str, dotenv_path: str | Path | None = None) -> str | None:
    """Resolve a secret: os.environ first (12-factor), then a gitignored ``.env``.
    Returns None if unset so callers can fall back to offline behaviour."""
    val = os.environ.get(name)
    if val:
        return val
    return load_dotenv(dotenv_path).get(name)
