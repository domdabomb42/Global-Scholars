"""Read local API credentials without echoing or persisting their values."""
from __future__ import annotations

from pathlib import Path

TOOL_ROOT = Path(__file__).resolve().parents[1]
KEY_FILES = (TOOL_ROOT / "keys.txt", TOOL_ROOT / "key.txt", TOOL_ROOT / "key. txt")
ALIASES = {"groq": ("groq",), "gemini": ("gemini",),
           "cloudflare": ("cloudflare", "cloudfare"), "openai": ("openai", "openaiapikey")}


def key_file():
    for path in KEY_FILES:
        if path.is_file():
            return path
    return None


def read_key(provider):
    path = key_file()
    if path is None:
        return None
    wanted = set(ALIASES[provider])
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        separator = ":" if ":" in line else "=" if "=" in line else None
        if separator is None:
            continue
        label, value = line.split(separator, 1)
        if label.strip().casefold().replace(" ", "") in wanted:
            return value.strip().strip('"\'') or None
    return None
