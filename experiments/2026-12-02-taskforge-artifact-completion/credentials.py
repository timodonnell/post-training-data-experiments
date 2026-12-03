"""Read generation/evaluation credentials without storing them in artifacts."""

import os


def api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("Set OPENROUTER_API_KEY before making OpenRouter requests.")
    return key
