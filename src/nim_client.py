"""Shared NVIDIA NIM client helpers.

NIM exposes an OpenAI-compatible API at https://integrate.api.nvidia.com/v1,
so the standard `openai` package is the only client dependency. Every script
that talks to NIM (synthetic_data.py, evaluate.py) goes through this module,
which handles .env loading, missing-key guidance, and retry with backoff.
"""

from __future__ import annotations

import os
import sys
import time

from openai import OpenAI

NIM_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "meta/llama-3.3-70b-instruct"

_MISSING_KEY_MSG = """\
NVIDIA_API_KEY is not set (or is still the placeholder from .env.example).

Get a free key in about two minutes:
  1. Go to https://build.nvidia.com and sign up (free, no credit card).
  2. Open any model page, e.g. meta/llama-3.3-70b-instruct.
  3. Click "Get API Key" and copy the key starting with nvapi-.
  4. Copy .env.example to .env and paste the key into NVIDIA_API_KEY.

The free credits cover the entire synthetic-data + evaluation loop in this
repo — you spend nothing until you rent GPU hours for the actual training.
"""


def load_dotenv_if_present() -> None:
    """Load .env if python-dotenv is installed; silently continue otherwise."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv()


def get_client() -> OpenAI:
    """Return an OpenAI client pointed at NIM, or exit with setup instructions."""
    load_dotenv_if_present()
    api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not api_key or api_key.upper().startswith("NVAPI-XXXX"):
        sys.exit(_MISSING_KEY_MSG)
    return OpenAI(base_url=NIM_BASE_URL, api_key=api_key)


def get_model() -> str:
    """Chat model to use — override with NIM_MODEL in .env."""
    return os.environ.get("NIM_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def chat(
    client: OpenAI,
    messages: list,
    model: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    retries: int = 3,
) -> str:
    """One chat completion with exponential-backoff retry. Returns message text."""
    model = model or get_model()
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = resp.choices[0].message.content
            return (content or "").strip()
        except Exception as err:  # noqa: BLE001 — network/API errors vary by SDK version
            last_err = err
            wait = 2 * (2**attempt)
            print(
                f"  [warn] NIM call failed ({type(err).__name__}: {err}); "
                f"retry {attempt + 1}/{retries} in {wait}s",
                file=sys.stderr,
            )
            time.sleep(wait)
    raise RuntimeError(f"NIM request failed after {retries} attempts: {last_err}")
