"""Standalone smoke test verifying Sarvam AI API connectivity."""

from __future__ import annotations

import sys
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_sarvam_client, get_settings  # noqa: E402


def main() -> int:
    settings = get_settings()
    if not settings.sarvam_key_configured:
        print(
            "SKIP / ACTION REQUIRED: SARVAM_API_KEY is missing or still set to the "
            "placeholder value.\n"
            "Copy backend/.env.example to backend/.env and set your real "
            "SARVAM_API_KEY from https://dashboard.sarvam.ai, then re-run this script."
        )
        return 1

    client = get_sarvam_client()
    prompt = (
        "Reply with a 5-word Devanagari Hindi + English greeting for a STEM student."
    )

    started = time.perf_counter()
    response = client.chat.completions(
        model="sarvam-105b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=40,
    )
    latency_ms = round((time.perf_counter() - started) * 1000, 2)

    reply = ""
    if getattr(response, "choices", None):
        first_choice = response.choices[0]
        message = getattr(first_choice, "message", None)
        if message is not None:
            reply = (getattr(message, "content", "") or "").strip()

    print(f"PASS | latency_ms={latency_ms} | reply={reply}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
