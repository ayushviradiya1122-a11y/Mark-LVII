"""Append-only transcript archive for the desktop chat panel.

Clearing the panel adds a visibility marker; it does not delete archived
messages or touch the assistant's long-term facts.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

_PATH = Path(__file__).resolve().parent / "chat_history.jsonl"
_LOCK = threading.Lock()


def _append(event: dict) -> None:
    _PATH.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, _PATH.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False) + "\n")


def append_message(tag: str, label: str, text: str) -> None:
    if tag not in ("you", "ai") or not str(text or "").strip():
        return
    _append({
        "type": "message",
        "tag": tag,
        "label": str(label or "").strip(),
        "text": str(text),
        "at": time.time(),
    })


def clear_view() -> None:
    """Hide earlier transcript entries in the UI without deleting their data."""
    _append({"type": "clear", "at": time.time()})


def visible_messages() -> list[dict]:
    """Return conversation messages after the most recent UI-clear marker."""
    if not _PATH.exists():
        return []

    messages: list[dict] = []
    with _LOCK, _PATH.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[ChatHistory] Ignoring malformed entry on line {line_number}: {exc}")
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "clear":
                messages.clear()
            elif (event.get("type") == "message"
                  and event.get("tag") in ("you", "ai")
                  and str(event.get("text") or "").strip()):
                messages.append(event)
    return messages
