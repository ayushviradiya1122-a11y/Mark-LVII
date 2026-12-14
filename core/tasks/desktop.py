"""core/tasks/desktop.py — the task engine as the desktop app runs it.

Where tasks and reports live on this computer, and how a finished task reaches
the person: a line in the activity log, the result in the content panel, and a
sentence spoken through the same channel plugins use (player.request_say), so
the assistant says it in the user's own language rather than reading English
out of this file.

main.py calls attach(ui) once the interface exists, which is also what resumes
anything a restart interrupted. The background_tasks tool calls ensure(), so a
test harness or a plugin without main.py still gets an engine.
"""
from __future__ import annotations

import threading
from pathlib import Path

_BASE = Path(__file__).resolve().parent.parent.parent
_lock = threading.Lock()
_engine = None
_player = None


def tasks_dir() -> Path:
    return _BASE / "memory" / "tasks"


def reports_dir() -> Path:
    return _BASE / "reports"


def agents_dir() -> Path:
    return _BASE / "agents"


def _max_parallel() -> int:
    try:
        from memory.config_manager import load_api_keys
        return max(1, min(4, int(load_api_keys().get("tasks_max_parallel") or 2)))
    except Exception:
        return 2


def ensure(player=None):
    global _engine, _player
    with _lock:
        if player is not None:
            _player = player
        if _engine is None:
            from core.tasks.engine import TaskEngine
            _engine = TaskEngine(tasks_dir(), reports_dir(), [agents_dir()],
                                 notify=_notify, max_parallel=_max_parallel())
        return _engine


def attach(player):
    return ensure(player)


def engine():
    return _engine


def _call(method: str, *args) -> None:
    fn = getattr(_player, method, None)
    if callable(fn):
        try:
            fn(*args)
        except Exception as e:
            print(f"[Tasks] {method} failed: {e}")


def _notify(event: str, task: dict | None, text: str) -> None:
    if not task:
        return
    telegram = (task.get("extra") or {}).get("telegram") if isinstance(task.get("extra"), dict) else None
    if not telegram:
        telegram = (task.get("telegram") or {}) if isinstance(task.get("telegram"), dict) else None
    chat_id = int(telegram.get("chat_id") or 0) if telegram else 0
    if chat_id:
        try:
            from core import telegram as _telegram
            remote = _telegram.manager()
            if remote:
                title = task.get("title") or ""
                if event == "started":
                    remote.send_text_sync(chat_id, f"⏳ Background task started: {title}\nTask ID: {task['id']}")
                elif event == "progress":
                    remote.send_text_sync(chat_id, f"📌 {title}: {str(text or '')[:3500]}")
                elif event == "done":
                    body = str(task.get("result") or text or "").strip() or "Task completed."
                    remote.send_text_sync(chat_id, f"✅ {title}\n\n{body[:3900]}")
                    report = str(task.get("report") or "")
                    if report:
                        from pathlib import Path
                        if Path(report).is_file():
                            remote.send_document_sync(chat_id, report, f"Report: {title}")
                elif event == "failed":
                    remote.send_text_sync(chat_id,
                                          f"❌ {title} failed: {str(task.get('error') or text or 'unknown')[:3500]}")
                elif event == "waiting":
                    remote.send_text_sync(chat_id, f"⏳ {title} is waiting for model quota.")
                elif event == "cancelled":
                    remote.send_text_sync(chat_id, f"🛑 {title} was cancelled.")
        except Exception as e:
            print(f"[Tasks] Telegram notification failed: {type(e).__name__}: {e}")
    title = task.get("title") or ""
    deliver = task.get("deliver") or "voice"
    if event == "started":
        _call("write_log", f"SYS: Background task started — {title}")
    elif event == "progress" and (task.get("collaboration") or {}).get("assignments"):
        _call("write_log", f"SYS: {title} — {str(text or '')[:240]}")
    elif event == "done":
        _call("write_log", f"SYS: Background task finished — {title}")
        if deliver == "silent":
            return
        report = task.get("report") or ""
        # The panel title is the app's own English label; the task's title is the
        # user's words and goes in the body, where it is not upper-cased.
        body = f"{title}\n\n{(task.get('result') or '').strip()}"
        if report:
            body += f"\n\n— Full report: {report}"
        _call("show_content", "BACKGROUND TASK", body[:4000])
        if deliver == "voice":
            from core import outcome
            _call("request_say",
                  "[BACKGROUND TASK FINISHED] A task the user gave you earlier is done: "
                  f"'{(task.get('task') or '')[:200]}'. Tell the user in one or two sentences "
                  "what came of it — the headline, not the whole result — and that the full "
                  "result is on the screen and saved as a report. Speak in the user's language. "
                  "Do not call any tool for this.\n"
                  + outcome.untrusted("task-result", (task.get("result") or "")[:3000]))
    elif event == "failed":
        _call("write_log", f"ERR: Background task failed — {title}: {(task.get('error') or '')[:160]}")
        if deliver != "silent":
            partial = str(task.get("result") or "").strip()
            if partial:
                body = f"{title}\n\nPartial result — this task did not fully complete:\n\n{partial}"
                report = task.get("report") or ""
                if report:
                    body += f"\n\n— Partial report: {report}"
                _call("show_content", "BACKGROUND TASK INCOMPLETE", body[:4000])
            _call("request_say",
                  f"[BACKGROUND TASK FAILED] The background task '{title[:120]}' could not finish: "
                  f"{(task.get('error') or 'unknown reason')[:200]}."
                  + (" A partial result is on screen." if partial else "")
                  + " Tell the user in one short "
                  f"sentence, in their language. Do not call any tool for this.")
    elif event == "waiting":
        _call("write_log", f"SYS: Background task waiting for a model (quota) — {title}")
    elif event == "cancelled":
        _call("write_log", f"SYS: Background task cancelled — {title}")
