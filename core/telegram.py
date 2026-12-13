"""Telegram remote interface for MARK LVII.

This is a thin long-polling transport. Incoming text is routed by the owning
application callback into MARK LVII's normal conversation/session; this module
does not maintain or call a separate model.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import mimetypes
import re
import threading
import time
from pathlib import Path
from typing import Awaitable, Callable, Optional
from datetime import datetime, timezone

import httpx

from memory.config_manager import (
    get_plugin_config,
    get_plugin_enabled,
)

NAMESPACE = "telegram_remote"
BASE_DIR = Path(__file__).resolve().parent.parent
STATE_PATH = BASE_DIR / "memory" / "telegram_state.json"
UPLOADS_DIR = BASE_DIR / "uploads" / "telegram"


def _read_state() -> dict:
    try:
        data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_state(data: dict) -> None:
    try:
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE_PATH.with_name(STATE_PATH.name + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(STATE_PATH)
    except Exception as e:
        print(f"[Telegram] Could not persist state: {type(e).__name__}")


def _safe_name(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "").strip())
    return name[:180] or "attachment"


class TelegramRemote:
    def __init__(
        self,
        on_text: Optional[Callable[[dict, list[str]], Awaitable[None]]] = None,
        on_file: Optional[Callable[[dict], Awaitable[None]]] = None,
        log=None,
    ):
        self.on_text = on_text
        self.on_file = on_file
        self.log = log or (lambda _text: None)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._task: Optional[asyncio.Task] = None
        self._client: Optional[httpx.AsyncClient] = None
        self._running = False
        self._stop_requested = False
        self._last_error = ""
        self._reported_error = ""
        self._last_update = 0
        self._last_received = ""
        self._last_sent = ""
        self._last_chat_id = 0
        self._processed: set[int] = set()
        self._files: dict[str, list[str]] = {}
        self._delivery_log: list[dict] = []
        self._sent_hashes: set[str] = set()
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        state = _read_state()
        try:
            self._last_update = int(state.get("last_update") or 0)
        except Exception:
            self._last_update = 0
        try:
            self._last_chat_id = int(state.get("last_chat_id") or 0)
        except Exception:
            self._last_chat_id = 0
        for key, value in (state.get("file_context") or {}).items():
            if isinstance(value, list):
                self._files[str(key)] = [str(p) for p in value[-20:] if isinstance(p, str)]

    def _token(self) -> str:
        return str(get_plugin_config(NAMESPACE).get("bot_token") or "").strip()

    def configured(self) -> bool:
        return bool(get_plugin_enabled("telegram_remote") and self._token())

    def running(self) -> bool:
        return self._running

    def status(self) -> dict:
        return {
            "configured": bool(self._token()),
            "enabled": bool(get_plugin_enabled("telegram_remote")),
            "running": self._running,
            "last_error": self._last_error,
            "last_received": self._last_received,
            "last_sent": self._last_sent,
            "chat_id": self._last_chat_id,
        }

    def _set_error(self, message: str) -> None:
        token = self._token()
        safe = str(message or "unknown error")
        if token:
            safe = safe.replace(token, "[redacted]")
        if safe == self._reported_error:
            self._last_error = safe
            return
        self._last_error = safe
        self._reported_error = safe
        self.log(f"ERR: Telegram connection — {safe}")

    def _clear_error(self) -> None:
        if self._last_error:
            self.log("SYS: Telegram connection restored.")
        self._last_error = ""
        self._reported_error = ""

    def start(self, loop: Optional[asyncio.AbstractEventLoop] = None) -> str:
        if not get_plugin_enabled("telegram_remote"):
            self._running = False
            return "Telegram integration is disabled."
        if not self._token():
            self._running = False
            return "Bot token is not configured."
        if self._running:
            return "Telegram polling is already running."
        if loop is None:
            loop = self._loop
        if loop is None:
            return "MARK LVII event loop is not ready."
        self._loop = loop
        self._stop_requested = False
        def _launch():
            if self._running and self._task and not self._task.done():
                return
            self._task = loop.create_task(self._run(), name="telegram-poller")
        loop.call_soon_threadsafe(_launch)
        self._running = True
        self.log("SYS: Telegram remote connection starting.")
        return "Telegram polling started."

    def stop(self) -> str:
        self._stop_requested = True
        self._running = False
        try:
            current_task = asyncio.current_task()
        except RuntimeError:
            current_task = None
        if self._task and not self._task.done() and self._task is not current_task:
            self._task.cancel()
        self._task = None
        self.log("SYS: Telegram remote connection stopped.")
        return "Telegram polling stopped."

    def _authorized_ids(self) -> set[int]:
        cfg = get_plugin_config(NAMESPACE)
        raw = str(cfg.get("authorized_user_ids") or cfg.get("authorized_ids") or "")
        found = set()
        for match in re.findall(r"-?\d+", raw):
            try:
                found.add(int(match))
            except Exception:
                pass
        return found

    def _authorized_chat_ids(self) -> set[int]:
        cfg = get_plugin_config(NAMESPACE)
        raw = str(cfg.get("authorized_chat_ids") or "")
        return {
            int(match)
            for match in re.findall(r"-?\d+", raw)
            if match
        }

    def _is_authorized(self, message: dict) -> bool:
        user = message.get("from") or {}
        chat = message.get("chat") or {}
        users = self._authorized_ids()
        chats = self._authorized_chat_ids()
        user_id = int(user.get("id") or 0)
        chat_id = int(chat.get("id") or 0)
        if not users or user_id not in users:
            return False
        if chats and chat_id not in chats:
            return False
        return True

    async def _api(self, method: str, **kwargs):
        token = self._token()
        if not token:
            raise RuntimeError("Bot token is not configured")
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(35.0))
        url = f"https://api.telegram.org/bot{token}/{method}"
        response = await self._client.post(url, json=kwargs)
        if response.status_code == 429:
            retry = int((response.json().get("parameters") or {}).get("retry_after") or 5)
            await asyncio.sleep(min(retry, 60))
        response.raise_for_status()
        data = response.json()
        if not data.get("ok"):
            raise RuntimeError(str(data.get("description") or "Telegram API error"))
        return data.get("result")

    async def _send_text(self, chat_id: int, text: str, reply_markup=None) -> bool:
        text = str(text or "").strip()
        if not text:
            return False
        for i in range(0, len(text), 3900):
            chunk = text[i:i + 3900]
            kwargs = {"chat_id": chat_id, "text": chunk,
                      "disable_web_page_preview": True}
            if reply_markup is not None:
                kwargs["reply_markup"] = reply_markup
            await self._api("sendMessage", **kwargs)
            self._last_sent = time.strftime("%Y-%m-%d %H:%M:%S")
        return True

    def send_text_sync(self, chat_id: int, text: str) -> None:
        if not self._loop or not self._running:
            return
        async def _send():
            try:
                await self._send_text(int(chat_id), str(text))
            except Exception as e:
                self._set_error(f"send failed: {type(e).__name__}: {e}")
        self._loop.call_soon_threadsafe(asyncio.create_task, _send())

    def send_document_sync(self, chat_id: int, path: str, caption: str = "") -> None:
        if not self._loop or not self._running:
            return
        async def _send():
            await self.send_document(int(chat_id), str(path), str(caption))
        self._loop.call_soon_threadsafe(asyncio.create_task, _send())

    async def send_text(self, chat_id: int, text: str) -> bool:
        try:
            return await self._send_text(int(chat_id), str(text))
        except Exception as e:
            self._set_error(f"send failed: {type(e).__name__}: {e}")
            return False

    def _delivery_record(
        self,
        *,
        chat_id: int,
        source: str,
        method: str,
        media_type: str,
        file_path: str = "",
        status: str,
        error: str = "",
    ) -> dict:
        record = {
            "chat_id": int(chat_id),
            "source": str(source),
            "method": method,
            "media_type": media_type,
            "file_path": str(file_path),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "error": str(error)[:500],
        }
        self._delivery_log.append(record)
        self._delivery_log[:] = self._delivery_log[-200:]
        safe_error = f" error={record['error']}" if record["error"] else ""
        self.log(
            f"[Telegram delivery] method={method} chat_id={chat_id} "
            f"media={media_type} status={status}{safe_error}"
        )
        return record

    def _authorized_destination(self, chat_id: int) -> bool:
        allowed = self._authorized_chat_ids()
        return not allowed or int(chat_id) in allowed

    async def send_file(
        self,
        chat_id: int,
        path: str,
        caption: str = "",
        source: str = "generated",
    ) -> bool:
        """Unified file/media delivery path for Telegram Bot API output."""
        p = Path(path)
        if not p.is_file():
            self._delivery_record(
                chat_id=chat_id, source=source, method="sendDocument",
                media_type="file", file_path=str(p), status="failed",
                error="file does not exist",
            )
            return False
        try:
            if p.stat().st_size == 0:
                raise ValueError("file is empty")
            if p.stat().st_size > 50 * 1024 * 1024:
                raise ValueError("Telegram send limit is 50 MB")
            if not self._authorized_destination(int(chat_id)):
                raise PermissionError("chat ID is not in the authorized chat allowlist")
        except Exception as e:
            self._set_error(f"delivery failed: {type(e).__name__}: {e}")
            self._delivery_record(
                chat_id=chat_id, source=source, method="sendDocument",
                media_type=p.suffix.lower().lstrip(".") or "file",
                file_path=str(p), status="failed", error=f"{type(e).__name__}: {e}",
            )
            return False

        suffix = p.suffix.lower()
        if suffix in (".jpg", ".jpeg", ".png", ".webp"):
            return await self.send_photo(int(chat_id), str(p), caption, source)
        if suffix in (".mp4", ".mov", ".mkv", ".avi"):
            return await self.send_video(int(chat_id), str(p), caption, source)
        if suffix in (".ogg", ".oga"):
            return await self.send_voice(int(chat_id), str(p), caption, source)
        if suffix in (".mp3", ".m4a", ".aac", ".wav", ".flac"):
            return await self.send_audio(int(chat_id), str(p), caption, source)
        return await self.send_document(int(chat_id), str(p), caption, source)

    async def send_photo(
        self, chat_id: int, path: str, caption: str = "", source: str = "camera"
    ) -> bool:
        try:
            p = Path(path)
            if not p.is_file():
                return False
            return await self.send_photo_bytes(
                chat_id, p.read_bytes(), p.name, caption, source
            )
        except Exception as e:
            self._set_error(f"photo send failed: {type(e).__name__}: {e}")
            return False

    async def send_photo_bytes(
        self, chat_id: int, data: bytes, filename: str = "camera.jpg",
        caption: str = "", source: str = "camera",
    ) -> bool:
        try:
            if not data:
                raise ValueError("photo is empty")
            if len(data) > 10 * 1024 * 1024:
                raise ValueError("Telegram sendPhoto limit is 10 MB")
            if not self._authorized_destination(int(chat_id)):
                raise PermissionError("chat ID is not in the authorized chat allowlist")
            media_type = mimetypes.guess_type(filename)[0] or "image/jpeg"
            digest = hashlib.sha256(data).hexdigest()
            key = f"{chat_id}:photo:{digest}"
            if key in self._sent_hashes:
                self._delivery_record(
                    chat_id=chat_id, source=source, method="sendPhoto",
                    media_type=media_type, status="duplicate-suppressed",
                )
                return True
            token = self._token()
            url = f"https://api.telegram.org/bot{token}/sendPhoto"
            last_error = ""
            for attempt in range(3):
                try:
                    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0)) as client:
                        response = await client.post(
                            url,
                            data={"chat_id": str(chat_id), "caption": str(caption)[:1024]},
                            files={
                                "photo": (
                                    Path(filename).name,
                                    data,
                                    media_type,
                                )
                            },
                        )
                        response.raise_for_status()
                        body = response.json()
                        if not body.get("ok"):
                            raise RuntimeError(str(body.get("description") or "sendPhoto failed"))
                    self._sent_hashes.add(key)
                    self._last_sent = time.strftime("%Y-%m-%d %H:%M:%S")
                    self._delivery_record(
                        chat_id=chat_id, source=source, method="sendPhoto",
                        media_type=media_type, status="delivered",
                    )
                    return True
                except httpx.HTTPStatusError as e:
                    code = e.response.status_code
                    last_error = f"HTTP {code}: {e}"
                    if code in (400, 401, 403, 413):
                        break
                except Exception as e:
                    last_error = f"{type(e).__name__}: {e}"
                if attempt < 2:
                    await asyncio.sleep(1.0 * (attempt + 1))
            raise RuntimeError(last_error or "sendPhoto failed")
        except Exception as e:
            self._set_error(f"photo send failed: {type(e).__name__}: {e}")
            self._delivery_record(
                chat_id=chat_id, source=source, method="sendPhoto",
                media_type="image/jpeg", status="failed",
                error=f"{type(e).__name__}: {e}",
            )
            return False

    async def send_document(self, chat_id: int, path: str, caption: str = "", source: str = "generated") -> bool:
        try:
            p = Path(path)
            if not p.is_file():
                return False
            if p.stat().st_size > 50 * 1024 * 1024:
                raise ValueError("Telegram sendDocument limit is 50 MB")
            if not self._authorized_destination(int(chat_id)):
                raise PermissionError("chat ID is not in the authorized chat allowlist")
            token = self._token()
            url = f"https://api.telegram.org/bot{token}/sendDocument"
            async with httpx.AsyncClient(timeout=httpx.Timeout(60.0)) as client:
                with p.open("rb") as fh:
                    response = await client.post(
                        url,
                        data={"chat_id": str(chat_id), "caption": str(caption)[:1024]},
                        files={"document": (p.name, fh, "application/octet-stream")},
                    )
                response.raise_for_status()
                if not response.json().get("ok"):
                    raise RuntimeError(str(response.json().get("description") or "sendDocument failed"))
            self._last_sent = time.strftime("%Y-%m-%d %H:%M:%S")
            self._delivery_record(
                chat_id=chat_id, source=source, method="sendDocument",
                media_type=p.suffix.lower().lstrip(".") or "file",
                file_path=str(p), status="delivered",
            )
            return True
        except Exception as e:
            self._set_error(f"document send failed: {type(e).__name__}: {e}")
            self._delivery_record(
                chat_id=chat_id, source=source, method="sendDocument",
                media_type=Path(path).suffix.lower().lstrip(".") or "file",
                file_path=str(path), status="failed", error=f"{type(e).__name__}: {e}",
            )
            return False

    async def _send_media_upload(
        self,
        chat_id: int,
        path: str,
        method: str,
        field: str,
        mime_type: str,
        caption: str = "",
        source: str = "generated",
    ) -> bool:
        p = Path(path)
        if not p.is_file():
            self._delivery_record(
                chat_id=chat_id, source=source, method=method,
                media_type=field, file_path=str(p), status="failed",
                error="file does not exist",
            )
            return False
        try:
            if p.stat().st_size == 0:
                raise ValueError("file is empty")
            if p.stat().st_size > 50 * 1024 * 1024:
                raise ValueError("Telegram media upload limit is 50 MB")
            if not self._authorized_destination(int(chat_id)):
                raise PermissionError("chat ID is not in the authorized chat allowlist")
            token = self._token()
            url = f"https://api.telegram.org/bot{token}/{method}"
            for attempt in range(3):
                try:
                    with p.open("rb") as fh:
                        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0)) as client:
                            response = await client.post(
                                url,
                                data={"chat_id": str(chat_id), "caption": str(caption)[:1024]},
                                files={field: (p.name, fh, mime_type)},
                            )
                    response.raise_for_status()
                    body = response.json()
                    if not body.get("ok"):
                        raise RuntimeError(str(body.get("description") or f"{method} failed"))
                    self._last_sent = time.strftime("%Y-%m-%d %H:%M:%S")
                    self._delivery_record(
                        chat_id=chat_id, source=source, method=method,
                        media_type=mime_type, file_path=str(p), status="delivered",
                    )
                    return True
                except httpx.HTTPStatusError as e:
                    code = e.response.status_code
                    error = f"HTTP {code}: {e}"
                    if code in (400, 401, 403, 413):
                        raise RuntimeError(error)
                except RuntimeError:
                    raise
                except Exception as e:
                    error = f"{type(e).__name__}: {e}"
                if attempt < 2:
                    await asyncio.sleep(1.0 * (attempt + 1))
            raise RuntimeError(error)
        except Exception as e:
            self._set_error(f"{field} send failed: {type(e).__name__}: {e}")
            self._delivery_record(
                chat_id=chat_id, source=source, method=method,
                media_type=mime_type, file_path=str(p),
                status="failed", error=f"{type(e).__name__}: {e}",
            )
            return False

    async def send_video(self, chat_id: int, path: str, caption: str = "", source: str = "generated") -> bool:
        return await self._send_media_upload(
            chat_id, path, "sendVideo", "video", "video/mp4", caption, source
        )

    async def send_audio(self, chat_id: int, path: str, caption: str = "", source: str = "generated") -> bool:
        return await self._send_media_upload(
            chat_id, path, "sendAudio", "audio", "audio/mpeg", caption, source
        )

    async def send_voice(self, chat_id: int, path: str, caption: str = "", source: str = "generated") -> bool:
        return await self._send_media_upload(
            chat_id, path, "sendVoice", "voice", "audio/ogg", caption, source
        )

    def file_context(self, chat_id: int) -> list[str]:
        return list(self._files.get(str(chat_id), []))

    def _remember_file(self, chat_id: int, path: Path) -> None:
        key = str(chat_id)
        paths = self._files.setdefault(key, [])
        value = str(path)
        if value not in paths:
            paths.append(value)
        self._files[key] = paths[-20:]
        state = _read_state()
        state["last_update"] = self._last_update
        state["file_context"] = self._files
        _write_state(state)

    async def _download_file(self, file_id: str, original_name: str, chat_id: int) -> Optional[Path]:
        try:
            info = await self._api("getFile", file_id=file_id)
            rel = str(info.get("file_path") or "")
            if not rel:
                return None
            token = self._token()
            url = f"https://api.telegram.org/file/bot{token}/{rel}"
            async with httpx.AsyncClient(timeout=httpx.Timeout(90.0)) as client:
                response = await client.get(url)
                response.raise_for_status()
            if len(response.content) > 50 * 1024 * 1024:
                await self._send_text(chat_id, "That file is over my 50 MB download limit.")
                return None
            chat_dir = UPLOADS_DIR / str(chat_id)
            chat_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            suffix = Path(rel).suffix or Path(original_name).suffix
            name = _safe_name(original_name or f"telegram-{stamp}{suffix}")
            path = chat_dir / f"{stamp}-{name}"
            path.write_bytes(response.content)
            self._remember_file(chat_id, path)
            return path
        except Exception as e:
            self._set_error(f"download failed: {type(e).__name__}: {e}")
            await self._send_text(chat_id, f"Could not download that attachment: {type(e).__name__}.")
            return None

    async def _handle_command(self, message: dict, text: str) -> bool:
        chat_id = int(message["chat"]["id"])
        command = text.strip().split(maxsplit=1)[0].lower().split("@", 1)[0]
        if command == "/start":
            await self._send_text(
                chat_id,
                "MARK LVII remote interface connected.\n"
                "Send a task or /help for commands.",
            )
            return True
        if command == "/help":
            await self._send_text(
                chat_id,
                "/status - connection and system status\n"
                "/tasks - recent background tasks\n"
                "/cancel - cancel the latest running task\n"
                "/new - start a new file context\n"
                "/files - list recent received files\n"
                "/memory - memory guidance\n"
                "/settings - Telegram configuration\n"
                "/confirm - approve a pending dangerous action\n"
                "/cancelconfirm - cancel a pending dangerous action\n"
                "/stop - disable Telegram remote access",
            )
            return True
        if command == "/status":
            status = self.status()
            await self._send_text(
                chat_id,
                "MARK LVII Telegram status:\n"
                f"- running: {'yes' if status['running'] else 'no'}\n"
                f"- configured: {'yes' if status['configured'] else 'no'}\n"
                f"- last received: {status['last_received'] or 'none'}\n"
                f"- last sent: {status['last_sent'] or 'none'}\n"
                f"- error: {status['last_error'] or 'none'}",
            )
            return True
        if command == "/tasks":
            try:
                from core.tasks import desktop
                engine = desktop.ensure()
                rows = []
                for task in engine.list(10):
                    rows.append(
                        f"{task['id']} [{task['status']}] {task['title'][:60]}"
                    )
                await self._send_text(chat_id, "\n".join(rows) if rows else "No background tasks.")
            except Exception as e:
                await self._send_text(chat_id, f"Could not read tasks: {type(e).__name__}.")
            return True
        if command == "/cancel":
            try:
                from core.tasks import desktop
                engine = desktop.ensure()
                active = [t for t in engine.list(20) if t["status"] in ("queued", "scheduled", "running", "waiting_quota")]
                if active and engine.cancel(active[0]["id"]):
                    await self._send_text(chat_id, f"Cancelled task {active[0]['id']}.")
                else:
                    await self._send_text(chat_id, "There is no running task to cancel.")
            except Exception as e:
                await self._send_text(chat_id, f"Could not cancel task: {type(e).__name__}.")
            return True
        if command == "/new":
            self._files[str(chat_id)] = []
            await self._send_text(chat_id, "Started a new Telegram file context.")
            return True
        if command == "/files":
            files = self.file_context(chat_id)
            await self._send_text(
                chat_id,
                "Recent received files:\n" + "\n".join(files[-10:])
                if files else "No received files in this conversation.",
            )
            return True
        if command == "/memory":
            await self._send_text(
                chat_id,
                "Memory can be managed naturally. Say 'remember that...' or "
                "'forget my saved preference about ...'.",
            )
            return True
        if command == "/settings":
            await self._send_text(
                chat_id,
                "Open MARK LVII, choose ⚙ PLUGIN SETTINGS, and configure Telegram.",
            )
            return True
        if command == "/confirm":
            try:
                from core.confirm import pending_title, resolve
                if not pending_title():
                    await self._send_text(chat_id, "There is no pending confirmation.")
                else:
                    resolve(True)
                    await self._send_text(chat_id, "Confirmation accepted.")
            except Exception as e:
                await self._send_text(chat_id, f"Could not confirm: {type(e).__name__}.")
            return True
        if command == "/cancelconfirm":
            try:
                from core.confirm import pending_title, resolve
                if not pending_title():
                    await self._send_text(chat_id, "There is no pending confirmation.")
                else:
                    resolve(False)
                    await self._send_text(chat_id, "Confirmation cancelled.")
            except Exception as e:
                await self._send_text(chat_id, f"Could not cancel confirmation: {type(e).__name__}.")
            return True
        if command == "/stop":
            try:
                from memory.config_manager import save_plugin_enabled
                save_plugin_enabled("telegram_remote", False)
                self.stop()
                await self._send_text(chat_id, "Telegram remote access disabled.")
            except Exception as e:
                await self._send_text(chat_id, f"Could not disable Telegram: {type(e).__name__}.")
            return True
        return False

    async def _handle_update(self, update: dict) -> None:
        update_id = int(update.get("update_id") or 0)
        if update_id in self._processed:
            return
        message = update.get("message") or update.get("edited_message")
        if not isinstance(message, dict):
            self._processed.add(update_id)
            return
        chat = message.get("chat") or {}
        chat_id = int(chat.get("id") or 0)
        user = message.get("from") or {}
        if not chat_id:
            self._processed.add(update_id)
            return
        if not self._is_authorized(message):
            user_id = int(user.get("id") or 0)
            sent = await self.send_text(
                chat_id,
                "Unauthorized Telegram account.\n"
                f"Telegram user ID: {user_id}\n"
                "Add this ID to Authorized Telegram user IDs in MARK LVII.",
            )
            if not sent:
                self._set_error("Received a message but could not reply; verify the bot token and Telegram API connection.")
            else:
                self.log(f"SYS: Rejected unauthorized Telegram user ID {user_id}.")
            self._processed.add(update_id)
            self._last_update = max(self._last_update, update_id)
            state = _read_state()
            state["last_update"] = self._last_update
            state["file_context"] = self._files
            _write_state(state)
            return

        text = str(message.get("text") or message.get("caption") or "").strip()
        self._last_chat_id = chat_id
        self._last_received = time.strftime("%Y-%m-%d %H:%M:%S")
        state = _read_state()
        state["last_chat_id"] = chat_id
        _write_state(state)
        if text.startswith("/") and await self._handle_command(message, text):
            self._processed.add(update_id)
            self._last_update = max(self._last_update, update_id)
            state = _read_state()
            state["last_update"] = self._last_update
            state["file_context"] = self._files
            _write_state(state)
            return

        context_files = self.file_context(chat_id)
        meta = {
            "source": "Telegram",
            "chat_id": chat_id,
            "user_id": int(user.get("id") or 0),
            "message_id": int(message.get("message_id") or 0),
            "timestamp": int(message.get("date") or 0),
            "message_type": "text",
            "text": text,
            "files": context_files,
        }

        file_path: Optional[Path] = None
        original_name = ""
        file_id = ""
        if message.get("photo"):
            photos = message["photo"]
            largest = photos[-1] if photos else {}
            file_id = str(largest.get("file_id") or "")
            original_name = f"telegram-photo-{message.get('message_id') or 'image'}.jpg"
            meta["message_type"] = "photo"
        elif message.get("document"):
            doc = message["document"]
            file_id = str(doc.get("file_id") or "")
            original_name = str(doc.get("file_name") or "document")
            meta["message_type"] = "document"
        elif message.get("voice"):
            voice = message["voice"]
            file_id = str(voice.get("file_id") or "")
            original_name = f"telegram-voice-{message.get('message_id') or 'voice'}.ogg"
            meta["message_type"] = "voice"
        elif message.get("audio"):
            audio = message["audio"]
            file_id = str(audio.get("file_id") or "")
            original_name = str(audio.get("file_name") or f"telegram-audio-{message.get('message_id') or 'audio'}.mp3")
            meta["message_type"] = "audio"
        elif message.get("video"):
            video = message["video"]
            file_id = str(video.get("file_id") or "")
            original_name = str(video.get("file_name") or f"telegram-video-{message.get('message_id') or 'video'}.mp4")
            meta["message_type"] = "video"

        if file_id:
            await self._send_text(chat_id, "Received. Downloading and processing it...")
            file_path = await self._download_file(file_id, original_name, chat_id)
            if file_path is not None:
                meta["file_path"] = str(file_path)
                if self.on_file:
                    result = self.on_file(meta)
                    if asyncio.iscoroutine(result):
                        await result
        elif text and self.on_text:
            result = self.on_text(meta, context_files)
            if asyncio.iscoroutine(result):
                await result

        self._processed.add(update_id)
        self._last_update = max(self._last_update, update_id)
        state = _read_state()
        state["last_update"] = self._last_update
        state["file_context"] = self._files
        _write_state(state)

    async def _run(self) -> None:
        backoff = 1.0
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(35.0)) as client:
                self._client = client
                authenticated = False
                while not self._stop_requested:
                    try:
                        if not self.configured():
                            self._set_error("Telegram is disabled or the bot token is missing.")
                            await asyncio.sleep(5)
                            continue
                        if not authenticated:
                            me = await self._api("getMe")
                            username = str((me or {}).get("username") or "")
                            authenticated = True
                            self._clear_error()
                            self.log(f"SYS: Telegram connected as @{username}." if username
                                     else "SYS: Telegram bot authenticated.")
                        params = {
                            "offset": self._last_update + 1,
                            "timeout": 25,
                            "allowed_updates": ["message", "edited_message"],
                        }
                        token = self._token()
                        response = await client.post(
                            f"https://api.telegram.org/bot{token}/getUpdates",
                            json=params,
                        )
                        response.raise_for_status()
                        data = response.json()
                        if not data.get("ok"):
                            raise RuntimeError(str(data.get("description") or "getUpdates failed"))
                        updates = data.get("result") or []
                        backoff = 1.0
                        self._clear_error()
                        for update in updates:
                            await self._handle_update(update)
                    except asyncio.CancelledError:
                        raise
                    except httpx.HTTPStatusError as e:
                        code = e.response.status_code
                        if code == 409:
                            self._set_error(
                                "HTTP 409 conflict: another process is polling this bot. "
                                "Close other MARK LVII instances or stop the other bot poller."
                            )
                            await asyncio.sleep(30)
                        elif code == 401:
                            self._set_error(
                                "HTTP 401: Telegram rejected the bot token. Copy the current token from @BotFather."
                            )
                            await asyncio.sleep(30)
                        else:
                            self._set_error(f"Telegram returned HTTP {code}.")
                            await asyncio.sleep(backoff)
                            backoff = min(backoff * 2, 30)
                    except Exception as e:
                        self._set_error(f"{type(e).__name__}: {e}")
                        await asyncio.sleep(backoff)
                        backoff = min(backoff * 2, 30)
        except asyncio.CancelledError:
            pass
        finally:
            self._client = None
            self._running = False


_manager: Optional[TelegramRemote] = None


def attach(manager: TelegramRemote) -> TelegramRemote:
    global _manager
    _manager = manager
    return manager


def manager() -> Optional[TelegramRemote]:
    return _manager

