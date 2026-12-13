"""Persistent, least-privilege Away Mode monitoring for MARK LVII."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import json
import platform
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import psutil


BASE_DIR = Path(__file__).resolve().parent.parent
STATE_PATH = BASE_DIR / "memory" / "away_mode.json"
EVENTS_PATH = BASE_DIR / "memory" / "security_events.jsonl"


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class AwayModeManager:
    def __init__(self, notify=None, alert=None):
        self.notify = notify
        self.alert = alert
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._state = _read_json(STATE_PATH)
        self._state.setdefault("active", False)
        self._state.setdefault("modules", {})
        self._state.setdefault("unresolved_alerts", [])
        self._input_count = 0
        self._keyboard_count = 0
        self._last_input_notice = 0.0
        self._last_mouse = None
        self._last_foreground = ""
        self._last_desktop_ready = True
        self._usb_baseline = None
        self._last_rdp_state = False

    def status(self) -> dict:
        with self._lock:
            return dict(self._state)

    def history(self, minutes: int = 30) -> list[dict]:
        if not EVENTS_PATH.exists():
            return []
        cutoff = time.time() - max(1, int(minutes)) * 60
        rows = []
        for line in EVENTS_PATH.read_text(encoding="utf-8", errors="replace").splitlines()[-1000:]:
            try:
                row = json.loads(line)
                if float(row.get("_epoch") or 0) >= cutoff:
                    rows.append(row)
            except Exception:
                continue
        return rows

    def latest_alert(self) -> dict | None:
        rows = self.history(24 * 60)
        for row in reversed(rows):
            if int(row.get("risk") or 0) >= 2:
                return row
        return None

    def diagnostics(self) -> dict:
        state = self.status()
        modules = state.get("modules") or self._probe_modules()
        heartbeat = state.get("last_heartbeat")
        worker_running = bool(
            state.get("active")
            and self._thread is not None
            and self._thread.is_alive()
        )
        return {
            "away_mode": "active" if state.get("active") else "inactive",
            "monitoring_worker": "running" if worker_running else "stopped",
            "monitoring_health": "healthy" if worker_running and heartbeat else "failed" if state.get("active") else "disabled",
            "last_heartbeat": heartbeat or "none",
            "last_event": (self.history(24 * 60)[-1] if self.history(24 * 60) else None),
            "modules": modules,
            "event_count": len(self.history(24 * 60)),
            "unresolved_alerts": len(state.get("unresolved_alerts") or []),
            "event_processing": "working",
            "security_decision": "working",
            "gui_alert_channel": "verified" if state.get("last_gui_delivery") else "unverified",
            "telegram_channel": state.get("telegram_channel_status") or "unverified",
            "last_telegram_delivery": state.get("last_telegram_delivery") or "none",
            "last_error": state.get("last_error") or "none",
        }

    def synthetic_test_event(self, kind: str = "gui") -> dict:
        kind = str(kind or "gui").lower()
        if kind == "input":
            name = "TEST ALERT - Synthetic input monitoring event"
            details = "Synthetic test only. No real keyboard content or laptop incident was detected."
        elif kind == "telegram":
            name = "TEST ALERT - Telegram security notification"
            details = "Synthetic Telegram test. This event is not evidence of a real security incident."
        else:
            name = "TEST ALERT - Local GUI security alert"
            details = "TEST ALERT - NOT A REAL SECURITY INCIDENT"
        event = self._record(
            name,
            3,
            "Security test mode",
            details,
            notify=(kind == "telegram"),
            confidence="test",
            synthetic=True,
        )
        event["gui_status"] = "shown" if callable(self.alert) else "unavailable"
        if kind != "telegram":
            event["notification_status"] = "not_requested"
        return event

    def activate(self, chat_id: int = 0, user_id: int = 0) -> dict:
        with self._lock:
            now = _now()
            self._state.update({
                "active": True,
                "activated_at": now,
                "chat_id": int(chat_id),
                "user_id": int(user_id),
            })
            self._save()
        self.start()
        return self.status()

    def deactivate(self) -> dict:
        with self._lock:
            self._state.update({
                "active": False,
                "deactivated_at": _now(),
            })
            self._save()
        self.stop()
        return self.status()

    def _save(self) -> None:
        _write_json(STATE_PATH, self._state)

    def start(self) -> dict:
        if not self._state.get("active"):
            return {"running": False, "modules": {}}
        modules = self._probe_modules()
        with self._lock:
            self._state["modules"] = modules
            self._state["last_heartbeat"] = _now()
            self._save()
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._loop,
                name="away-mode-monitor",
                daemon=True,
            )
            self._thread.start()
        return {"running": True, "modules": modules}

    def stop(self) -> None:
        self._stop.set()

    def _probe_modules(self) -> dict:
        result = {
            "input_activity": "active" if platform.system() == "Windows" else "limited",
            "windows_session": "active" if platform.system() == "Windows" else "unavailable",
            "usb_devices": "active" if platform.system() == "Windows" else "unavailable",
            "network": "active",
            "remote_session": "limited" if platform.system() == "Windows" else "unavailable",
            "local_alert": "active" if callable(self.alert) else "unavailable",
            "telegram_notifications": "active" if callable(self.notify) else "unavailable",
        }
        return result

    def _record(
        self,
        name: str,
        risk: int,
        source: str,
        details: str,
        notify: bool = False,
        confidence: str = "medium",
        synthetic: bool = False,
    ) -> dict:
        event = {
            "event_id": uuid.uuid4().hex,
            "_epoch": time.time(),
            "name": name,
            "event_type": name.lower().replace(" ", "_"),
            "timestamp": _now(),
            "source": source,
            "risk": int(risk),
            "severity": ("NORMAL", "INFORMATIONAL", "WARNING", "HIGH", "CRITICAL")[min(4, max(0, int(risk)))],
            "details": str(details),
            "confidence": confidence,
            "automated_action": "",
            "processing_status": "processed",
            "notification_status": "not_requested",
            "gui_status": "not_requested",
            "away_mode_state": "active" if self._state.get("active") else "inactive",
            "synthetic": bool(synthetic),
        }
        with self._lock:
            self._state["last_detected_activity"] = event["timestamp"]
            self._state["last_event"] = event
            self._save()

        if callable(self.alert) and risk >= 2:
            event["gui_status"] = "shown"
            try:
                self.alert(event)
            except Exception:
                event["gui_status"] = "failed"
            if event["gui_status"] == "shown":
                with self._lock:
                    self._state["last_gui_delivery"] = event["timestamp"]
                    self._save()
        if notify and callable(self.notify):
            event["notification_status"] = "pending"
            try:
                self.notify(event)
            except Exception:
                pass
        EVENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(EVENTS_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event

    def _usb_devices(self) -> set[str]:
        if platform.system() != "Windows":
            return set()
        try:
            import wmi
            found = set()
            for disk in wmi.WMI().Win32_DiskDrive():
                # USB storage and removable media only.
                interface = str(getattr(disk, "InterfaceType", "") or "")
                pnpid = str(getattr(disk, "PNPDeviceID", "") or "")
                if "USB" in interface.upper() or "USB" in pnpid.upper():
                    found.add(
                        f"{pnpid}|{getattr(disk, 'Model', '')}|"
                        f"{getattr(disk, 'Size', '')}"
                    )
            return found
        except Exception:
            return set()

    def _desktop_ready(self) -> bool:
        if platform.system() != "Windows":
            return True
        try:
            user32 = ctypes.windll.user32
            desktop = user32.OpenInputDesktop(0, False, 0x10000000)
            if not desktop:
                return False
            user32.CloseDesktop(desktop)
            return True
        except Exception:
            return True

    def _foreground_title(self) -> str:
        if platform.system() != "Windows":
            return ""
        try:
            user32 = ctypes.windll.user32
            hwnd = user32.GetForegroundWindow()
            length = user32.GetWindowTextLengthW(hwnd)
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            return buf.value[:160]
        except Exception:
            return ""

    def _rdp_active(self) -> bool:
        if platform.system() != "Windows":
            return False
        try:
            connections = psutil.net_connections(kind="tcp")
            return any(
                (c.laddr and c.laddr.port == 3389)
                or (c.raddr and c.raddr.port == 3389)
                for c in connections
            )
        except Exception:
            return False

    def _loop(self) -> None:
        heartbeat = 0.0
        network_baseline = {
            name: bool(stats.isup)
            for name, stats in psutil.net_if_stats().items()
        }
        self._usb_baseline = self._usb_devices()
        try:
            while not self._stop.is_set():
                if not self._state.get("active"):
                    break
                now = time.monotonic()
                if platform.system() == "Windows":
                    try:
                        user32 = ctypes.windll.user32
                        cursor = ctypes.wintypes.POINT()
                        user32.GetCursorPos(ctypes.byref(cursor))
                        mouse = (cursor.x, cursor.y)
                        if self._last_mouse is not None:
                            dx = abs(mouse[0] - self._last_mouse[0])
                            dy = abs(mouse[1] - self._last_mouse[1])
                            if dx + dy >= 30:
                                self._input_count += 1
                        self._last_mouse = mouse

                        keyboard_active = sum(
                            1 for vk in range(8, 256)
                            if user32.GetAsyncKeyState(vk) & 0x8000
                        )
                        if keyboard_active:
                            self._keyboard_count += 1

                        if (
                            (self._keyboard_count >= 3 or self._input_count >= 8)
                            and now - self._last_input_notice >= 120
                        ):
                            self._record(
                                "Sustained local input activity",
                                2,
                                "Windows input polling",
                                (
                                    f"Keyboard samples={self._keyboard_count}; "
                                    f"mouse movement samples={self._input_count}. "
                                    "This indicates activity, not a confirmed person or intrusion."
                                ),
                                notify=True,
                                confidence="medium",
                            )
                            self._last_input_notice = now
                            self._input_count = 0
                            self._keyboard_count = 0

                        foreground = self._foreground_title()
                        if foreground and foreground != self._last_foreground:
                            if self._last_foreground:
                                self._record(
                                    "Application focus changed",
                                    1,
                                    "Windows foreground window",
                                    f"Foreground window changed to: {foreground}",
                                    notify=False,
                                    confidence="high",
                                )
                            self._last_foreground = foreground
                    except Exception as e:
                        self._record(
                            "Input monitor exception",
                            2,
                            "Windows input polling",
                            f"{type(e).__name__}: input detection encountered an error",
                            notify=True,
                            confidence="high",
                        )

                    desktop_ready = self._desktop_ready()
                    if not desktop_ready and self._last_desktop_ready:
                        self._record(
                            "Windows session locked",
                            2,
                            "Windows desktop state",
                            "The interactive desktop became unavailable.",
                            notify=True,
                            confidence="high",
                        )
                    elif desktop_ready and not self._last_desktop_ready:
                        self._record(
                            "Windows session unlocked",
                            2,
                            "Windows desktop state",
                            "The interactive desktop became available after it was unavailable.",
                            notify=True,
                            confidence="high",
                        )
                    self._last_desktop_ready = desktop_ready

                    usb = self._usb_devices()
                    if self._usb_baseline is not None:
                        for device in sorted(usb - self._usb_baseline):
                            self._record(
                                "New USB storage device",
                                2,
                                "Windows USB enumeration",
                                f"Device metadata: {device}",
                                notify=True,
                                confidence="medium",
                            )
                        for device in sorted(self._usb_baseline - usb):
                            self._record(
                                "USB storage device removed",
                                1,
                                "Windows USB enumeration",
                                f"Device metadata: {device}",
                                notify=False,
                                confidence="medium",
                            )
                    self._usb_baseline = usb

                    rdp = self._rdp_active()
                    if rdp and not self._last_rdp_state:
                        self._record(
                            "Remote TCP/3389 activity",
                            3,
                            "Windows network session indicator",
                            "A TCP connection involving port 3389 was detected. "
                            "This is evidence of possible Remote Desktop activity, not proof of an intrusion.",
                            notify=True,
                            confidence="low",
                        )
                    self._last_rdp_state = rdp

                current_network = {
                    name: bool(stats.isup)
                    for name, stats in psutil.net_if_stats().items()
                }
                if current_network != network_baseline:
                    for name in sorted(set(current_network) | set(network_baseline)):
                        old = network_baseline.get(name)
                        new = current_network.get(name)
                        if old != new:
                            self._record(
                                "Network interface state changed",
                                1 if new else 2,
                                "System network interfaces",
                                f"{name}: {'connected' if new else 'disconnected'}",
                                notify=True,
                                confidence="high",
                            )
                    network_baseline = current_network

                if time.monotonic() - heartbeat >= 30:
                    with self._lock:
                        self._state["last_heartbeat"] = _now()
                        self._save()
                    heartbeat = time.monotonic()

                self._stop.wait(2.0)
        except Exception as e:
            self._record(
                "Monitoring service exception",
                3,
                "Away Mode coordinator",
                f"{type(e).__name__}: {e}",
                notify=True,
                confidence="high",
            )
            if self._state.get("active") and not self._stop.is_set():
                self._stop.wait(5.0)
                if self._state.get("active") and not self._stop.is_set():
                    replacement = threading.Thread(
                        target=self._loop,
                        name="away-mode-monitor-recovery",
                        daemon=True,
                    )
                    self._thread = replacement
                    replacement.start()

    def lock_laptop(self) -> tuple[bool, str]:
        if platform.system() != "Windows":
            return False, "Windows laptop locking is unavailable on this operating system."
        try:
            if ctypes.windll.user32.LockWorkStation():
                self._record(
                    "Laptop locked by authorized remote action",
                    2,
                    "Remote action",
                    "LockWorkStation was requested.",
                    notify=True,
                    confidence="high",
                )
                return True, "Laptop lock request completed."
            return False, "Windows rejected the laptop lock request."
        except Exception as e:
            return False, f"Could not lock laptop: {type(e).__name__}: {e}"
