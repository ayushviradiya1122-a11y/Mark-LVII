"""Resolve user folders using the operating system's configured locations."""
from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path


def desktop_dir() -> Path:
    """Return the user's configured Desktop path, including redirected folders."""
    home = Path.home()
    system = platform.system()

    if system == "Windows":
        desktop = _windows_known_desktop()
        if desktop is not None:
            return desktop
        desktop = _windows_registry_desktop()
        if desktop is not None:
            return desktop
        raise OSError("Could not resolve the configured Windows Desktop folder")

    if system == "Linux":
        try:
            result = subprocess.run(
                ["xdg-user-dir", "DESKTOP"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
            )
            value = result.stdout.strip()
            if result.returncode == 0 and value:
                desktop = Path(value).expanduser()
                if desktop != home:
                    return desktop
        except (OSError, subprocess.SubprocessError):
            pass

        config = home / ".config" / "user-dirs.dirs"
        try:
            for line in config.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("XDG_DESKTOP_DIR="):
                    value = line.split("=", 1)[1].strip().strip('"')
                    desktop = Path(value.replace("$HOME", str(home))).expanduser()
                    if desktop != home:
                        return desktop
        except OSError:
            pass

    return home / "Desktop"


def _windows_known_desktop() -> Path | None:
    import ctypes
    from ctypes import wintypes

    class _GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wintypes.DWORD),
            ("Data2", wintypes.WORD),
            ("Data3", wintypes.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    folder_id = _GUID(
        0xB4BFCC3A,
        0xDB2C,
        0x424C,
        (ctypes.c_ubyte * 8)(0xB0, 0x29, 0x7F, 0xE9, 0x9A, 0x87, 0xC6, 0x41),
    )
    buffer = ctypes.c_wchar_p()
    try:
        result = ctypes.windll.shell32.SHGetKnownFolderPath(
            ctypes.byref(folder_id), 0, None, ctypes.byref(buffer)
        )
        return Path(buffer.value) if result == 0 and buffer.value else None
    except (AttributeError, OSError, TypeError, ctypes.ArgumentError):
        return None
    finally:
        if buffer:
            ctypes.windll.ole32.CoTaskMemFree(buffer)


def _windows_registry_desktop() -> Path | None:
    import winreg

    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders",
        ) as key:
            value, _ = winreg.QueryValueEx(key, "Desktop")
    except OSError:
        return None

    value = os.path.expandvars(str(value)).strip()
    return Path(value).expanduser() if value else None
