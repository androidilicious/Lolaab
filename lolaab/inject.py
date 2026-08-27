"""Put text into the focused application."""
from __future__ import annotations

import logging
import threading
import time

import pyperclip
from pynput.keyboard import Controller, Key

log = logging.getLogger(__name__)
_kb = Controller()


def paste(text: str, restore_after_s: float = 0.5) -> None:
    """Clipboard + Ctrl+V, then restore the previous clipboard contents."""
    if not text:
        return
    try:
        old = pyperclip.paste()
    except Exception:  # noqa: BLE001
        old = None
    pyperclip.copy(text)
    time.sleep(0.03)
    with _kb.pressed(Key.ctrl):
        _kb.press("v")
        _kb.release("v")
    if old is not None:
        def _restore():
            time.sleep(restore_after_s)
            try:
                pyperclip.copy(old)
            except Exception:  # noqa: BLE001
                pass
        threading.Thread(target=_restore, daemon=True).start()


def type_text(text: str) -> None:
    """Fallback: synthesise keystrokes (slower, works where paste is blocked)."""
    _kb.type(text)
