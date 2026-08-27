"""Global push-to-talk hotkey (hold = talk, release = insert)."""
from __future__ import annotations

import logging
import threading
from typing import Callable

from pynput import keyboard

log = logging.getLogger(__name__)

# raw pynput key name -> all names that should match it in config
_ALIASES: dict[str, set[str]] = {
    "ctrl_l": {"ctrl", "ctrl_l", "control"},
    "ctrl_r": {"ctrl", "ctrl_r", "control"},
    "ctrl": {"ctrl", "control"},
    "alt_l": {"alt", "alt_l"},
    "alt_r": {"alt", "alt_r", "alt_gr"},
    "alt_gr": {"alt", "alt_gr", "alt_r"},
    "alt": {"alt"},
    "shift": {"shift", "shift_l"},
    "shift_l": {"shift", "shift_l"},
    "shift_r": {"shift", "shift_r"},
    "cmd": {"win", "cmd", "cmd_l", "super"},
    "cmd_l": {"win", "cmd", "cmd_l", "super"},
    "cmd_r": {"win", "cmd", "cmd_r", "super"},
}


def _name(key) -> str | None:
    if isinstance(key, keyboard.Key):
        return key.name
    if isinstance(key, keyboard.KeyCode):
        if key.char and key.char.isprintable():
            return key.char.lower()
        if key.vk is not None:
            # Letters arrive as control chars when Ctrl is held; map back via vk.
            if 0x41 <= key.vk <= 0x5A:
                return chr(key.vk).lower()
            if 0x30 <= key.vk <= 0x39:
                return chr(key.vk)
            return f"vk{key.vk}"
    return None


class HotkeyManager:
    def __init__(self, combo: list[str], raw_modifier: str,
                 on_start: Callable[[bool], None], on_stop: Callable[[], None]):
        self.combo = [c.lower() for c in combo]
        self.raw_modifier = (raw_modifier or "").lower()
        self.on_start = on_start
        self.on_stop = on_stop
        self._held: set[str] = set()
        self._active = False
        self._lock = threading.Lock()
        self._listener: keyboard.Listener | None = None

    def _matches(self, want: str) -> bool:
        return any(want in _ALIASES.get(h, {h}) for h in self._held)

    def _combo_down(self) -> bool:
        return all(self._matches(c) for c in self.combo)

    def _on_press(self, key):
        n = _name(key)
        if n is None:
            return
        fire = None
        with self._lock:
            self._held.add(n)
            if not self._active and self._combo_down():
                self._active = True
                fire = bool(self.raw_modifier) and self._matches(self.raw_modifier)
        if fire is not None:
            try:
                self.on_start(fire)
            except Exception:  # noqa: BLE001
                log.exception("on_start failed")

    def _on_release(self, key):
        n = _name(key)
        if n is None:
            return
        fire = False
        with self._lock:
            self._held.discard(n)
            if self._active and not self._combo_down():
                self._active = False
                fire = True
        if fire:
            try:
                self.on_stop()
            except Exception:  # noqa: BLE001
                log.exception("on_stop failed")

    def hotkey_released(self) -> bool:
        """True once no key of the combo is physically held (safe to send Ctrl+V)."""
        with self._lock:
            return not any(self._matches(c) for c in self.combo)

    def reset(self) -> None:
        with self._lock:
            self._held.clear()
            self._active = False

    def start(self) -> None:
        self._listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self._listener.daemon = True
        self._listener.start()

    def stop(self) -> None:
        if self._listener:
            self._listener.stop()

    def describe(self) -> str:
        return " + ".join(k.replace("_", " ").title() for k in self.combo)
