"""Which app is the user typing into? Used to pick a formatting profile."""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

_EMAIL_PROC = {"outlook.exe", "olk.exe", "thunderbird.exe", "hxoutlook.exe"}
_CHAT_PROC = {"slack.exe", "ms-teams.exe", "teams.exe", "discord.exe", "whatsapp.exe",
              "telegram.exe", "signal.exe", "messenger.exe"}
_CODE_PROC = {"code.exe", "code - insiders.exe", "cursor.exe", "windsurf.exe", "idea64.exe",
              "pycharm64.exe", "webstorm64.exe", "devenv.exe", "sublime_text.exe",
              "notepad++.exe", "zed.exe", "rider64.exe", "clion64.exe", "goland64.exe"}
_TERM_PROC = {"windowsterminal.exe", "wt.exe", "cmd.exe", "powershell.exe", "pwsh.exe",
              "mintty.exe", "alacritty.exe", "wezterm-gui.exe", "conhost.exe"}
_DOC_PROC = {"winword.exe", "notion.exe", "obsidian.exe", "onenote.exe", "onenoteim.exe", "typora.exe"}
_BROWSER_PROC = {"chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe", "arc.exe", "vivaldi.exe"}

_EMAIL_TITLES = ("gmail", "outlook", "mail -", "- mail", "proton mail", "yahoo mail")
_CHAT_TITLES = ("slack", "discord", "whatsapp", "telegram", "messenger", "teams", "chat")
_DOC_TITLES = ("google docs", "- word", "notion", "confluence", "- docs")
_CODE_TITLES = ("github", "gitlab", "stackblitz", "codesandbox", "jupyter", "colab")


def _window_title(hwnd: int, timeout_ms: int = 80) -> str:
    """GetWindowText sends WM_GETTEXT synchronously to the owning process and blocks for
    as long as that app is busy; use SendMessageTimeout so a hung/busy app costs <= 80 ms."""
    import ctypes
    from ctypes import wintypes

    WM_GETTEXT, WM_GETTEXTLENGTH = 0x000D, 0x000E
    SMTO_ABORTIFHUNG = 0x0002
    user32 = ctypes.windll.user32
    result = wintypes.DWORD()
    if not user32.SendMessageTimeoutW(wintypes.HWND(hwnd), WM_GETTEXTLENGTH, 0, 0,
                                      SMTO_ABORTIFHUNG, timeout_ms, ctypes.byref(result)):
        return ""
    n = int(result.value)
    if n <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(n + 1)
    if not user32.SendMessageTimeoutW(wintypes.HWND(hwnd), WM_GETTEXT, n + 1, buf,
                                      SMTO_ABORTIFHUNG, timeout_ms, ctypes.byref(result)):
        return ""
    return buf.value


def foreground() -> tuple[int, str, str]:
    """Return (hwnd, process_name_lower, window_title)."""
    try:
        import psutil
        import win32gui
        import win32process

        hwnd = win32gui.GetForegroundWindow()
        title = _window_title(hwnd) if hwnd else ""
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        try:
            name = psutil.Process(pid).name().lower()
        except Exception:  # noqa: BLE001
            name = ""
        return hwnd, name, title
    except Exception as e:  # noqa: BLE001
        log.debug("foreground() failed: %s", e)
        return 0, "", ""


def profile_for(proc: str, title: str) -> str:
    t = title.lower()
    if proc in _EMAIL_PROC:
        return "email"
    if proc in _CHAT_PROC:
        return "chat"
    if proc in _CODE_PROC:
        return "code"
    if proc in _TERM_PROC:
        return "terminal"
    if proc in _DOC_PROC:
        return "doc"
    if proc in _BROWSER_PROC:
        if any(k in t for k in _EMAIL_TITLES):
            return "email"
        if any(k in t for k in _CHAT_TITLES):
            return "chat"
        if any(k in t for k in _DOC_TITLES):
            return "doc"
        if any(k in t for k in _CODE_TITLES):
            return "code"
    return "general"
