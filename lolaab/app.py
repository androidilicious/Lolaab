"""Lolaab entry point: tray icon + floating pill + always-warm pipeline."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from . import config
from .audio import Recorder
from .history import History
from .hotkey import HotkeyManager
from .pipeline import Pipeline
from .polish import Polisher
from .stt import Transcriber
from .ui.pill import Pill

log = logging.getLogger("lolaab")


def _icon(color: str) -> QIcon:
    pm = QPixmap(64, 64)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(color))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(6, 6, 52, 52)
    p.setBrush(QColor("white"))
    p.drawRoundedRect(24, 14, 16, 26, 8, 8)
    p.drawRect(30, 42, 4, 8)
    p.end()
    return QIcon(pm)


class Loader(QObject):
    """Loads models on a background thread and reports back to the UI thread."""
    progress = Signal(str)
    ready = Signal(object, object)   # (Transcriber, Polisher)
    failed = Signal(str)

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg

    def run(self) -> None:
        threading.Thread(target=self._work, daemon=True).start()

    def _work(self) -> None:
        try:
            s = self.cfg["stt"]
            self.progress.emit(f"loading {s['model'].split('-', 1)[-1]}…")
            stt = Transcriber(s["model"], s.get("quantization", ""), s.get("providers"))
            self.progress.emit(f"STT on {stt.device} · warming up…")
            stt.warmup(self.cfg["audio"]["sample_rate"])
            polisher = Polisher(self.cfg["polish"])
            if polisher.ok:
                self.progress.emit(f"warming {polisher.status}…")
                polisher.warmup()
            self.ready.emit(stt, polisher)
        except Exception as e:  # noqa: BLE001
            log.exception("startup failed")
            self.failed.emit(str(e))


class LolaabApp(QObject):
    """Owns the UI. Being a QObject that lives in the main thread matters: signals from
    worker threads connected to bound methods here are queued onto the GUI thread.
    (Connecting lambdas would make Qt call them directly from the worker thread.)"""

    def __init__(self):
        self.cfg = config.load()
        self.app = QApplication.instance() or QApplication(sys.argv)
        super().__init__()
        self.app.setQuitOnLastWindowClosed(False)
        self.app.setApplicationName("Lolaab")

        self.pill = Pill()
        self.pill.place(self.cfg["ui"]["pill_x"], self.cfg["ui"]["pill_y"])
        self.pill.moved.connect(self._save_pos)
        self.pill.action.connect(self._on_action)
        self.pill.set_hint("Lolaab · loading…")
        self.pill.show()

        self.tray = QSystemTrayIcon(_icon("#6b7280"))
        self.tray.setToolTip("Lolaab · loading")
        self.menu = QMenu()
        self.act_status = QAction("Loading…")
        self.act_status.setEnabled(False)
        self.menu.addAction(self.act_status)
        self.act_backend = QAction("")
        self.act_backend.setEnabled(False)
        self.menu.addAction(self.act_backend)
        self.menu.addSeparator()
        self.act_toggle = QAction("Start dictation (click pill)")
        self.act_toggle.triggered.connect(self._toggle_dictation)
        self.menu.addAction(self.act_toggle)
        self.act_copy = QAction("Copy last dictation")
        self.act_copy.triggered.connect(self._copy_last)
        self.menu.addAction(self.act_copy)
        self.act_pill = QAction("Show / hide pill")
        self.act_pill.triggered.connect(lambda: self.pill.setVisible(not self.pill.isVisible()))
        self.menu.addAction(self.act_pill)
        self.act_cfg = QAction("Open config.toml")
        self.act_cfg.triggered.connect(lambda: os.startfile(str(config.CONFIG_PATH)))
        self.menu.addAction(self.act_cfg)
        self.act_hist = QAction("Open data folder (history)")
        self.act_hist.triggered.connect(lambda: os.startfile(str(config.DATA_DIR)))
        self.menu.addAction(self.act_hist)
        self.menu.addSeparator()
        self.act_quit = QAction("Quit Lolaab")
        self.act_quit.triggered.connect(self.quit)
        self.menu.addAction(self.act_quit)
        self.tray.setContextMenu(self.menu)
        self.tray.activated.connect(self._tray_activated)
        self.tray.show()

        a = self.cfg["audio"]
        self.recorder = Recorder(a["sample_rate"], a.get("device", ""), a.get("preroll_ms", 250))
        self.recorder.open()
        self.history = History()
        self.pipeline: Pipeline | None = None
        self.hotkey: HotkeyManager | None = None

        self.level_timer = QTimer()
        self.level_timer.timeout.connect(lambda: self.pill.set_level(self.recorder.level))
        self.level_timer.start(50)

        self.loader = Loader(self.cfg)
        self.loader.progress.connect(self._on_progress)
        self.loader.ready.connect(self._on_ready)
        self.loader.failed.connect(self._on_failed)
        self.loader.run()

    def _on_progress(self, msg: str) -> None:
        self.pill.set_state("loading", f"Lolaab · {msg}")

    # -- startup ----------------------------------------------------------
    def _on_ready(self, stt: Transcriber, polisher: Polisher) -> None:
        hk = self.cfg["hotkey"]
        self.hotkey = HotkeyManager(hk["keys"], hk.get("raw_modifier", ""),
                                    on_start=lambda raw: self.pipeline.start(raw),
                                    on_stop=lambda: self.pipeline.stop())
        self.pipeline = Pipeline(self.cfg, self.recorder, stt, polisher, self.history,
                                 self.hotkey.hotkey_released)
        self.pipeline.state_changed.connect(self._on_state)
        self.pipeline.partial.connect(self._on_partial)
        self.pipeline.finished.connect(self._on_finished)
        self.pipeline.status.connect(self._on_status)
        self.hotkey.start()

        self.pill.set_hint(f"Lolaab · hold {self.hotkey.describe()} to talk · click for options")
        # Exercise the text-pill path once now (font database, layered-window resize)
        # so the first real dictation doesn't pay Qt's first-use cost.
        self.pill.set_state("thinking", "warming up...")
        QTimer.singleShot(60, lambda: self.pill.flash_done(
            f"ready - hold {self.hotkey.describe()} to talk", 1600))
        self.tray.setIcon(_icon("#1f2937"))
        self.tray.setToolTip(f"Lolaab · hold {self.hotkey.describe()} to talk")
        self.act_status.setText(f"STT: {stt.model_name} on {stt.device} · mic: {self.recorder.device_name()}")
        self.act_backend.setText(f"Cleanup: {polisher.status}")
        log.info("ready. hotkey=%s stt=%s polish=%s", self.hotkey.describe(), stt.device, polisher.status)

    def _on_action(self, action: str) -> None:
        if action == "dictate":
            if self.pipeline:
                self.pipeline.toggle()
        elif action.startswith("mode:"):
            mode = action.split(":", 1)[1]
            if self.pipeline:
                self.pipeline.set_mode(mode)
            self.pill.set_mode(mode)
            self.pill.flash_done({"auto": "auto clean-up", "verbatim": "verbatim",
                                  "formal": "formal", "casual": "casual",
                                  "bullets": "bullet points"}.get(mode, mode), 900)
        elif action == "copy":
            self._copy_last()
            if self.pipeline and self.pipeline.last_text:
                self.pill.flash_done("copied", 900)
        elif action == "settings":
            os.startfile(str(config.CONFIG_PATH))

    def _on_failed(self, msg: str) -> None:
        self.pill.set_state("error", f"Lolaab · {msg[:80]}")
        self.tray.setIcon(_icon("#b45309"))
        self.act_status.setText(f"Startup failed: {msg[:120]}")

    # -- runtime ----------------------------------------------------------
    def _on_state(self, state: str) -> None:
        if state == "listening":
            self.pill.set_state("listening", "listening…")
            self.tray.setIcon(_icon("#dc2626"))
            self.act_toggle.setText("Stop & insert")
        elif state == "thinking":
            self.pill.set_state("thinking", self.pill.text or "thinking…")
            self.tray.setIcon(_icon("#2563eb"))
        elif state == "error":
            self.pill.set_state("error", "error · see log")
            self.tray.setIcon(_icon("#b45309"))
            self.act_toggle.setText("Start dictation (click pill)")
        else:
            if self.pill.state != "done":
                self.pill.set_state("idle")
            self.tray.setIcon(_icon("#1f2937"))
            self.act_toggle.setText("Start dictation (click pill)")

    def _on_partial(self, text: str) -> None:
        if self.pill.state in ("listening", "thinking"):
            self.pill.set_text(text)

    def _on_status(self, msg: str) -> None:
        self.pill.flash_done(msg, 1500)

    def _on_finished(self, text: str, t: dict) -> None:
        # Plain Segoe UI text only: glyphs outside the font trigger a slow fallback scan.
        state = "error" if t["mode"] == "fallback" else "done"
        preview = " ".join(text.split())
        self.pill.set_state(state, preview if len(preview) <= 60 else preview[:57] + "...")
        self.pill._done_timer.start(1400)
        self.tray.setToolTip(
            f"Lolaab · last: {t['total_ms']} ms (stt {t['stt_ms']} + polish {t['polish_ms']}) · {t['profile']}"
        )

    def _toggle_dictation(self) -> None:
        if self.pipeline:
            self.pipeline.toggle()

    def _copy_last(self) -> None:
        if self.pipeline and self.pipeline.last_text:
            self.app.clipboard().setText(self.pipeline.last_text)

    def _tray_activated(self, reason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.Trigger and self.pipeline:
            self.pipeline.toggle()

    def _save_pos(self, x: int, y: int) -> None:
        self.cfg["ui"]["pill_x"], self.cfg["ui"]["pill_y"] = x, y
        try:
            config.save_ui_position(x, y)
        except Exception:  # noqa: BLE001
            log.exception("could not save pill position")

    def quit(self) -> None:
        if self.hotkey:
            self.hotkey.stop()
        self.recorder.close()
        self.tray.hide()
        self.app.quit()

    def run(self) -> int:
        return self.app.exec()


def main() -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stderr),
            logging.FileHandler(config.DATA_DIR / "lolaab.log", encoding="utf-8"),
        ],
    )
    for noisy in ("httpx", "httpcore", "huggingface_hub", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    sys.exit(LolaabApp().run())


if __name__ == "__main__":
    main()
