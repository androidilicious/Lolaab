"""Real-time streaming test: boots the app, then "speaks" a WAV into the pipeline at
real speed (the mic buffer grows as time passes), releases at the end and reports
how long the final result took. paste() is captured, never sent to a window.

usage: python scripts/smoke_stream.py file.wav [--speed 1.0]
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtCore import QTimer  # noqa: E402

from lolaab import inject  # noqa: E402
from lolaab.app import LolaabApp  # noqa: E402
from scripts.test_pipeline import read_wav  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
for noisy in ("httpx", "httpcore", "PySide6", "urllib3", "filelock", "huggingface_hub"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

captured: list[str] = []
inject.paste = lambda text, **_: captured.append(text)

wav = sys.argv[1]
speed = float(sys.argv[sys.argv.index("--speed") + 1]) if "--speed" in sys.argv else 1.0
audio, sr = read_wav(wav)
app = LolaabApp()
real_stop = app.recorder.stop
clock = {"t0": 0.0, "release": 0.0}
partials: list[tuple[float, str]] = []


def fail(msg: str) -> None:
    print("FAIL:", msg)
    app.quit()
    sys.exit(1)


def speak() -> None:
    clock["t0"] = time.perf_counter()
    app.recorder.snapshot = lambda: audio[: int((time.perf_counter() - clock["t0"]) * speed * sr)]

    def fake_stop():
        real_stop()
        return audio

    app.recorder.stop = fake_stop
    app.pipeline.partial.connect(lambda t: partials.append((time.perf_counter() - clock["t0"], t)))
    app.pipeline.finished.connect(on_finished)
    app.pipeline.start(raw=False)
    dur_ms = int(audio.size / sr / speed * 1000) + 300
    print(f"speaking {audio.size / sr:.1f}s of audio at {speed}x ...")

    def release():
        clock["release"] = time.perf_counter()
        app.pipeline.stop()

    QTimer.singleShot(dur_ms, release)


def on_finished(text: str, t: dict) -> None:
    wall = int((time.perf_counter() - clock["release"]) * 1000)
    print(f"\nrelease -> pasted: {wall} ms   {t}")
    print("live transcript updates:", len(partials),
          "| first at %.1fs" % partials[0][0] if partials else "")
    print("final:", repr(captured[-1] if captured else None))
    QTimer.singleShot(200, app.quit)


def poll_ready() -> None:
    if app.pipeline is None:
        QTimer.singleShot(250, poll_ready)
        return
    print("ready |", app.act_status.text(), "|", app.act_backend.text())
    speak()


QTimer.singleShot(100, poll_ready)
QTimer.singleShot(240_000, lambda: fail("timeout"))
sys.exit(app.run())
