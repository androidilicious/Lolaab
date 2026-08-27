"""Headless integration test of the real app: boots LolaabApp, waits until models are
warm, then feeds WAV audio through the live Pipeline exactly as a hotkey press/release
would - except paste() is captured instead of sent to the focused window.

usage: python scripts/smoke_app.py file.wav [file2.wav ...]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtCore import QTimer  # noqa: E402

from lolaab import inject  # noqa: E402
from lolaab.app import LolaabApp, main as _  # noqa: E402,F401
from scripts.test_pipeline import read_wav  # noqa: E402

import logging  # noqa: E402

logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
for noisy in ("httpx", "httpcore", "PySide6", "urllib3", "filelock", "huggingface_hub"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

captured: list[str] = []
inject.paste = lambda text, **_: captured.append(text)  # never touch the user's windows

# --- GUI-thread stall watchdog: prints the main thread's stack if the event loop
# --- stops ticking for > 300 ms (diagnoses anything blocking the UI).
import threading  # noqa: E402
import traceback  # noqa: E402

_tick = {"t": time.perf_counter()}
_main_id = threading.get_ident()


def _watchdog() -> None:
    reported_at = 0.0
    while True:
        time.sleep(0.05)
        late = time.perf_counter() - _tick["t"]
        if late > 0.3 and _tick["t"] != reported_at:
            reported_at = _tick["t"]
            frame = sys._current_frames().get(_main_id)
            stack = "".join(traceback.format_stack(frame)[-6:]) if frame else "?"
            print(f"\n!! GUI thread stalled {late * 1000:.0f} ms, main stack:\n{stack}")


threading.Thread(target=_watchdog, daemon=True).start()

wavs = sys.argv[1:]
app = LolaabApp()
real_stop = app.recorder.stop
t_start = time.perf_counter()
results: list[dict] = []
state = {"i": 0, "t0": 0.0}


def fail(msg: str) -> None:
    print("FAIL:", msg)
    app.quit()
    sys.exit(1)


def run_next() -> None:
    if state["i"] >= len(wavs):
        print(f"\nOK  {len(results)} dictations, boot {boot_s:.1f}s")
        for r in results:
            print(f"  {r['audio_s']}s audio -> {r['total_ms']} ms total "
                  f"(stt {r['stt_ms']} + polish {r['polish_ms']}, {r['mode']}, {r['profile']})")
        app.quit()
        return
    audio, sr = read_wav(wavs[state["i"]])
    # Simulate the mic: the live buffer "hears" the WAV, so the partial loop and
    # speculative polish see exactly what the final pass will see.
    app.recorder.snapshot = lambda _a=audio: _a
    app.pipeline.start(raw=False)              # what the hotkey press does

    def fake_stop(_orig=real_stop, _audio=audio):
        _orig()                                 # reset the live mic buffer properly
        return _audio                           # ...but hand the pipeline the WAV

    app.recorder.stop = fake_stop              # release will "have recorded" this WAV
    # Release after a realistic pause (long enough for one partial + speculation).
    QTimer.singleShot(2500, lambda: (state.__setitem__("t0", time.perf_counter()), app.pipeline.stop()))


def on_finished(text: str, timings: dict) -> None:
    wall = int((time.perf_counter() - state["t0"]) * 1000)
    print(f"[{Path(wavs[state['i']]).name}] release->paste {wall} ms | {timings}")
    print("   pasted:", repr(captured[-1] if captured else None))
    results.append(timings)
    state["i"] += 1
    QTimer.singleShot(300, run_next)


def poll_ready() -> None:
    global boot_s
    if app.pipeline is None:
        if time.perf_counter() - t_start > 120:
            fail("models did not load in 120s")
        QTimer.singleShot(250, poll_ready)
        return
    boot_s = time.perf_counter() - t_start
    print(f"ready in {boot_s:.1f}s | {app.act_status.text()} | {app.act_backend.text()}")
    app.pipeline.finished.connect(on_finished)
    app.pipeline.status.connect(lambda m: print("   status:", m))
    run_next()


boot_s = 0.0
_beat = QTimer()
_beat.timeout.connect(lambda: _tick.__setitem__("t", time.perf_counter()))
_beat.start(20)
QTimer.singleShot(100, poll_ready)
QTimer.singleShot(180_000, lambda: fail("timeout"))
sys.exit(app.run())
