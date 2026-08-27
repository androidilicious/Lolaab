"""Offline check of the STT -> polish pipeline on WAV files (no mic, no paste).

usage: python scripts/test_pipeline.py file1.wav [file2.wav ...]
"""
from __future__ import annotations

import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lolaab import config  # noqa: E402
from lolaab.audio import trim_silence  # noqa: E402
from lolaab.polish import Polisher  # noqa: E402
from lolaab.stt import Transcriber  # noqa: E402


def read_wav(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
        width = w.getsampwidth()
        ch = w.getnchannels()
    dtype = {1: np.int8, 2: np.int16, 4: np.int32}[width]
    audio = np.frombuffer(raw, dtype=dtype).astype(np.float32) / float(2 ** (8 * width - 1))
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    return audio, sr


def main() -> None:
    cfg = config.load()
    s = cfg["stt"]
    t0 = time.perf_counter()
    stt = Transcriber(s["model"], s.get("quantization", ""), s.get("providers"))
    print(f"STT loaded on {stt.device} in {time.perf_counter() - t0:.1f}s; warmup {stt.warmup():.2f}s")
    pol = Polisher(cfg["polish"])
    print(f"polish: ok={pol.ok} {pol.status}")
    if pol.ok:
        t0 = time.perf_counter()
        pol.warmup()
        print(f"polish warmup {time.perf_counter() - t0:.2f}s")

    for f in sys.argv[1:]:
        audio, sr = read_wav(f)
        audio = trim_silence(audio, sr)
        t0 = time.perf_counter()
        text = stt.transcribe(audio, sr)
        stt_ms = (time.perf_counter() - t0) * 1000
        for profile in ("general", "chat"):
            final, pms, mode = pol.clean(text, profile=profile, dictionary=cfg["dictionary"]["words"])
            print(f"\n[{Path(f).name}] {audio.size / sr:.1f}s audio, stt {stt_ms:.0f} ms, polish {pms} ms ({mode}, {profile})")
            print("  raw  :", text)
            print("  final:", final.replace("\n", "\\n"))
            if not pol.ok:
                break


if __name__ == "__main__":
    main()
