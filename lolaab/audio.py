"""Always-open microphone stream with a small pre-roll ring buffer.

Keeping the stream open means key-down -> listening costs nothing, and the
pre-roll means the first syllable is captured even if the hotkey event
arrives a few tens of milliseconds late.
"""
from __future__ import annotations

import collections
import math
import threading

import numpy as np
import sounddevice as sd

BLOCK = 1024  # samples per callback (64 ms @ 16 kHz)


class Recorder:
    def __init__(self, sample_rate: int = 16000, device: str = "", preroll_ms: int = 250):
        self.sr = sample_rate
        self.level = 0.0  # RMS of the latest block, for the UI meter
        self._lock = threading.Lock()
        self._recording = False
        self._chunks: list[np.ndarray] = []
        self._preroll: collections.deque = collections.deque(
            maxlen=max(1, math.ceil(preroll_ms / 1000 * sample_rate / BLOCK))
        )
        self._device = self._resolve_device(device)
        self._stream = sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=BLOCK,
            device=self._device,
            callback=self._callback,
        )

    @staticmethod
    def _resolve_device(name: str):
        if not name:
            return None
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0 and name.lower() in d["name"].lower():
                return i
        return None

    def device_name(self) -> str:
        idx = self._device if self._device is not None else sd.default.device[0]
        try:
            return sd.query_devices(idx)["name"]
        except Exception:
            return "default"

    def _callback(self, indata, frames, time_info, status):
        mono = indata[:, 0].copy()
        self.level = float(np.sqrt(np.mean(mono * mono)))
        with self._lock:
            if self._recording:
                self._chunks.append(mono)
            else:
                self._preroll.append(mono)

    def open(self) -> None:
        self._stream.start()

    def close(self) -> None:
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass

    def start(self) -> None:
        with self._lock:
            self._chunks = list(self._preroll)
            self._preroll.clear()
            self._recording = True

    def snapshot(self) -> np.ndarray:
        with self._lock:
            if not self._chunks:
                return np.zeros(0, dtype=np.float32)
            return np.concatenate(self._chunks)

    def stop(self) -> np.ndarray:
        with self._lock:
            self._recording = False
            audio = np.concatenate(self._chunks) if self._chunks else np.zeros(0, dtype=np.float32)
            self._chunks = []
        return audio

    @property
    def recording(self) -> bool:
        return self._recording


WIN_S = 0.02  # analysis window (20 ms)


def _rms_windows(audio: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    win = max(1, int(sr * WIN_S))
    n = audio.size // win
    if n == 0:
        return np.zeros(0, dtype=np.float32), win
    return np.sqrt(np.mean(audio[: n * win].reshape(n, win) ** 2, axis=1)), win


def _threshold(rms: np.ndarray) -> float:
    """Adaptive: a bit above the noise floor (10th percentile), never below a fixed minimum."""
    if rms.size == 0:
        return 0.004
    return max(0.003, float(np.percentile(rms, 10)) * 2.0)


def trim_silence(audio: np.ndarray, sr: int, pad_ms: int = 120) -> np.ndarray:
    """Cheap RMS-based trim of leading/trailing silence."""
    if audio.size == 0:
        return audio
    rms, win = _rms_windows(audio, sr)
    if rms.size == 0:
        return audio
    voiced = np.where(rms > _threshold(rms))[0]
    if voiced.size == 0:
        return np.zeros(0, dtype=np.float32)
    pad = int(sr * pad_ms / 1000)
    start = max(0, voiced[0] * win - pad)
    end = min(audio.size, (voiced[-1] + 1) * win + pad)
    return audio[start:end]


def find_silence_cut(audio: np.ndarray, sr: int, start: int = 0, min_gap_s: float = 0.8,
                     min_seg_s: float = 2.5, force_after_s: float = 20.0) -> int | None:
    """Where to close the current segment: a point inside the LAST pause of at least
    `min_gap_s` after `start` (the pause may still be ongoing), provided the segment
    before it is at least `min_seg_s` long. If the speaker hasn't paused for
    `force_after_s`, cut at the quietest point of the last 6 s instead."""
    seg = audio[start:]
    if seg.size < sr * (min_seg_s + min_gap_s):
        return None
    rms, win = _rms_windows(seg, sr)
    n = rms.size
    if n == 0:
        return None
    quiet = rms < _threshold(rms)
    need = max(1, int(round(min_gap_s / WIN_S)))
    min_seg_w = int(min_seg_s / WIN_S)
    run_end: int | None = None
    for k in range(n - 1, -1, -1):
        if quiet[k]:
            if run_end is None:
                run_end = k + 1
            continue
        if run_end is not None:
            run_start = k + 1
            if run_end - run_start >= need and run_start >= min_seg_w:
                return start + run_start * win + int(min_gap_s * sr / 2)
            run_end = None
    if seg.size >= sr * force_after_s:
        tail_w = min(n, int(6 / WIN_S))
        k = n - tail_w + int(np.argmin(rms[n - tail_w:]))
        return start + k * win + win // 2
    return None


def last_voiced_offset(audio: np.ndarray, sr: int) -> float:
    """Seconds from the buffer end back to the last voiced window (0 = speaking now)."""
    rms, win = _rms_windows(audio, sr)
    if rms.size == 0:
        return 0.0
    voiced = np.where(rms > _threshold(rms))[0]
    if voiced.size == 0:
        return audio.size / sr
    return (rms.size - 1 - voiced[-1]) * WIN_S
