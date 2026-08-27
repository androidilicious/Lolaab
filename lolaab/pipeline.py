"""Orchestrates: hotkey -> record -> streaming segments -> final tail -> polish -> paste.

Streaming design (cost at release does NOT grow with dictation length):
* While you talk, every pause >= 0.8 s closes a *segment*. Each closed segment is
  transcribed once and its clean-up is started in the background immediately.
* The live transcript = committed segments + the current (short) tail.
* On release only the tail is transcribed and polished; committed segments are
  reused from the cache. A 2-minute dictation costs about the same as a 5-second one.
"""
from __future__ import annotations

import logging
import re
import threading
import time

import numpy as np
from PySide6.QtCore import QObject, Signal

from . import context, inject
from .audio import Recorder, find_silence_cut, last_voiced_offset, trim_silence
from .history import History
from .polish import MODE_INSTRUCTIONS, Polisher
from .stt import Transcriber

log = logging.getLogger(__name__)

TAIL_WINDOW_S = 15        # live transcript re-decodes at most this much tail audio
HANDS_FREE_SILENCE_S = 20  # hands-free (click-started) dictation stops after this much silence

_BREAK_END = re.compile(r"\bnew (paragraph|line)\b[.,!]?\s*$", re.I)
_BREAK_START = re.compile(r"^[\s,.]*\bnew (paragraph|line)\b", re.I)


def _boundary_break(prev_raw: str, next_raw: str) -> str:
    """'\\n\\n' / '\\n' / ' ' depending on spoken break markers at a chunk boundary."""
    m = _BREAK_END.search(prev_raw) or _BREAK_START.search(next_raw)
    if not m:
        return " "
    return "\n\n" if m.group(1).lower() == "paragraph" else "\n"


class Pipeline(QObject):
    state_changed = Signal(str)        # idle | listening | thinking | error
    partial = Signal(str)              # live transcript while talking
    finished = Signal(str, dict)       # final text + timings
    status = Signal(str)               # human-readable status line

    def __init__(self, cfg: dict, recorder: Recorder, stt: Transcriber, polisher: Polisher,
                 history: History, hotkey_released):
        super().__init__()
        self.cfg = cfg
        self.recorder = recorder
        self.stt = stt
        self.polisher = polisher
        self.history = history
        self.hotkey_released = hotkey_released
        self._lock = threading.Lock()
        self._recording = False
        self._raw = False
        self._hands_free = False
        self._target = (0, "", "")
        self._profile = "general"
        self._partial_thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self.last_text = ""
        self.mode = "auto"   # auto | verbatim | formal | casual | bullets (sticky, from the orb menu)
        self._polish_checked = 0.0
        # per-dictation streaming state
        self._segments: list[str] = []   # committed raw segment texts
        self._seg_end = 0                # sample index where committed audio ends
        # polish cache: raw chunk text -> (clean, ms, mode); filled speculatively
        self._spec_lock = threading.Lock()
        self._spec_cache: dict[str, tuple[str, int, str]] = {}
        self._spec_threads: dict[str, threading.Thread] = {}

    # -- control ----------------------------------------------------------
    @property
    def recording(self) -> bool:
        return self._recording

    def start(self, raw: bool = False, hands_free: bool = False) -> None:
        with self._lock:
            if self._recording:
                return
            self._recording = True
            self._raw = raw or self.mode == "verbatim"
            self._hands_free = hands_free
            self._target = (0, "", "")
            self._profile = "general"
            self._segments = []
            self._seg_end = 0
            self._stop_evt.clear()
            with self._spec_lock:
                self._spec_cache.clear()
                self._spec_threads.clear()
            self.recorder.start()
        self.state_changed.emit("listening")
        # Everything else (incl. asking Windows which app has focus) happens off the
        # caller's thread: start() runs inside the keyboard-hook callback.
        self._partial_thread = threading.Thread(target=self._partial_loop, daemon=True)
        self._partial_thread.start()

    def stop(self) -> None:
        with self._lock:
            if not self._recording:
                return
            self._recording = False
            self._stop_evt.set()
            audio = self.recorder.stop()
            raw = self._raw
            target = self._target
            worker = self._partial_thread
        threading.Thread(target=self._finalize, args=(audio, raw, target, worker), daemon=True).start()

    def toggle(self) -> None:
        if self._recording:
            self.stop()
        else:
            self.start(hands_free=True)

    def set_mode(self, mode: str) -> None:
        self.mode = mode if mode in ("auto", "verbatim", *MODE_INSTRUCTIONS) else "auto"

    def _instruction(self) -> str | None:
        return MODE_INSTRUCTIONS.get(self.mode)

    # -- live loop --------------------------------------------------------
    def _partial_loop(self) -> None:
        target = context.foreground()
        with self._lock:
            if not self._recording:
                return
            self._target = target
            self._profile = context.profile_for(target[1], target[2])
        # Clean-up backend may have been down at startup (Ollama still launching): retry.
        if not self.polisher.ok and time.time() - self._polish_checked > 30:
            self._polish_checked = time.time()
            self.polisher.recheck()
            if self.polisher.ok:
                log.info("clean-up backend now available: %s", self.polisher.status)
                threading.Thread(target=self.polisher.warmup, daemon=True).start()
        sr = self.recorder.sr
        interval = self.cfg["stt"]["partial_interval_ms"] / 1000
        tail_text, tail_decoded_len = "", 0
        wait = interval
        while not self._stop_evt.wait(wait):
            t_iter = time.perf_counter()
            audio = self.recorder.snapshot()
            # 1) close a segment at the last pause (or force one if talking non-stop)
            cut = find_silence_cut(audio, sr, start=self._seg_end)
            if cut is not None and not self._stop_evt.is_set():
                seg = trim_silence(audio[self._seg_end:cut], sr)
                text = self._safe_transcribe(seg, sr) if seg.size >= sr * 0.25 else ""
                with self._lock:
                    if not self._recording:
                        return
                    self._seg_end = cut
                    if text:
                        self._segments.append(text)
                if text:
                    self._speculate(text)
                tail_text, tail_decoded_len = "", 0
            # 2) live tail
            tail = audio[self._seg_end:]
            if tail.size - tail_decoded_len >= sr * 0.4 and tail.size >= sr * 0.6:
                tail_decoded_len = tail.size
                window = trim_silence(tail[-sr * TAIL_WINDOW_S:], sr)
                if window.size >= sr * 0.25:
                    t = self._safe_transcribe(window, sr)
                    if t:
                        tail_text = t
                        if tail.size <= sr * TAIL_WINDOW_S:
                            self._speculate(t)
            if self._stop_evt.is_set():
                return
            parts = list(self._segments) + ([tail_text] if tail_text else [])
            if parts:
                self.partial.emit(" ".join(parts))
            # Back off when the machine is busy: never spend more than ~half the time decoding.
            wait = max(interval, (time.perf_counter() - t_iter) * 1.5)
            # 3) hands-free safety: stop after a long silence
            if self._hands_free and audio.size > sr * HANDS_FREE_SILENCE_S \
                    and last_voiced_offset(audio[-sr * HANDS_FREE_SILENCE_S:], sr) >= HANDS_FREE_SILENCE_S - 0.5:
                log.info("hands-free: %ss of silence, stopping", HANDS_FREE_SILENCE_S)
                self.status.emit("stopped (silence)")
                self.stop()
                return

    def _safe_transcribe(self, audio: np.ndarray, sr: int) -> str:
        try:
            return self.stt.transcribe(audio, sr)
        except Exception as e:  # noqa: BLE001
            log.debug("transcribe failed: %s", e)
            return ""

    # -- speculative polish ----------------------------------------------
    def _speculate(self, text: str) -> None:
        if self._raw or not self.polisher.ok or len(text.split()) < self.polisher.min_words:
            return
        with self._spec_lock:
            if text in self._spec_cache or text in self._spec_threads:
                return
            profile, words, instr = self._profile, self.cfg["dictionary"]["words"], self._instruction()

            def work() -> None:
                try:
                    # Background work may queue behind other chunks in Ollama: be patient.
                    result = self.polisher.clean(text, profile=profile, dictionary=words,
                                                 instruction=instr, timeout=90.0)
                except Exception as e:  # noqa: BLE001
                    log.debug("speculative polish failed: %s", e)
                    result = None
                with self._spec_lock:
                    if result is not None:
                        self._spec_cache[text] = result
                    self._spec_threads.pop(text, None)

            th = threading.Thread(target=work, daemon=True)
            self._spec_threads[text] = th
            th.start()

    def _polish_chunk(self, text: str, profile: str, raw: bool) -> tuple[str, int, str]:
        """Cached / in-flight speculative result if available, else polish now."""
        if not raw:
            with self._spec_lock:
                hit = self._spec_cache.get(text)
                th = self._spec_threads.get(text)
            if hit is None and th is not None:
                th.join(timeout=self.polisher.timeout)
                with self._spec_lock:
                    hit = self._spec_cache.get(text)
                if hit is None:   # still queued after the wait: don't hold the paste any longer
                    log.warning("speculative polish still pending; inserting chunk verbatim")
                    return self.polisher.clean(text, profile=profile, raw=True)
            if hit is not None:
                return hit[0], 0, hit[2] + "*"
        return self.polisher.clean(text, profile=profile, dictionary=self.cfg["dictionary"]["words"],
                                   raw=raw, instruction=self._instruction())

    # -- finalize ---------------------------------------------------------
    def _finalize(self, audio: np.ndarray, raw: bool, target: tuple[int, str, str],
                  worker: threading.Thread | None) -> None:
        sr = self.recorder.sr
        audio_s = audio.size / sr
        if worker is not None and worker.is_alive():
            worker.join(timeout=3.0)   # let an in-progress segment commit finish
        with self._lock:
            segments = list(self._segments)
            seg_end = self._seg_end
        self.state_changed.emit("thinking")
        t0 = time.perf_counter()
        tail = trim_silence(audio[seg_end:], sr)
        tail_text = ""
        if tail.size >= sr * 0.25:
            try:
                tail_text = self.stt.transcribe(tail, sr)
            except Exception as e:  # noqa: BLE001
                log.exception("STT failed")
                self.status.emit(f"STT error: {e}")
                self.state_changed.emit("error")
                return
        stt_ms = int((time.perf_counter() - t0) * 1000)
        chunks = segments + ([tail_text] if tail_text else [])
        if not chunks:
            self.status.emit("nothing heard")
            self.state_changed.emit("idle")
            return
        text = " ".join(chunks)
        self.partial.emit(text)

        _, proc, title = target
        profile = context.profile_for(proc, title)
        t_p = time.perf_counter()
        final, modes, prev_raw = "", [], ""
        for chunk in chunks:
            out, _, mode = self._polish_chunk(chunk, profile, raw)
            modes.append(mode)
            if out:
                # Spoken breaks that fell on a segment boundary are stripped inside the
                # chunk clean-up; restore them from the raw text on either side.
                sep = _boundary_break(prev_raw, chunk) if final else ""
                final = final.rstrip() + sep + out if sep.startswith("\n") else (final + " " + out if final else out)
            prev_raw = chunk
        polish_ms = int((time.perf_counter() - t_p) * 1000)
        final = final.replace(" \n", "\n").strip()
        if profile == "terminal":
            final = " ".join(final.split())
        base = {m.rstrip("*") for m in modes}
        mode = ("fallback" if "fallback" in base else "rewrite" if "rewrite" in base
                else "raw" if base == {"raw"} else "clean")
        if all(m.endswith("*") or m == "raw" for m in modes) and mode != "raw":
            mode += "*"

        if final:
            # Don't send Ctrl+V while the push-to-talk key is still physically down.
            deadline = time.time() + 1.5
            while not self.hotkey_released() and time.time() < deadline:
                time.sleep(0.02)
            try:
                inject.paste(final)
            except Exception as e:  # noqa: BLE001
                log.exception("paste failed")
                self.status.emit(f"paste failed: {e}")
        self.last_text = final
        total_ms = int((time.perf_counter() - t0) * 1000)
        timings = {"audio_s": round(audio_s, 1), "segments": len(chunks), "stt_ms": stt_ms,
                   "polish_ms": polish_ms, "total_ms": total_ms, "mode": mode,
                   "profile": profile, "app": proc}
        try:
            self.history.add(text, final, proc, profile, mode, stt_ms, polish_ms, audio_s)
        except Exception:  # noqa: BLE001
            log.exception("history write failed")
        log.info("dictation %s", timings)
        self.finished.emit(final, timings)
        self.state_changed.emit("idle")
