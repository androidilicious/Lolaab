"""Local speech-to-text via onnx-asr (NVIDIA Parakeet by default).

The model is loaded once and kept warm; transcribe() is safe to call from
multiple threads (calls are serialised).
"""
from __future__ import annotations

import logging
import threading
import time

import numpy as np

log = logging.getLogger(__name__)

_DEVICE_NAMES = {
    "CUDAExecutionProvider": "CUDA",
    "DmlExecutionProvider": "DirectML",
    "CPUExecutionProvider": "CPU",
}


class Transcriber:
    def __init__(self, model_name: str, quantization: str = "", providers: list[str] | None = None):
        from . import cuda

        cuda.setup()
        import onnx_asr
        import onnxruntime as ort

        ort.set_default_logger_severity(3)  # errors only; provider fallbacks are logged by us
        available = ort.get_available_providers()
        wanted = [p for p in (providers or []) if p in available] or ["CPUExecutionProvider"]
        self.model_name = model_name
        self._lock = threading.Lock()
        self.model = None
        self.providers: list[str] = []
        last_err: Exception | None = None
        # Try the preferred provider first, then fall back one by one.
        for i in range(len(wanted)):
            chain = wanted[i:]
            if "CPUExecutionProvider" not in chain:
                chain = chain + ["CPUExecutionProvider"]
            try:
                t0 = time.perf_counter()
                self.model = onnx_asr.load_model(
                    model_name, quantization=quantization or None, providers=chain
                )
                # Force session creation + catch provider failures early.
                self.model.recognize(np.zeros(16000, dtype=np.float32), sample_rate=16000)
                # onnxruntime silently falls back to CPU when a provider's DLLs are
                # missing, so ask the session what it actually ended up using.
                self.providers = self._actual_providers(self.model) or chain
                log.info("STT %s loaded on %s in %.1fs", model_name, self.providers[0],
                         time.perf_counter() - t0)
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                self.model = None
                log.warning("STT load with %s failed: %s", chain[0], str(e)[:300])
        if self.model is None:
            raise RuntimeError(f"Could not load STT model {model_name}: {last_err}")

    @staticmethod
    def _actual_providers(model) -> list[str]:
        for path in ("asr._encoder", "asr._model", "_encoder", "_model"):
            obj = model
            try:
                for part in path.split("."):
                    obj = getattr(obj, part)
                return list(obj.get_providers())
            except AttributeError:
                continue
        return []

    @property
    def device(self) -> str:
        p = self.providers[0] if self.providers else "?"
        return _DEVICE_NAMES.get(p, p)

    def warmup(self, sr: int = 16000) -> float:
        """Run a short and a long clip so CUDA kernels/plans exist for both shapes."""
        t0 = time.perf_counter()
        for seconds in (1, 8):
            self.transcribe(np.zeros(sr * seconds, dtype=np.float32), sr)
        return time.perf_counter() - t0

    def transcribe(self, audio: np.ndarray, sr: int = 16000) -> str:
        if audio.size < sr * 0.15:
            return ""
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        with self._lock:
            text = self.model.recognize(audio, sample_rate=sr)
        return (text or "").strip()
