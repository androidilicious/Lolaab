"""Make pip-installed NVIDIA runtime DLLs (nvidia-cudnn-cu12 etc.) visible to onnxruntime.

Call before the first `import onnxruntime`. No-op when nothing is installed.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_done = False


def setup() -> list[str]:
    global _done
    if _done or sys.platform != "win32":
        return []
    _done = True
    added: list[str] = []
    for sp in sys.path:
        nv = Path(sp) / "nvidia"
        if not nv.is_dir():
            continue
        for pkg in sorted(nv.iterdir()):
            for sub in ("bin", "lib"):
                d = pkg / sub
                if d.is_dir() and any(d.glob("*.dll")):
                    try:
                        os.add_dll_directory(str(d))
                    except OSError:
                        continue
                    os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
                    added.append(str(d))
    return added
