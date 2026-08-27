from __future__ import annotations

import copy
import os
import re
import shutil
import tomllib
from pathlib import Path

import tomli_w

APP_NAME = "Lolaab"
ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.toml"            # the user's copy (git-ignored)
EXAMPLE_PATH = ROOT / "config.example.toml"   # commented template shipped with the repo
DATA_DIR = Path(os.environ.get("APPDATA", str(Path.home()))) / APP_NAME

DEFAULTS: dict = {
    "hotkey": {"keys": ["ctrl_r"], "raw_modifier": "shift"},
    "audio": {"device": "", "sample_rate": 16000, "preroll_ms": 250},
    "stt": {
        "model": "nemo-parakeet-tdt-0.6b-v3",
        "quantization": "",
        "providers": ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"],
        "partial_interval_ms": 600,
    },
    "polish": {
        "backend": "ollama",
        "ollama_url": "http://localhost:11434",
        "ollama_model": "qwen2.5:3b",
        "claude_model": "claude-opus-5",
        "min_words": 4,
        "timeout_s": 12,
    },
    "dictionary": {"words": ["Lolaab"]},
    "ui": {"pill_x": -1, "pill_y": -1},
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load() -> dict:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not CONFIG_PATH.exists():
        if EXAMPLE_PATH.exists():
            shutil.copyfile(EXAMPLE_PATH, CONFIG_PATH)   # keeps the comments
        else:
            save(DEFAULTS)
    with open(CONFIG_PATH, "rb") as f:
        return _merge(DEFAULTS, tomllib.load(f))


def save(cfg: dict) -> None:
    """Full rewrite (used only when no template exists)."""
    with open(CONFIG_PATH, "wb") as f:
        tomli_w.dump(cfg, f)


def save_ui_position(x: int, y: int) -> None:
    """Update just the [ui] position lines in place so the user's comments survive."""
    text = CONFIG_PATH.read_text(encoding="utf-8") if CONFIG_PATH.exists() else ""
    for key, val in (("pill_x", x), ("pill_y", y)):
        pattern = re.compile(rf"^(\s*{key}\s*=\s*)-?\d+", re.M)
        if pattern.search(text):
            text = pattern.sub(rf"\g<1>{val}", text, count=1)
        else:
            text = text.rstrip("\n") + ("\n\n[ui]\n" if "[ui]" not in text else "\n") + f"{key} = {val}\n"
    CONFIG_PATH.write_text(text, encoding="utf-8")
