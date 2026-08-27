"""Render the orb in its states to PNGs (offscreen) so the look can be checked without a screen.

usage: python scripts/ui_preview.py out_dir
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from lolaab.ui import pill as P  # noqa: E402

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
app = QApplication(sys.argv)
w = P.Pill()
w.place(400, 300)
w.show()


def snap(name: str) -> None:
    app.processEvents()
    img = QImage(w.size(), QImage.Format.Format_ARGB32)
    img.fill(QColor("#c8ccd4"))  # neutral desktop-ish background
    painter = QPainter(img)
    w.render(painter, QPoint(0, 0))
    painter.end()
    img.save(str(out / f"{name}.png"))
    print(name, w.size().width(), "x", w.size().height())


w.set_state("idle")
snap("1_idle")
w.set_mode("formal")
snap("2_idle_mode_badge")
w.set_state("listening", "can you send me the report by Friday")
w.set_level(0.06)
snap("3_listening")
w.set_state("thinking", "Can you send me the report by Friday?")
snap("4_thinking")
w.flash_done("✓ Can you send me the report by Friday?")
snap("5_done")
w.set_state("idle")
w.expand()
w._anim.stop()
w._p = 1.0
w._hover = 3
w._relayout()
snap("6_expanded_hover")

# radial hit-testing sanity: every option centre must resolve to that option
centres = w._item_centers(1.0)
ok = all(w._hit_item(c.toPoint()) == i for i, c in enumerate(centres))
print("hit-test ok:", ok)
print("orb hit:", w._hit_orb(w._orb_local), "| miss:", w._hit_item(QPoint(2, 2)))
app.quit()
