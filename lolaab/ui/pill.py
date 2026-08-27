"""The orb: a tiny always-on-top dot that never steals focus.

- idle      : 30 px translucent orb, no text (hover for the hint)
- listening : stretches into a pill with the live transcript + level meter
- click     : options fan out radially; click one, or click away / leave to collapse
- drag      : moves it; the position is remembered by the app

Implementation notes (Windows):
* The window has a FIXED size and only moves when dragged. Resizing a layered
  window on every state change is slow and causes spurious enter/leave events.
* A per-pixel-transparent window is click-through AND hover-through wherever
  nothing is painted. While the menu is open we paint an almost-invisible fill
  so the gaps between options still count as "inside" (no false leave events).
* Dimming is painted, not done with setWindowOpacity (which re-layers the window).
* Option glyphs are rendered once into pixmaps; drawing colour emoji per frame is costly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from PySide6.QtCore import (QEasingCurve, QPoint, QPointF, QRectF, Qt, QTimer,
                            QVariantAnimation, Signal)
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QWidget

ORB = 30           # idle orb diameter
PILL_H = 36        # height when showing text
ITEM = 38          # radial option diameter
RADIUS = 100       # radial menu radius
ARC = (180.0, 0.0)     # degrees (0 = right, 90 = up): a half-circle fan over the orb
MAX_W = 380        # widest text pill
PAD = 10
BELOW = max(PILL_H, ITEM) // 2 + PAD
WIN_W = max(2 * (RADIUS + ITEM // 2 + PAD), MAX_W + 2 * PAD)
WIN_H = RADIUS + ITEM // 2 + PAD + BELOW

COLORS = {
    "loading": QColor("#6b7280"),
    "idle": QColor("#111827"),
    "listening": QColor("#dc2626"),
    "thinking": QColor("#2563eb"),
    "done": QColor("#059669"),
    "error": QColor("#b45309"),
}
MODE_BADGE = {"auto": "", "verbatim": "V", "formal": "F", "casual": "C", "bullets": "≡"}


@dataclass(frozen=True)
class Item:
    id: str
    glyph: str
    label: str
    group: str | None = None


ITEMS = [
    Item("dictate", "🎙", "Dictate hands-free (click again to stop)"),
    Item("mode:auto", "✨", "Auto clean-up", "mode"),
    Item("mode:verbatim", "Aa", "Verbatim (no clean-up)", "mode"),
    Item("mode:formal", "👔", "Formal", "mode"),
    Item("mode:casual", "💬", "Casual", "mode"),
    Item("mode:bullets", "≡", "Bullet points", "mode"),
    Item("copy", "📋", "Copy last dictation"),
    Item("settings", "⚙", "Settings (config.toml)"),
]


class Pill(QWidget):
    action = Signal(str)          # an option was chosen (Item.id)
    moved = Signal(int, int)      # orb centre moved (screen coords)

    def __init__(self):
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setMouseTracking(True)
        self.setFixedSize(WIN_W, WIN_H)

        self.state = "loading"
        self.text = ""
        self.level = 0.0
        self.mode = "auto"
        self.hint = "Lolaab"
        self._anchor = QPoint(200, 200)      # orb centre, screen coords
        self._flip = False                   # fan downwards when near the top edge
        self._orb_local = QPoint(WIN_W // 2, WIN_H - BELOW)
        self._expanded = False
        self._p = 0.0                        # radial expansion progress 0..1
        self._hover: int | None = None
        self._hovering = False
        self._press: QPoint | None = None
        self._drag_from: QPoint | None = None
        self._dragging = False

        self._font = QFont("Segoe UI", 9)
        self._badge_font = QFont("Segoe UI", 7, QFont.Weight.Bold)
        self._fm = QFontMetrics(self._font)
        self._glyphs: dict[str, QPixmap] = {}

        self._anim = QVariantAnimation(self)
        self._anim.setDuration(110)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim)

        self._done_timer = QTimer(self)
        self._done_timer.setSingleShot(True)
        self._done_timer.timeout.connect(lambda: self.set_state("idle"))
        self._collapse_timer = QTimer(self)
        self._collapse_timer.setSingleShot(True)
        self._collapse_timer.timeout.connect(self.collapse)

    # ------------------------------------------------------------------ state
    def set_state(self, state: str, text: str | None = None) -> None:
        self.state = state
        if text is not None:
            self.text = text
        if state == "idle":
            self.text = ""
        if state == "listening":
            self.collapse()
        self.update()

    def set_text(self, text: str) -> None:
        if text != self.text:
            self.text = text
            self.update()

    def flash_done(self, text: str, ms: int = 1400) -> None:
        self.set_state("done", text)
        self._done_timer.start(ms)

    def set_level(self, level: float) -> None:
        if self.state == "listening" and abs(level - self.level) > 0.002:
            self.level = level
            self.update()

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.update()

    def set_hint(self, hint: str) -> None:
        self.hint = hint
        self.setToolTip(hint)

    # --------------------------------------------------------------- geometry
    def _showing_text(self) -> bool:
        return bool(self.text) and self.state != "idle"

    def _pill_width(self) -> int:
        if not self._showing_text():
            return ORB
        return max(ORB, min(MAX_W, self._fm.horizontalAdvance(self.text) + 56))

    def place(self, x: int, y: int) -> None:
        """x, y = orb centre in screen coords (negative = default: bottom centre)."""
        screen = QApplication.primaryScreen().availableGeometry()
        if x < 0 or y < 0:
            x = screen.center().x()
            y = screen.bottom() - PILL_H // 2 - 18
        x = max(screen.left() + ORB, min(x, screen.right() - ORB))
        y = max(screen.top() + ORB, min(y, screen.bottom() - ORB))
        self._anchor = QPoint(x, y)
        self._flip = (y - RADIUS - ITEM) < screen.top()
        self._orb_local = QPoint(WIN_W // 2, BELOW if self._flip else WIN_H - BELOW)
        self.move(self._anchor.x() - self._orb_local.x(), self._anchor.y() - self._orb_local.y())
        self.update()

    def anchor(self) -> QPoint:
        return QPoint(self._anchor)

    def _item_centers(self, p: float | None = None) -> list[QPointF]:
        p = self._p if p is None else p
        n = len(ITEMS)
        a0, a1 = ARC
        pts = []
        for i in range(n):
            a = math.radians(a0 + (a1 - a0) * i / (n - 1))
            dx, dy = math.cos(a) * RADIUS * p, -math.sin(a) * RADIUS * p
            if self._flip:
                dy = -dy
            pts.append(QPointF(self._orb_local.x() + dx, self._orb_local.y() + dy))
        return pts

    def _hit_item(self, pos: QPoint) -> int | None:
        if not self._expanded:
            return None
        for i, c in enumerate(self._item_centers(1.0)):
            if (QPointF(pos) - c).manhattanLength() <= ITEM * 0.62:
                return i
        return None

    def _hit_orb(self, pos: QPoint) -> bool:
        w = self._pill_width()
        r = QRectF(self._orb_local.x() - w / 2, self._orb_local.y() - PILL_H / 2, w, PILL_H)
        return r.contains(QPointF(pos))

    # -------------------------------------------------------------- expansion
    def expand(self) -> None:
        if self._expanded:
            return
        self._expanded = True
        self._hover = None
        self._collapse_timer.stop()
        self._animate_to(1.0)

    def collapse(self) -> None:
        self._collapse_timer.stop()
        if not self._expanded:
            return
        self._expanded = False
        self._hover = None
        self._animate_to(0.0)

    def toggle_menu(self) -> None:
        self.collapse() if self._expanded else self.expand()

    def _animate_to(self, target: float) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._p)
        self._anim.setEndValue(target)
        self._anim.start()

    def _on_anim(self, v) -> None:
        self._p = float(v)
        self.update()

    # --------------------------------------------------------------- painting
    def _glyph(self, item: Item) -> QPixmap:
        pm = self._glyphs.get(item.id)
        if pm is None:
            dpr = self.devicePixelRatioF()
            pm = QPixmap(int(ITEM * dpr), int(ITEM * dpr))
            pm.setDevicePixelRatio(dpr)
            pm.fill(Qt.GlobalColor.transparent)
            p = QPainter(pm)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            emoji = ord(item.glyph[0]) > 0x2000 and len(item.glyph) <= 2
            p.setFont(QFont("Segoe UI Emoji", 12) if emoji else QFont("Segoe UI", 10, QFont.Weight.Bold))
            p.setPen(QColor("white"))
            p.drawText(QRectF(0, 0, ITEM, ITEM), Qt.AlignmentFlag.AlignCenter, item.glyph)
            p.end()
            self._glyphs[item.id] = pm
        return pm

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        ox, oy = self._orb_local.x(), self._orb_local.y()

        if self._p > 0:
            # Almost-invisible fill: keeps the whole fan hit-testable on Windows so
            # moving across the gaps between options doesn't count as leaving.
            p.fillRect(self.rect(), QColor(0, 0, 0, 1))
            for i, (item, c) in enumerate(zip(ITEMS, self._item_centers())):
                selected = item.group == "mode" and item.id == f"mode:{self.mode}"
                bg = QColor("#2563eb") if selected else QColor("#1f2937")
                if i == self._hover:
                    bg = bg.lighter(135)
                bg.setAlphaF(0.92 * self._p)
                p.setBrush(bg)
                p.setPen(QPen(QColor(255, 255, 255, int(70 * self._p)), 1))
                p.drawEllipse(c, ITEM / 2, ITEM / 2)
                p.setOpacity(self._p)
                p.drawPixmap(QPointF(c.x() - ITEM / 2, c.y() - ITEM / 2), self._glyph(item))
                p.setOpacity(1.0)
            if self._hover is not None and self._p > 0.6:
                label = ITEMS[self._hover].label
                w = self._fm.horizontalAdvance(label) + 16
                y = oy + (34 if self._flip else -34 - 22)
                r = QRectF(ox - w / 2, y, w, 22)
                p.setBrush(QColor(17, 24, 39, 230))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawRoundedRect(r, 11, 11)
                p.setPen(QColor("white"))
                p.setFont(self._font)
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, label)

        # orb / pill (dimmed when idle and untouched)
        quiet = self.state == "idle" and not self._expanded and not self._hovering and self._p == 0
        p.setOpacity(0.55 if quiet else 1.0)
        w = self._pill_width()
        h = PILL_H if self._showing_text() else ORB
        rect = QRectF(ox - w / 2, oy - h / 2, w, h)
        p.setBrush(COLORS.get(self.state, COLORS["idle"]))
        p.setPen(QPen(QColor(255, 255, 255, 70), 1))
        p.drawRoundedRect(rect, h / 2, h / 2)

        if self._showing_text():
            lx = rect.left() + 17
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("white"))
            if self.state == "listening":
                amp = min(1.0, self.level * 12)
                for i, f in enumerate((0.55, 1.0, 0.75)):
                    bh = 5 + 14 * amp * f
                    p.drawRoundedRect(QRectF(lx - 7 + i * 5, oy - bh / 2, 3, bh), 1.5, 1.5)
            else:
                p.drawEllipse(QPointF(lx, oy), 4, 4)
            p.setPen(QColor("white"))
            p.setFont(self._font)
            txt = self._fm.elidedText(self.text, Qt.TextElideMode.ElideLeft, int(w - 44))
            p.drawText(QRectF(rect.left() + 30, rect.top(), w - 40, h),
                       Qt.AlignmentFlag.AlignVCenter, txt)
        else:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 40 if self.state == "idle" else 90))
            p.drawEllipse(QPointF(ox, oy), ORB / 2 - 6, ORB / 2 - 6)
            badge = MODE_BADGE.get(self.mode, "")
            if badge:
                p.setBrush(QColor("#2563eb"))
                p.setPen(QPen(QColor("#111827"), 1))
                p.drawEllipse(QPointF(ox + ORB / 2 - 5, oy + ORB / 2 - 5), 6.5, 6.5)
                p.setPen(QColor("white"))
                p.setFont(self._badge_font)
                p.drawText(QRectF(ox + ORB / 2 - 12, oy + ORB / 2 - 12, 14, 14),
                           Qt.AlignmentFlag.AlignCenter, badge)

    # ------------------------------------------------------------------ mouse
    def mousePressEvent(self, e) -> None:
        if e.button() != Qt.MouseButton.LeftButton:
            return
        self._press = e.globalPosition().toPoint()
        self._drag_from = self._press - self._anchor
        self._dragging = False

    def mouseMoveEvent(self, e) -> None:
        pos = e.position().toPoint()
        if self._press is not None and e.buttons() & Qt.MouseButton.LeftButton:
            g = e.globalPosition().toPoint()
            if self._dragging or (g - self._press).manhattanLength() > 4:
                self._dragging = True
                self.collapse()
                self._anchor = g - self._drag_from
                self.move(self._anchor.x() - self._orb_local.x(), self._anchor.y() - self._orb_local.y())
            return
        hit = self._hit_item(pos)
        if hit != self._hover:
            self._hover = hit
            self.update()

    def mouseReleaseEvent(self, e) -> None:
        if self._press is None:
            return
        pos = e.position().toPoint()
        if self._dragging:
            self.place(self._anchor.x(), self._anchor.y())
            self.moved.emit(self._anchor.x(), self._anchor.y())
        else:
            hit = self._hit_item(pos)
            if hit is not None:
                item = ITEMS[hit]
                if item.group == "mode":
                    self.set_mode(item.id.split(":", 1)[1])
                self.collapse()
                self.action.emit(item.id)
            elif self._hit_orb(pos):
                self.toggle_menu()
            else:
                self.collapse()
        self._press = None
        self._drag_from = None
        self._dragging = False

    def enterEvent(self, _e) -> None:
        self._hovering = True
        self._collapse_timer.stop()
        self.update()

    def leaveEvent(self, _e) -> None:
        self._hovering = False
        if self._hover is not None:
            self._hover = None
        if self._expanded:
            self._collapse_timer.start(1200)
        self.update()
