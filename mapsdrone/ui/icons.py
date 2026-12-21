"""Vector icons drawn at runtime (no image files needed), crisp at any DPI."""
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF

PALETTE = {
    "data": "#4EA8DE", "photo": "#F4A261", "lidar": "#B388FF", "surface": "#2EC4B6", "contour": "#E9C46A",
    "volume": "#FF8FA3", "georef": "#80ED99", "vector": "#90E0EF", "report": "#FFD166", "view": "#CDD7E1",
}


def make_icon(glyph: str, color: str = "#4EA8DE", size: int = 64) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    c = QColor(color)
    p.setBrush(c.darker(260))
    p.setPen(QPen(c, size * 0.05))
    p.drawRoundedRect(QRectF(size * 0.06, size * 0.06, size * 0.88, size * 0.88), size * 0.2, size * 0.2)
    p.setPen(QPen(c, size * 0.07, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    s = size
    if glyph == "#contours":
        for k, r in enumerate((0.34, 0.24, 0.13)):
            p.drawEllipse(QPointF(s / 2, s / 2), s * r, s * r * 0.75)
    elif glyph == "#tin":
        pts = [QPointF(s * .2, s * .75), QPointF(s * .5, s * .2), QPointF(s * .8, s * .7), QPointF(s * .45, s * .55)]
        for a, b in ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)):
            p.drawLine(pts[a], pts[b])
    elif glyph == "#pile":
        path = QPainterPath(QPointF(s * .15, s * .75))
        path.quadTo(QPointF(s * .5, s * .05), QPointF(s * .85, s * .75))
        path.closeSubpath()
        p.setBrush(c.darker(140))
        p.drawPath(path)
    elif glyph == "#cloud":
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        import random
        rnd = random.Random(glyph)
        for _ in range(40):
            x, y = rnd.uniform(.2, .8), rnd.uniform(.25, .75)
            p.drawEllipse(QPointF(s * x, s * y), s * .025, s * .025)
    elif glyph == "#drone":
        p.drawLine(QPointF(s * .25, s * .25), QPointF(s * .75, s * .75))
        p.drawLine(QPointF(s * .75, s * .25), QPointF(s * .25, s * .75))
        for x, y in ((.25, .25), (.75, .25), (.25, .75), (.75, .75)):
            p.drawEllipse(QPointF(s * x, s * y), s * .12, s * .05)
        p.setBrush(c)
        p.drawRoundedRect(QRectF(s * .4, s * .4, s * .2, s * .2), 3, 3)
    elif glyph == "#target":
        p.drawEllipse(QPointF(s / 2, s / 2), s * .28, s * .28)
        p.drawLine(QPointF(s / 2, s * .15), QPointF(s / 2, s * .85))
        p.drawLine(QPointF(s * .15, s / 2), QPointF(s * .85, s / 2))
    elif glyph == "#doc":
        p.drawRect(QRectF(s * .28, s * .2, s * .44, s * .6))
        for y in (.35, .47, .59):
            p.drawLine(QPointF(s * .36, s * y), QPointF(s * .64, s * y))
    else:
        p.setPen(QColor("#FFFFFF"))
        f = QFont("Segoe UI Symbol", int(s * 0.36))
        f.setBold(True)
        p.setFont(f)
        p.drawText(QRectF(0, 0, s, s), Qt.AlignCenter, glyph)
    p.end()
    return QIcon(pm)
