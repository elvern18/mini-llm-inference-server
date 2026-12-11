"""A small hand-drawn SVG renderer in the style of Excalidraw.

Lines follow rough.js, the library Excalidraw draws with: each stroke is a cubic
curve with small random offsets, drawn twice. Every shape takes its own random
seed from its kind and position, so moving one shape never changes the wobble of
another, and the same script always writes the same bytes. Text is Excalifont,
turned into outlines with matplotlib, so the SVG needs no font to display.
"""

import math
import random
import tempfile
from pathlib import Path

from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath

FONT_DIR = Path(__file__).resolve().parent / "fonts"
FONTS = [FONT_DIR / "Excalifont-Regular-latin.woff2", FONT_DIR / "Excalifont-Regular-greek.woff2"]

INK = "#1e1e1e"
MUTED = "#495057"
FAINT = "#868e96"
# Excalidraw's open-color palette: a light fill, a mid fill and a dark stroke per hue.
HUES = {
    "blue": ("#e7f5ff", "#a5d8ff", "#1971c2"),
    "green": ("#ebfbee", "#b2f2bb", "#2f9e44"),
    "orange": ("#fff4e6", "#ffd8a8", "#e8590c"),
    "red": ("#fff5f5", "#ffc9c9", "#e03131"),
    "grey": ("#f8f9fa", "#e9ecef", "#868e96"),
    "yellow": ("#fff9db", "#ffec99", "#f08c00"),
    "violet": ("#f3f0ff", "#d0bfff", "#6741d9"),
}
STROKE = 1.25
MAX_OFFSET = 2.0


def light(hue):
    return HUES[hue][0]


def mid(hue):
    return HUES[hue][1]


def dark(hue):
    return HUES[hue][2]


def _fmt(v):
    return f"{v:.1f}".rstrip("0").rstrip(".")


def _pt(x, y):
    return f"{_fmt(x)} {_fmt(y)}"


class Rough:
    """The random offsets of one shape (rough.js's _offset, _line and _bezierTo)."""

    def __init__(self, key, roughness=1.0):
        self.rng = random.Random(key)
        self.roughness = roughness

    def off(self, x, gain=1.0):
        return self.roughness * gain * (self.rng.random() * 2 * x - x)

    def line(self, x1, y1, x2, y2, overlay):
        length = math.hypot(x2 - x1, y2 - y1)
        gain = 1.0 if length < 200 else 0.4 if length > 500 else 1.233334 - 0.0016668 * length
        offset = MAX_OFFSET if MAX_OFFSET ** 2 * 100 <= length ** 2 else length / 10
        jitter = offset / 2 if overlay else offset
        diverge = 0.2 + self.rng.random() * 0.2
        bow_x = self.off(MAX_OFFSET * (y2 - y1) / 200, gain)
        bow_y = self.off(MAX_OFFSET * (x1 - x2) / 200, gain)

        def r():
            return self.off(jitter, gain)

        start = _pt(x1 + r(), y1 + r())
        c1 = _pt(bow_x + x1 + (x2 - x1) * diverge + r(), bow_y + y1 + (y2 - y1) * diverge + r())
        c2 = _pt(bow_x + x1 + 2 * (x2 - x1) * diverge + r(), bow_y + y1 + 2 * (y2 - y1) * diverge + r())
        return f"M{start} C{c1} {c2} {_pt(x2 + r(), y2 + r())}"

    def double_line(self, x1, y1, x2, y2):
        return self.line(x1, y1, x2, y2, False) + self.line(x1, y1, x2, y2, True)

    def bezier(self, p0, c1, c2, p3):
        parts = []
        for spread in (1.0, 1.3):
            def r():
                return self.off(spread)
            start = p0 if spread == 1.0 else (p0[0] + r(), p0[1] + r())
            parts.append(f"M{_pt(*start)} C{_pt(c1[0] + r(), c1[1] + r())} "
                         f"{_pt(c2[0] + r(), c2[1] + r())} {_pt(p3[0] + r(), p3[1] + r())}")
        return "".join(parts)


def _catmull_rom(points):
    """A smooth path through the points (rough.js _curve, tightness 0)."""
    d = f"M{_pt(*points[1])}"
    for i in range(1, len(points) - 2):
        p0, p1, p2, p3 = points[i - 1], points[i], points[i + 1], points[i + 2]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f" C{_pt(*c1)} {_pt(*c2)} {_pt(*p2)}"
    return d


class Fonts:
    """Excalifont, with its Greek subset as the fallback for letters like gamma.

    The fonts are the WOFF2 files Excalidraw ships; fontTools (with brotli) unpacks each
    one into a TrueType file in a temporary folder, because matplotlib reads only those.
    Widths are the glyphs' advance widths from the font's hmtx table, which is how
    TextPath places glyphs (the fonts have no kern table), so measured and drawn text line up."""

    def __init__(self, files=FONTS):
        from fontTools.ttLib import TTFont
        self._folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # removed when the script exits
        self.props, self.tables = [], []
        for f in files:
            font = TTFont(str(f))
            font.flavor = None
            ttf = Path(self._folder.name) / f"{f.stem}.ttf"
            font.save(str(ttf))
            self.props.append(FontProperties(fname=str(ttf)))
            self.tables.append((font.getBestCmap(), font["hmtx"].metrics, font["head"].unitsPerEm))

    def runs(self, s):
        out = []
        for ch in s:
            k = next((i for i, (cmap, _, _) in enumerate(self.tables) if ord(ch) in cmap), 0)
            if out and out[-1][0] == k:
                out[-1][1] += ch
            else:
                out.append([k, ch])
        return out

    def width(self, s, size):
        total = 0.0
        for k, run in self.runs(s):
            cmap, metrics, upem = self.tables[k]
            total += sum(metrics[cmap[ord(ch)]][0] for ch in run if ord(ch) in cmap) * size / upem
        return total


FONT = Fonts()


def _glyph_path(x, y, run, prop, size):
    path = TextPath((0, 0), run, size=size, prop=prop)
    d = []
    for verts, code in path.iter_segments(curves=True, simplify=False):
        pts = [(x + verts[i], y - verts[i + 1]) for i in range(0, len(verts), 2)]
        if code == MplPath.MOVETO:
            d.append("M" + _pt(*pts[0]))
        elif code == MplPath.LINETO:
            d.append("L" + _pt(*pts[0]))
        elif code == MplPath.CURVE3:
            d.append("Q" + " ".join(_pt(*p) for p in pts))
        elif code == MplPath.CURVE4:
            d.append("C" + " ".join(_pt(*p) for p in pts))
        elif code == MplPath.CLOSEPOLY:
            d.append("Z")
    return "".join(d)


class Canvas:
    """One figure: shapes are added in drawing order and written out as one SVG."""

    def __init__(self, width, height, name):
        self.width, self.height, self.name = width, height, name
        self.items = []
        self.glyphs = {}  # (font index, character) -> id of its outline in <defs>

    def glyph(self, k, ch):
        """The id of a character's outline, drawn once at size 100 and reused at any size."""
        if (k, ch) not in self.glyphs:
            self.glyphs[(k, ch)] = f"g{len(self.glyphs)}"
        return self.glyphs[(k, ch)]

    def rough(self, kind, *numbers):
        return Rough(f"{self.name}:{kind}:" + ",".join(_fmt(n) for n in numbers))

    def stroke(self, d, color=INK, width=STROKE, dash=None):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
                          f'stroke-linecap="round" stroke-linejoin="round"{extra}/>')

    def fill(self, d, color):
        self.items.append(f'<path d="{d}" fill="{color}"/>')

    def save(self, path):
        defs = "".join(f'<path id="{gid}" d="{_glyph_path(0, 0, ch, FONT.props[k], 100)}"/>'
                       for (k, ch), gid in self.glyphs.items())
        body = "\n".join(self.items)
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
               f'width="{self.width}" height="{self.height}" viewBox="0 0 {self.width} {self.height}">\n'
               f'<defs>{defs}</defs>\n'
               f'<rect width="{self.width}" height="{self.height}" fill="#ffffff"/>\n{body}\n</svg>\n')
        Path(path).write_text(svg)


# ---------------------------------------------------------------- shapes ---

def line(cv, x1, y1, x2, y2, color=INK, width=STROKE, dash=None, roughness=1.0):
    r = cv.rough("line", x1, y1, x2, y2)
    r.roughness = roughness
    d = r.line(x1, y1, x2, y2, False) if dash else r.double_line(x1, y1, x2, y2)
    cv.stroke(d, color, width, dash)


def _round_rect_d(x, y, w, h, rad):
    return (f"M{_pt(x + rad, y)} L{_pt(x + w - rad, y)} Q{_pt(x + w, y)} {_pt(x + w, y + rad)} "
            f"L{_pt(x + w, y + h - rad)} Q{_pt(x + w, y + h)} {_pt(x + w - rad, y + h)} "
            f"L{_pt(x + rad, y + h)} Q{_pt(x, y + h)} {_pt(x, y + h - rad)} "
            f"L{_pt(x, y + rad)} Q{_pt(x, y)} {_pt(x + rad, y)} Z")


def _corner(r, p0, c, p2, single):
    c1 = (p0[0] + 2 / 3 * (c[0] - p0[0]), p0[1] + 2 / 3 * (c[1] - p0[1]))
    c2 = (p2[0] + 2 / 3 * (c[0] - p2[0]), p2[1] + 2 / 3 * (c[1] - p2[1]))
    d = r.bezier(p0, c1, c2, p2)
    return d[:d.index("M", 1)] if single else d


def rect(cv, x, y, w, h, fill=None, color=INK, width=STROKE, radius=8, dash=None, roughness=1.0):
    rad = min(radius, w / 2, h / 2)
    r = cv.rough("rect", x, y, w, h)
    r.roughness = roughness
    if fill:
        cv.fill(_round_rect_d(x + r.off(0.8), y + r.off(0.8), w, h, rad), fill)
    if color is None:
        return
    a, b, c, e = (x, y), (x + w, y), (x + w, y + h), (x, y + h)
    edges = [((x + rad, y), (x + w - rad, y)), ((x + w, y + rad), (x + w, y + h - rad)),
             ((x + w - rad, y + h), (x + rad, y + h)), ((x, y + h - rad), (x, y + rad))]
    d = "".join(r.line(*p, *q, False) if dash else r.double_line(*p, *q) for p, q in edges)
    if rad > 1:
        corners = [((x + w - rad, y), b, (x + w, y + rad)), ((x + w, y + h - rad), c, (x + w - rad, y + h)),
                   ((x + rad, y + h), e, (x, y + h - rad)), ((x, y + rad), a, (x + rad, y))]
        d += "".join(_corner(r, p0, cc, p2, bool(dash)) for p0, cc, p2 in corners)
    cv.stroke(d, color, width, dash)


def _ellipse_points(r, cx, cy, rx, ry, spread, inc, overlap):
    a0 = r.off(0.5) - math.pi / 2
    pts = [(cx + r.off(spread) + 0.9 * rx * math.cos(a0 - inc), cy + r.off(spread) + 0.9 * ry * math.sin(a0 - inc))]
    angle = a0
    while angle < a0 + 2 * math.pi - 0.01:
        pts.append((cx + r.off(spread) + rx * math.cos(angle), cy + r.off(spread) + ry * math.sin(angle)))
        angle += inc
    for frac, scale in ((overlap * 0.5 + 2 * math.pi, 1.0), (overlap, 0.98), (overlap * 0.5, 0.9)):
        pts.append((cx + r.off(spread) + scale * rx * math.cos(a0 + frac),
                    cy + r.off(spread) + scale * ry * math.sin(a0 + frac)))
    return pts


def ellipse(cv, cx, cy, w, h, fill=None, color=INK, width=STROKE):
    r = cv.rough("ellipse", cx, cy, w, h)
    rx, ry = w / 2 + r.off(w * 0.005), h / 2 + r.off(h * 0.005)
    steps = max(9, math.ceil(9 / math.sqrt(200) * math.sqrt(2 * math.pi * math.sqrt((rx * rx + ry * ry) / 2))))
    inc = 2 * math.pi / steps
    if fill:
        cv.items.append(f'<ellipse cx="{_fmt(cx + r.off(0.6))}" cy="{_fmt(cy + r.off(0.6))}" '
                        f'rx="{_fmt(rx)}" ry="{_fmt(ry)}" fill="{fill}"/>')
    overlap = inc * (0.1 + r.rng.random() * 0.5)
    d = "".join(_catmull_rom(_ellipse_points(r, cx, cy, rx, ry, s, inc, overlap)) for s in (0.6, 0.9))
    cv.stroke(d, color, width)


def curve(cv, p0, p1, p2, color=INK, width=STROKE, dash=None):
    """A quadratic curve from p0 to p2 bent towards p1."""
    r = cv.rough("curve", *p0, *p1, *p2)
    c1 = (p0[0] + 2 / 3 * (p1[0] - p0[0]), p0[1] + 2 / 3 * (p1[1] - p0[1]))
    c2 = (p2[0] + 2 / 3 * (p1[0] - p2[0]), p2[1] + 2 / 3 * (p1[1] - p2[1]))
    d = r.bezier(p0, c1, c2, p2)
    cv.stroke(d[:d.index("M", 1)] if dash else d, color, width, dash)


def arrow(cv, start, end, bend=0.0, color=INK, width=STROKE, head=11, dash=None):
    """An arrow from start to end; bend pushes its middle sideways (pixels, + is to the left)."""
    (x1, y1), (x2, y2) = start, end
    length = math.hypot(x2 - x1, y2 - y1)
    nx, ny = (y1 - y2) / length, (x2 - x1) / length
    mid = ((x1 + x2) / 2 + nx * bend, (y1 + y2) / 2 + ny * bend)
    if bend:
        curve(cv, start, mid, end, color, width, dash)
    else:
        line(cv, x1, y1, x2, y2, color, width, dash)
    angle = math.atan2(y2 - mid[1], x2 - mid[0])
    for side in (-1, 1):
        a = angle + math.pi + side * math.radians(26)
        line(cv, x2, y2, x2 + head * math.cos(a), y2 + head * math.sin(a), color, width)


def hachure(cv, x, y, w, h, color, gap=5.5, width=1.0, angle=-41):
    """Excalidraw's hatched fill: parallel sketchy lines clipped to the rectangle."""
    a = math.radians(angle)
    dx, dy = math.cos(a), math.sin(a)
    nx, ny = -dy, dx
    proj = [px * nx + py * ny for px, py in ((x, y), (x + w, y), (x, y + h), (x + w, y + h))]
    t = min(proj) + gap / 2
    while t < max(proj):
        bx, by = t * nx, t * ny
        s_lo, s_hi = -1e9, 1e9
        for b, d, lo, hi in ((bx, dx, x, x + w), (by, dy, y, y + h)):
            s1, s2 = (lo - b) / d, (hi - b) / d
            s_lo, s_hi = max(s_lo, min(s1, s2)), min(s_hi, max(s1, s2))
        if s_hi - s_lo > 2:
            line(cv, bx + s_lo * dx, by + s_lo * dy, bx + s_hi * dx, by + s_hi * dy, color, width, roughness=0.5)
        t += gap


# ------------------------------------------------------------------ text ---

def text(cv, x, y, s, size=15, color=INK, anchor="start", middle=False, line_gap=1.3):
    """Draws text with its baseline at y (or centred on y with middle=True); returns its width.

    s is a string (newlines start new lines) or a list of (string, colour) pieces on one line."""
    if isinstance(s, str) and "\n" in s:
        lines = s.split("\n")
        top = y - (len(lines) - 1) * size * line_gap / 2 if middle else y
        return max(text(cv, x, top + i * size * line_gap, ln, size, color, anchor, middle)
                   for i, ln in enumerate(lines))
    pieces = [(s, color)] if isinstance(s, str) else s
    total = sum(FONT.width(p, size) for p, _ in pieces)
    x0 = x - total / 2 if anchor == "middle" else x - total if anchor == "end" else x
    base = y + 0.32 * size if middle else y
    scale = f"{size / 100:.4f}".rstrip("0").rstrip(".")
    for piece, col in pieces:
        uses = []
        for k, run in FONT.runs(piece):
            for ch in run:
                if not ch.isspace():
                    uses.append(f'<use xlink:href="#{cv.glyph(k, ch)}" transform="translate({_pt(x0, base)}) scale({scale})"/>')
                x0 += FONT.width(ch, size)
        if uses:
            cv.items.append(f'<g fill="{col}">' + "".join(uses) + "</g>")
    return total


def width_of(s, size=15):
    return FONT.width(s, size)


# ------------------------------------------------------------- symbols ---

def check(cv, x, y, s=11, color=None):
    color = color or dark("green")
    line(cv, x - 0.5 * s, y, x - 0.1 * s, y + 0.45 * s, color, 2.0, roughness=0.6)
    line(cv, x - 0.1 * s, y + 0.45 * s, x + 0.6 * s, y - 0.55 * s, color, 2.0, roughness=0.6)


def cross(cv, x, y, s=10, color=None):
    color = color or dark("red")
    line(cv, x - s / 2, y - s / 2, x + s / 2, y + s / 2, color, 2.0, roughness=0.6)
    line(cv, x - s / 2, y + s / 2, x + s / 2, y - s / 2, color, 2.0, roughness=0.6)


def badge(cv, x, y, label, hue="grey", size=24):
    """A circled step number."""
    ellipse(cv, x, y, size, size, fill=mid(hue) if hue != "grey" else light("grey"))
    text(cv, x, y, str(label), size=size * 0.62, anchor="middle", middle=True)


def cell(cv, x, y, label, fill="#ffffff", color=INK, size=34, dash=None, text_color=INK, font=18, strike=False):
    """A token box with its top-left corner at x, y."""
    rect(cv, x, y, size, size, fill=fill, color=color, width=1.2, radius=6, dash=dash, roughness=0.55)
    shown = "␣" if label == " " else label
    if label == " ":
        cx, cy = x + size / 2, y + size * 0.62
        line(cv, cx - 7, cy - 3, cx - 7, cy + 1, text_color, 1.4, roughness=0.3)
        line(cv, cx - 7, cy + 1, cx + 7, cy + 1, text_color, 1.4, roughness=0.3)
        line(cv, cx + 7, cy + 1, cx + 7, cy - 3, text_color, 1.4, roughness=0.3)
    elif shown:
        text(cv, x + size / 2, y + size / 2, shown, size=font, color=text_color, anchor="middle", middle=True)
    if strike:
        line(cv, x + 5, y + size - 6, x + size - 5, y + 6, dark("red"), 1.6, roughness=0.5)
