"""Dashboard for the PUSL3123 real-time expression classifier."""

from functools import lru_cache
from time import monotonic
from math import exp

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG, EDGE = "#0b1019", "#29364a"
INK, MUTED, MINT = "#f0f5fb", "#a3b4ca", "#59e3c1"
COLORS = ("#ff8479", "#abd784", "#bd9aff", "#ffce70", "#8dc8ff", "#8c9dfa", "#fc9cdc")


@lru_cache(maxsize=32)
def font(size, bold=False):
    for family in (
        ("segoeuib.ttf", "DejaVuSans-Bold.ttf")
        if bold
        else ("segoeui.ttf", "DejaVuSans.ttf")
    ):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


NAMES = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
CYAN = "#65dafa"


def text(d, x, y, value, size=16, color=INK, bold=False, anchor="lm"):
    d.text((x, y), value, fill=color, font=font(size, bold), anchor=anchor)


@lru_cache(maxsize=16)
def symbol(name, size):
    """Draw portable expression glyphs without relying on an emoji font."""
    icon = Image.new("RGBA", (100, 100))
    d = ImageDraw.Draw(icon)
    c = COLORS[NAMES.index(name)] if name in NAMES else MUTED
    d.ellipse((4, 4, 96, 96), fill=c + "20", outline=c, width=5)
    for x in (33, 67):
        if name == "happy":
            d.arc((x - 9, 35, x + 9, 52), 185, 355, fill=c, width=5)
        else:
            d.ellipse((x - 5, 39, x + 5, 49), fill=c)
        sign = 1 if x == 33 else -1
        if name in ("angry", "sad", "fear", "disgust"):
            s = sign * (6 if name in ("angry", "disgust") else -6)
            d.line((x - 10, 30 - s, x + 10, 30 + s), fill=c, width=5)
    if name == "happy":
        d.arc((25, 35, 75, 78), 12, 168, fill=c, width=6)
    elif name == "sad":
        d.arc((28, 62, 72, 95), 200, 340, fill=c, width=6)
    elif name in ("surprise", "fear"):
        d.ellipse((39, 57, 61, 82 if name == "surprise" else 73), outline=c, width=5)
    elif name == "disgust":
        d.line((29, 69, 46, 62, 56, 70, 71, 63), fill=c, width=5)
    else:
        d.line((32, 69, 68, 63 if name == "angry" else 69), fill=c, width=6)
    return icon.resize((size, size), Image.Resampling.LANCZOS)


def backdrop():
    """Cache the static glass panel, typography and colour washes."""
    y, x = np.ogrid[:720, :1280]
    teal = np.exp(-(((x - 100) / 530) ** 2) - (y / 390) ** 2)
    blue = np.exp(-(((x - 1210) / 470) ** 2) - ((y - 430) / 520) ** 2)
    rgb = [
        a + b * teal + c * blue for a, b, c in ((7, 2, 8), (13, 28, 14), (26, 25, 37))
    ]
    base = Image.fromarray(np.stack(rgb, axis=2).astype(np.uint8))
    d = ImageDraw.Draw(base, "RGBA")
    d.rounded_rectangle((24, 17, 68, 61), 13, MINT)
    for i, h in enumerate((8, 18, 28, 14, 8)):
        u = 32 + i * 6
        d.rounded_rectangle((u, 39 - h // 2, u + 3, 39 + h // 2), 2, BG)
    text(d, 82, 38, "Expression Studio", 25, INK, True)
    text(d, 367, 39, "PUSL3123   /   FER2013", 14, MUTED, True)
    d.rounded_rectangle((812, 78, 1256, 654), 22, "#172641bf", "#354860", 1)
    d.rounded_rectangle((810, 79, 1254, 653), 22, outline="#ffffff09")
    text(d, 838, 112, "Expression analysis", 21, INK, True)
    d.line((838, 268, 1230, 268), "#35445d")
    d.line((838, 593, 1230, 593), "#35445d")
    for i, name in enumerate(NAMES):
        v = 303 + 43 * i
        icon = symbol(name, 26)
        base.paste(icon, (837, v - 13), icon)
        text(d, 873, v, name.capitalize(), 16)
        d.rounded_rectangle((968, v - 4, 1158, v + 4), 4, "#30405a")
    return base


def bgr(hex_color):
    return tuple(bytes.fromhex(hex_color[1:])[::-1])


@lru_cache(maxsize=160)
def badge(title, color, selected):
    """Cache small text badges, never camera images."""
    width = round(font(15, True).getlength(title)) + 34
    image = Image.new("RGB", (width, 34), BG)
    d = ImageDraw.Draw(image)
    d.rounded_rectangle(
        (0, 0, width - 1, 33), 10, BG, outline=color if selected else EDGE
    )
    d.ellipse((11, 13, 18, 20), color)
    text(d, 24, 16, title, 15, INK, True)
    mask = Image.new("L", image.size)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, width - 1, 33), 10, fill=255)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR), np.asarray(mask)


@lru_cache(maxsize=128)
def gauge(color, percent):
    ring = Image.new("RGBA", (216, 216))
    arc = ImageDraw.Draw(ring)
    arc.ellipse((4, 4, 211, 211), outline="#31415a", width=14)
    if percent:
        arc.arc((4, 4, 211, 211), -90, -90 + 3.6 * percent, fill=color, width=14)
    return ring.resize((108, 108), Image.Resampling.LANCZOS)


class ApplicationDisplay:
    """Render BGR frames with stable track selection and clickable controls."""

    WIDTH, HEIGHT = 1280, 720
    buttons = {"camera": (994, 17, 1164, 59), "exit": (1176, 17, 1256, 59)}

    def __init__(self):
        self.selected = None
        self._bars = None
        self._last_update = 0.0
        self.base = backdrop()
        self.mask = Image.new("L", (768, 576))
        ImageDraw.Draw(self.mask).rounded_rectangle((0, 0, 767, 575), 20, fill=255)

        self._outside = np.where(np.asarray(self.mask) == 0)
        self._edges = np.asarray(self.base)[78:654, 24:792][self._outside][:, ::-1]
        self._cache = None
        self._key = None
        self._refresh = 0

    def action(self, x, y):
        for key, (a, b, c, d) in self.buttons.items():
            if a <= x <= c and b <= y <= d:
                return key
        if 812 <= x <= 1256 and 78 <= y <= 654:
            return "next"

    def _camera(self, screen, frame, tracks):
        # Write directly into the output ROI. Never cache a live video frame.
        view = screen[78:654, 24:792]
        h, w = frame.shape[:2]
        scale = min(768 / w, 576 / h)
        rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
        ox, oy = (768 - rw) // 2, (576 - rh) // 2
        cv2.resize(frame, (rw, rh), dst=view[oy : oy + rh, ox : ox + rw])
        for t in tracks:
            x, y, bw, bh = t.box
            a, b = max(4, ox + round(x * scale)), max(4, oy + round(y * scale))
            r, z = min(763, ox + round((x + bw) * scale)), min(
                571, oy + round((y + bh) * scale)
            )
            if r <= a or z <= b:
                continue
            color = COLORS[t.class_index] if t.is_confident else MUTED
            length = max(4, min(32, (r - a) // 4, (z - b) // 4))
            for u, sx in ((a, 1), (r, -1)):
                for v, sy in ((b, 1), (z, -1)):
                    pts = np.int32([(u + sx * length, v), (u, v), (u, v + sy * length)])
                    cv2.polylines(view, [pts], False, (28, 17, 7), 6, cv2.LINE_AA)
                    cv2.polylines(view, [pts], False, bgr(color), 3, cv2.LINE_AA)
            title = f"#{t.track_id}   {t.display_label}"
            if t.is_confident:
                score = self._score if t.track_id == self.selected else t.confidence_percentage
                title += f"   {score:.1f}%"
            tile, mask = badge(title, color, t.track_id == self.selected)
            width = tile.shape[1]
            tx, ty = min(a, 760 - width), b - 42 if b > 47 else min(537, z + 6)
            cv2.copyTo(tile, mask, view[ty : ty + 34, tx : tx + width])
        view[self._outside] = self._edges

    def _off(self, image):
        view = Image.new("RGB", (768, 576), "#0e192a")
        d = ImageDraw.Draw(view)
        for radius in (54, 74, 96):
            d.ellipse(
                (384 - radius, 234 - radius, 384 + radius, 234 + radius),
                outline="#203349",
                width=2,
            )
        d.rounded_rectangle((355, 214, 398, 254), 8, outline=MINT, width=3)
        d.polygon(
            [(401, 226), (416, 217), (416, 251), (401, 242)], outline=MINT, width=3
        )
        d.line((355, 204, 414, 264), BG, 10)
        d.line((355, 204, 414, 264), MINT, 3)
        text(d, 384, 364, "Camera off", 30, INK, True, "mm")
        text(
            d,
            384,
            405,
            "Press C to resume the live preview",
            17,
            MUTED,
            False,
            "mm",
        )
        image.paste(view, (24, 78), self.mask)

    def _analysis(self, image, focus, count, live):
        d = ImageDraw.Draw(image)
        if focus:
            text(d, 1230, 112, f"ID {focus.track_id}", 15, MINT, True, "rm")
        confident = focus is not None and focus.is_confident
        color = COLORS[focus.class_index] if confident else MUTED
        title = focus.display_label if focus else ("No face" if live else "Paused")
        note = (
            ("Smoothed score" if confident else "Low confidence")
            if focus
            else ("Move into view" if live else "Camera is off")
        )
        icon = symbol(NAMES[focus.class_index] if confident else "", 54)
        image.paste(icon, (838, 173), icon)
        text(d, 906, 183, title, 28, color, True)
        text(d, 907, 220, note, 15, MUTED)
        p = max(0, min(100, focus.confidence_percentage)) if confident else 0
        score = f"{p:.1f}%" if confident else "—"
        ring = gauge(color, round(p))
        image.paste(ring, (1122, 146), ring)
        text(d, 1176, 200, score, 18, INK, True, "mm")
        # Ease only the bar lengths. Labels and numerical scores use the tracker.
        scores = focus.probability_map if focus else {}
        now = monotonic()
        if not focus:
            self._bars = None
        elif self._bars is None:
            self._bars = dict(scores)
        else:
            alpha = 1 - exp(-(now - self._last_update) / 0.075)
            for name in NAMES:
                old = self._bars.get(name, 0.0)
                self._bars[name] = old + alpha * (scores.get(name, 0.0) - old)
        self._last_update = now
        for i, name in enumerate(NAMES):
            y = 303 + i * 43
            p = scores.get(name, 0.0)
            length = round(190 * (self._bars or {}).get(name, 0.0))
            if length:
                d.rounded_rectangle(
                    (968, y - 4, 968 + length, y + 4), min(4, length // 2), COLORS[i]
                )
            text(
                d,
                1230,
                y,
                f"{p:.1%}" if focus else "—",
                15,
                COLORS[i] if confident and i == focus.class_index else MUTED,
                True,
                "rm",
            )
        text(
            d,
            838,
            624,
            "TAB   /   Next face" if count > 1 else "YuNet   /   Deeper CNN",
            15,
            MUTED,
        )
        text(d, 1230, 624, "CPU", 14, CYAN, True, "rm")

    def render(self, frame, tracks, fps=0, detect_ms=0, cnn_ms=0, cycle=False):
        live = frame is not None
        tracks = list(tracks) if live else []
        last_id = self.selected
        ids = [t.track_id for t in tracks]
        if self.selected not in ids:
            self.selected = ids[0] if ids else None
        if cycle and ids:
            self.selected = ids[(ids.index(self.selected) + 1) % len(ids)]
        if self.selected != last_id:
            self._bars = None
        focus = tracks[ids.index(self.selected)] if ids else None
        # Throttle only the instrument panel. State changes and video are immediate.
        key = (live, tuple(ids), self.selected, focus.display_label if focus else None)
        now = monotonic()
        if key != self._key or (live and now >= self._refresh):
            self._cache = self._shell(live, focus, ids, fps, detect_ms, cnn_ms)
            self._key = key
            self._score = focus.confidence_percentage if focus else None
            self._refresh = now + 0.20
        screen = self._cache.copy()
        if live:
            self._camera(screen, frame, tracks)
        return screen

    def _shell(self, live, focus, ids, fps, detect_ms, cnn_ms):
        image = self.base.copy()
        if not live:
            self._off(image)
        self._analysis(image, focus, len(ids), live)
        d = ImageDraw.Draw(image)
        d.rounded_rectangle(self.buttons["camera"], 12, MINT)
        d.rounded_rectangle((1008, 31, 1025, 45), 3, outline=BG, width=2)
        d.polygon([(1028, 35), (1034, 31), (1034, 45), (1028, 41)], fill=BG)
        text(d, 1042, 38, "Stop camera" if live else "Start camera", 15, BG, True)
        d.rounded_rectangle(self.buttons["exit"], 12, "#1a273b", "#364967")
        text(d, 1216, 38, "Exit  Q", 15, INK, True, "mm")
        d.ellipse((842, 34, 851, 43), MINT if live else MUTED)
        text(d, 862, 38, "LIVE" if live else "OFF", 14, MINT if live else MUTED, True)
        text(d, 930, 38, "C", 14, MUTED, True)
        d.rounded_rectangle((920, 25, 953, 51), 7, outline="#43536c")
        metrics = [
            (24, 161, "Faces", str(len(ids))),
            (174, 333, "FPS", f"{fps:.1f}" if live else "—"),
            (346, 554, "Detection", f"{detect_ms:.1f} ms" if live else "—"),
            (567, 792, "CNN", f"{cnn_ms:.1f} ms" if focus else "—"),
        ]
        for left, right, name, value in metrics:
            d.rounded_rectangle((left, 667, right, 708), 12, "#142137", EDGE)
            text(d, left + 15, 687, name, 15, MUTED)
            text(d, right - 15, 687, value, 16, MINT, True, "rm")
        d.rounded_rectangle((943, 684, 958, 696), 3, outline=MINT, width=2)
        d.arc((946, 676, 955, 690), 180, 360, fill=MINT, width=2)
        text(d, 970, 687, "Local processing   /   No recording", 15, MUTED)
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
