#!/usr/bin/env python3
"""Compose the README hero banner and GitHub social preview from real UI screenshots.

The images are built from the actual app screenshots in ``docs/`` so the README
never shows a mock-up. Requires Pillow (already in requirements-ml.txt and
requirements-platform.txt) and a Noto Sans or DejaVu Sans font.

    python scripts/make_brand_assets.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SCREENSHOTS = ROOT / "docs"
OUTPUT = ROOT / "docs" / "assets"
FONT_DIRS = [
    Path("/usr/share/fonts/noto"),
    Path("/usr/share/fonts/truetype/noto"),
    Path("/usr/share/fonts/truetype/dejavu"),
    Path("/usr/share/fonts/truetype/liberation"),
    Path("/System/Library/Fonts"),
    Path("C:/Windows/Fonts"),
]


def font(size: int, weight: str = "Regular") -> ImageFont.FreeTypeFont:
    candidates = {
        "Bold": ["NotoSans-Bold.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "Arial Bold.ttf"],
        "ExtraBold": [
            "NotoSans-Bold.ttf",
            "DejaVuSans-Bold.ttf",
            "LiberationSans-Bold.ttf",
            "Arial Bold.ttf",
        ],
        "Medium": ["NotoSans-Medium.ttf", "NotoSans-Regular.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"],
        "Regular": ["NotoSans-Regular.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf"],
    }[weight]
    for directory in FONT_DIRS:
        for name in candidates:
            path = directory / name
            if path.is_file():
                return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def rounded_card(image: Image.Image, radius: int, border: str = "#e2e8f0") -> Image.Image:
    image = image.convert("RGBA")
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, image.width - 1, image.height - 1), radius=radius, fill=255)
    card = Image.new("RGBA", (image.width + 4, image.height + 4), (0, 0, 0, 0))
    border_layer = Image.new("RGBA", card.size, (0, 0, 0, 0))
    ImageDraw.Draw(border_layer).rounded_rectangle(
        (0, 0, card.width - 1, card.height - 1), radius=radius + 2, fill=border
    )
    card.alpha_composite(border_layer)
    card.paste(image, (2, 2), mask)
    return card


def drop_shadow(card: Image.Image, blur: int, offset: tuple[int, int], opacity: int) -> Image.Image:
    pad = blur * 2
    shadow = Image.new("RGBA", (card.width + pad * 2, card.height + pad * 2), (0, 0, 0, 0))
    alpha = card.split()[3]
    shade = Image.new("RGBA", card.size, (0, 0, 0, opacity))
    shadow.paste(shade, (pad + offset[0], pad + offset[1]), alpha)
    return shadow.filter(ImageFilter.GaussianBlur(blur))


def background(width: int, height: int) -> Image.Image:
    base = Image.new("RGBA", (width, height), "#081120")
    top = (7, 13, 26)
    bottom = (15, 30, 56)
    grad = Image.new("RGBA", (width, height))
    gd = ImageDraw.Draw(grad)
    for y in range(height):
        t = y / max(1, height - 1)
        gd.line(
            [(0, y), (width, y)],
            fill=tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3)) + (255,),
        )
    base.alpha_composite(grad)
    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(glow)
    draw.ellipse((int(width * 0.52), int(-height * 0.25), int(width * 1.05), int(height * 0.85)), fill=(20, 184, 166, 55))
    draw.ellipse((int(width * 0.68), int(height * 0.25), int(width * 1.1), int(height * 1.15)), fill=(59, 130, 246, 70))
    draw.ellipse((int(-width * 0.15), int(height * 0.55), int(width * 0.35), int(height * 1.3)), fill=(37, 99, 235, 40))
    base.alpha_composite(glow.filter(ImageFilter.GaussianBlur(110)))
    dots = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    dd = ImageDraw.Draw(dots)
    for x in range(24, width, 30):
        for y in range(24, height, 30):
            dd.point((x, y), fill=(148, 163, 184, 42))
    base.alpha_composite(dots)
    return base


def _pill(out: Image.Image, xy, text, fnt, *, pad_x, pad_y, fill, ink, outline=None, radius=None, left_pad=None):
    draw = ImageDraw.Draw(out)
    box = draw.textbbox((0, 0), text, font=fnt)
    left_pad = pad_x if left_pad is None else left_pad
    w = box[2] - box[0] + left_pad + pad_x
    h = box[3] - box[1] + pad_y * 2 + 2
    radius = h // 2 if radius is None else radius
    layer = Image.new("RGBA", out.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    ld.rounded_rectangle(
        (xy[0], xy[1], xy[0] + w, xy[1] + h),
        radius=radius,
        fill=fill,
        outline=outline,
        width=2 if outline else 0,
    )
    out.alpha_composite(layer)
    ImageDraw.Draw(out).text((xy[0] + left_pad, xy[1] + pad_y - box[1] + 1), text, font=fnt, fill=ink)
    return w, h


def compose(width: int, height: int, *, scale: float, out: Path) -> None:
    canvas = background(width, height)

    home = Image.open(SCREENSHOTS / "screenshot-home.png").convert("RGB").crop((400, 180, 2160, 1700))
    result = Image.open(SCREENSHOTS / "screenshot-result.png").convert("RGB").crop((400, 190, 2170, 1120))

    home_w = int(700 * scale)
    home = home.resize((home_w, int(home.height * home_w / home.width)), Image.LANCZOS)
    result_w = int(545 * scale)
    result = result.resize((result_w, int(result.height * result_w / result.width)), Image.LANCZOS)
    home_card = rounded_card(home, int(18 * scale))
    result_card = rounded_card(result, int(16 * scale))

    hx = width - home_card.width - int(46 * scale)
    hy = int(52 * scale)
    shadow = drop_shadow(home_card, blur=int(26 * scale), offset=(0, int(16 * scale)), opacity=150)
    canvas.alpha_composite(
        shadow,
        (hx - shadow.width // 2 + home_card.width // 2, hy - shadow.height // 2 + home_card.height // 2),
    )
    canvas.alpha_composite(home_card, (hx, hy))

    rx = hx - int(160 * scale)
    ry = min(hy + home_card.height - int(205 * scale), height - result_card.height - int(26 * scale))
    shadow2 = drop_shadow(result_card, blur=int(24 * scale), offset=(0, int(18 * scale)), opacity=170)
    canvas.alpha_composite(
        shadow2,
        (rx - shadow2.width // 2 + result_card.width // 2, ry - shadow2.height // 2 + result_card.height // 2),
    )
    canvas.alpha_composite(result_card, (rx, ry))

    x0 = int(64 * scale)
    top = int(64 * scale)
    f_pill = font(int(13 * scale), "Bold")
    _pw, ph = _pill(
        canvas,
        (x0, top),
        "OPEN SOURCE  ·  MIT  ·  LOCAL-FIRST",
        f_pill,
        pad_x=int(14 * scale),
        pad_y=int(7 * scale),
        fill=(15, 46, 58, 230),
        ink="#5eead4",
        outline=(45, 212, 191, 130),
    )
    top += ph + int(28 * scale)
    draw = ImageDraw.Draw(canvas)

    f_title = font(int(66 * scale), "ExtraBold")
    draw.text((x0, top), "Fake News", font=f_title, fill="#ffffff")
    draw.text((x0, top + int(74 * scale)), "Detection", font=f_title, fill="#ffffff")
    draw.text((x0, top + int(148 * scale)), "System", font=f_title, fill="#5eead4")
    top += int(236 * scale)

    f_sub = font(int(21 * scale), "Regular")
    for index, line in enumerate(
        (
            "Evidence-first verification for articles,",
            "images, audio and video — with measured",
            "error rates and a tamper-evident audit trail.",
        )
    ):
        draw.text((x0, top + index * int(31 * scale)), line, font=f_sub, fill="#cbd5e1")
    top += int(110 * scale)

    f_chip = font(int(14 * scale), "Medium")
    chips = ["Claim evidence", "Satire gate", "AI-media forensics", "Audit trail"]
    cx, cy = x0, top
    for chip in chips:
        box = draw.textbbox((0, 0), chip, font=f_chip)
        cw = box[2] - box[0] + int(48 * scale)
        if cx + cw > x0 + int(590 * scale):
            cx = x0
            cy += int(40 * scale)
        cw_actual, ch_actual = _pill(
            canvas,
            (cx, cy),
            chip,
            f_chip,
            pad_x=int(13 * scale),
            pad_y=int(6 * scale),
            fill=(15, 27, 46, 205),
            ink="#e2e8f0",
            outline=(71, 85, 105, 190),
            radius=int(9 * scale),
            left_pad=int(27 * scale),
        )
        draw = ImageDraw.Draw(canvas)
        dot_y = cy + ch_actual // 2
        draw.ellipse(
            (cx + int(11 * scale), dot_y - int(3 * scale), cx + int(17 * scale), dot_y + int(3 * scale)),
            fill="#34d399",
        )
        cx += cw_actual + int(10 * scale)
    top = cy + int(54 * scale)

    f_small = font(int(14 * scale), "Medium")
    draw.text((x0, top), "Python 3.11+  ·  CLI  ·  REST API  ·  Docker  ·  pip", font=f_small, fill="#94a3b8")
    top += int(28 * scale)
    draw.text((x0, top), "36/50 on the 50-item benchmark — every miss published.", font=f_small, fill="#64748b")

    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out, "PNG", optimize=True)
    print("wrote", out.relative_to(ROOT) if out.is_relative_to(ROOT) else out, canvas.size)


def main() -> int:
    compose(1600, 760, scale=1.0, out=OUTPUT / "hero.png")
    compose(1280, 640, scale=0.82, out=OUTPUT / "social-preview.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
