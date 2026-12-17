"""Draws the site's koala icon as SVG, PNG (several sizes) and ICO."""
from pathlib import Path

from PIL import Image, ImageDraw

IMG = Path(__file__).resolve().parent.parent / "images"

BG, EAR, EAR_IN, HEAD, EYE, NOSE, SHINE = "#dfe9e2", "#8b948f", "#f3eee5", "#a7b0aa", "#2f3532", "#3b413d", "#ffffff"

# Shapes in a 64 x 64 box: (kind, cx, cy, rx, ry, colour)
SHAPES = [
    ("e", 15, 22, 12.5, 12.5, EAR), ("e", 49, 22, 12.5, 12.5, EAR),
    ("e", 15, 22, 7, 7, EAR_IN), ("e", 49, 22, 7, 7, EAR_IN),
    ("e", 32, 37, 19.5, 17.5, HEAD),
    ("e", 23.5, 33.5, 2.6, 2.8, EYE), ("e", 40.5, 33.5, 2.6, 2.8, EYE),
    ("e", 24.3, 32.6, 0.8, 0.8, SHINE), ("e", 41.3, 32.6, 0.8, 0.8, SHINE),
    ("e", 32, 42, 6, 7.5, NOSE),
    ("e", 30.2, 38.8, 1.6, 2.2, "#5a615c"),
]

svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">',
       f'<rect width="64" height="64" rx="14" fill="{BG}"/>']
svg += [f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="{c}"/>' for _, cx, cy, rx, ry, c in SHAPES]
svg.append("</svg>")
(IMG / "favicon.svg").write_text("\n".join(svg) + "\n")


def render(size):
    s = 16  # supersample
    big = size * s
    k = big / 64
    im = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, big - 1, big - 1], radius=14 * k, fill=BG)
    for _, cx, cy, rx, ry, c in SHAPES:
        d.ellipse([(cx - rx) * k, (cy - ry) * k, (cx + rx) * k, (cy + ry) * k], fill=c)
    return im.resize((size, size), Image.LANCZOS)


for size, name in [(32, "favicon-32x32.png"), (192, "favicon-192x192.png"), (512, "favicon-512x512.png"),
                   (180, "apple-touch-icon-180x180.png")]:
    render(size).save(IMG / name)
render(256).save(IMG / "favicon.ico", sizes=[(16, 16), (32, 32), (48, 48), (64, 64)])
print("icons written to", IMG)
