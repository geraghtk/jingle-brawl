# Site icons from the small logo mark (web/public/ydmark.png, transparent): favicons, the iOS home-screen
# icon, the manifest's 192 / 512 and a maskable 512. Run: python tools/art/icons.py
# iOS shows no transparency, so every icon sits on the page background (--bg in web/src/ui/frost.css).
import re
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BG = re.search(r'--bg:\s*(#[0-9a-fA-F]{6})', (ROOT / 'web/src/ui/frost.css').read_text(encoding='utf8')).group(1)
bg = tuple(int(BG[i:i + 2], 16) for i in (1, 3, 5))
mark = Image.open(ROOT / 'web/public/ydmark.png').convert('RGBA')
mark = mark.crop(mark.getbbox())              # the tag itself, no empty margin
OUT = ROOT / 'web/public/icons'
OUT.mkdir(exist_ok=True)


# the gift box and elf without the tag: at 32 px the whole wide mark is a smudge, the box is not
box = mark.crop((0, 0, 512 - 31, mark.height))


def icon(size, fill, transparent=False, art=None):
    """The art (the whole mark by default) scaled to `fill` of the square (its longer side), centred."""
    mark_ = art or mark
    canvas = Image.new('RGBA', (size, size), (0, 0, 0, 0) if transparent else bg + (255,))
    w, h = mark_.size
    k = size * fill / max(w, h)
    m = mark_.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)
    canvas.alpha_composite(m, ((size - m.width) // 2, (size - m.height) // 2))
    return canvas


def save(name, im, rgba=True):
    im = im if rgba else im.convert('RGB')
    im.save(OUT / name, optimize=True)
    print(name, (OUT / name).stat().st_size, 'bytes')


# small sizes: the mark fills the square (transparent, so it sits on any tab colour)
save('favicon-16.png', icon(16, 1.0, True, box))
save('favicon-32.png', icon(32, 1.0, True, box))
save('apple-touch-icon.png', icon(180, 0.84, art=box), rgba=False)
save('icon-192.png', icon(192, 0.88))
save('icon-512.png', icon(512, 0.88))
# maskable: everything inside the central 80% circle (diameter 0.8; the mark's corner is the far point)
w, h = mark.size
fill = 0.8 / ((w * w + h * h) ** 0.5 / max(w, h))
save('icon-512-maskable.png', icon(512, fill), rgba=False)
