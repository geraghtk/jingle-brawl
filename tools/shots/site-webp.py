# The landing page uses tv-reveal, phone-bid, wheel-rim and game-ringtoss, and the hero's three games (JOBS below:
# hero-tv-* and hero-phone-*, whole frames, from site-shots.mjs --only lab). It no longer shows
# tv-wheel, tv-ringtoss, tv-knockout or tv-mecha (its game cards are sticker tiles): do not add those to web/public/site.
"""The landing page's pictures: crops and shrinks the PNGs tools/shots/site-shots.mjs made into
web/public/site/*.webp.
    python tools/shots/site-webp.py <rawDir>
    python tools/shots/site-webp.py --art     (the logo, the mark and two game pictures, small, as WebP)
TV pictures 1280 wide, the phone at 2x of 390 x 844. Prints each file's size."""
import os
import sys

from PIL import Image

RAW = sys.argv[1] if len(sys.argv) > 1 else 'site-raw'
ART = RAW == '--art'
OUT = os.path.join(os.path.dirname(__file__), '..', '..', 'web', 'public', 'site')
os.makedirs(OUT, exist_ok=True)

LAB = (18, 55, 1902, 1063)  # a Game Lab game on the TV, without the strip above its frame
JOBS = [
    # (source, out, crop or None, width)
    ('tv-reveal.png', 'tv-reveal.webp', None, 1280),
    ('phone-bid.png', 'phone-bid.webp', None, 780),
    ('north_pole_snowboard_cross-tv-12.png', 'hero-tv-snowcross.webp', None, 1280),
    ('north_pole_snowboard_cross-phone-12.png', 'hero-phone-snowcross.webp', None, 780),
    ('mecha_santa-tv-6.png', 'hero-tv-mecha.webp', None, 1280),
    ('mecha_santa-phone-6.png', 'hero-phone-mecha.webp', None, 780),
    ('elf_tower_wars-tv-50.png', 'hero-tv-towers.webp', None, 1280),
    ('elf_tower_wars-phone-50.png', 'hero-phone-towers.webp', None, 780),
    ('reindeer_ring_toss-tv-16.png', 'tv-ringtoss.webp', LAB, 1280),
    ('wheel-5.png', 'tv-wheel.webp', None, 1280),   # the duel wheel landed on the host's own list (site-shots.mjs main)
    ('nutcracker_knockout-tv-12.png', 'tv-knockout.webp', LAB, 1280),
]



def shots():
    for src, dst, crop, width in JOBS:
        if not os.path.exists(os.path.join(RAW, src)):
            continue
        im = Image.open(os.path.join(RAW, src)).convert('RGB')
        if crop:
            im = im.crop(crop)
        if im.width != width:
            im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        path = os.path.join(OUT, dst)
        im.save(path, 'WEBP', quality=80, method=6)
        print(f'{dst}: {im.width}x{im.height}, {os.path.getsize(path) // 1024} KB')


def mecha_bands():
    """Mecha Santa at card size: the shared screen splits into a strip per team, and at full frame each Santa is
    a few pixels tall. So: each strip cut close round its Santa (the same 720 px of course), stacked as the
    screen stacks them, with the screen's own pink and green rule between. 960 x 540."""
    src = os.path.join(RAW, 'mecha_santa-tv-14.png')
    if not os.path.exists(src):
        return
    im = Image.open(src).convert('RGB')
    x0, x1 = 520, 1240
    top, bottom = im.crop((x0, 408, x1, 608)), im.crop((x0, 728, x1, 928))
    out = Image.new('RGB', (x1 - x0, 405), (255, 51, 102))
    out.paste(top, (0, 0))
    out.paste(Image.new('RGB', (x1 - x0, 2), (24, 184, 138)), (0, 202))
    out.paste(bottom, (0, 205))
    out = out.resize((960, 540), Image.LANCZOS)
    path = os.path.join(OUT, 'tv-mecha.webp')
    out.save(path, 'WEBP', quality=82, method=6)
    print(f'tv-mecha.webp: {out.width}x{out.height}, {os.path.getsize(path) // 1024} KB')


def art():
    """The landing page's small copies of big pictures it shows small: the logo (ydlogo3.png, 540 KB) and the mark
    (ydmark.png), and a game picture the line-up shows at 144 px.  python tools/shots/site-webp.py --art"""
    pub = os.path.join(os.path.dirname(__file__), '..', '..', 'web', 'public')
    for src, dst, width in [('ydlogo3.png', 'logo.webp', 420), ('ydmark.png', 'mark.webp', 240),
                            ('art/ringtoss/reindeer.webp', 'game-ringtoss.webp', 400),
                            ('art/wheel/rim.webp', 'wheel-rim.webp', 480)]:
        im = Image.open(os.path.join(pub, src)).convert('RGBA')
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        path = os.path.join(OUT, dst)
        im.save(path, 'WEBP', quality=86, method=6)
        print(f'{dst}: {im.width}x{im.height}, {os.path.getsize(path) // 1024} KB')


if __name__ == '__main__':
    if ART:
        art()
    else:
        shots()
        mecha_bands()
