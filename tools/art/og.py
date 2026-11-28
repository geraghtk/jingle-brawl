"""The link-preview picture (web/public/og.png, 1200 x 630), made from the landing page's hero: the full logo and
the tagline on the left (its three phrases in pink, as the app sets them), and on the right a real shared-screen
picture in an ink frame over the duel's red and green corners, with the halftone and the two Bungee corner labels.
    python tools/art/og.py
Reads web/public/ydlogo3.png, web/public/site/tv-reveal.webp (tools/shots/site-shots.mjs + site-webp.py) and the
self-hosted Space Grotesk and Bungee (PIL's FreeType reads the woff2). Keep it under 300 KB."""
import os

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
PUB = os.path.join(ROOT, 'web', 'public')
FONTS = os.path.join(PUB, 'fonts', 'v1')
W, H = 1200, 630
BG, INK, INK2, PINK, GREEN = (236, 238, 242), (13, 16, 24), (42, 47, 60), (255, 51, 102), (24, 184, 138)
PINK_TEXT = (232, 23, 79)


def grotesk(size, weight):
    f = ImageFont.truetype(os.path.join(FONTS, 'space-grotesk-latin-wght-normal.woff2'), size)
    f.set_variation_by_axes([weight])
    return f


def bungee(size):
    for name in os.listdir(FONTS):
        if name.startswith('bungee'):
            return ImageFont.truetype(os.path.join(FONTS, name), size)
    return grotesk(size, 700)


def rounded(im, r):
    mask = Image.new('L', im.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, im.width - 1, im.height - 1), r, fill=255)
    out = Image.new('RGBA', im.size, (0, 0, 0, 0))
    out.paste(im, (0, 0), mask)
    return out


def sticker(canvas, text, xy, angle, size=14):
    """An ink pill with white Bungee text, tilted, as the duel's corner labels."""
    f = bungee(size)
    tw = int(f.getlength(text))
    pill = Image.new('RGBA', (tw + 40, size + 26), (0, 0, 0, 0))
    ImageDraw.Draw(pill).rounded_rectangle((0, 0, pill.width - 1, pill.height - 1), pill.height // 2, fill=INK)
    ImageDraw.Draw(pill).text((20, 11), text, font=f, fill=(255, 255, 255))
    pill = pill.rotate(angle, resample=Image.BICUBIC, expand=True)
    canvas.alpha_composite(pill, xy)


canvas = Image.new('RGBA', (W, H), BG + (255,))

# the stage on the right: the duel's corners, a halftone, the shared screen in an ink frame
sx, sy, sw, sh = 560, 70, 610, 470
stage = Image.new('RGBA', (sw, sh), PINK + (255,))
sd = ImageDraw.Draw(stage)
sd.polygon([(sw * 0.56, 0), (sw, 0), (sw, sh), (sw * 0.44, sh)], fill=GREEN)
dots = Image.new('RGBA', (sw, sh), (0, 0, 0, 0))
dd = ImageDraw.Draw(dots)
for y in range(6, sh, 13):
    for x in range(6, sw, 13):
        dd.ellipse((x - 1.6, y - 1.6, x + 1.6, y + 1.6), fill=(255, 255, 255, 56))
stage.alpha_composite(dots)
canvas.alpha_composite(rounded(stage, 34), (sx, sy))
sticker(canvas, 'RED CORNER', (sx + 20, sy + 16), 3)
sticker(canvas, 'GREEN CORNER', (sx + sw - 178, sy + 16), -3)

tv_w = 560
screen = Image.open(os.path.join(PUB, 'site', 'tv-reveal.webp')).convert('RGB')
screen = screen.resize((tv_w - 20, round((tv_w - 20) * screen.height / screen.width)), Image.LANCZOS)
bezel = rounded(Image.new('RGB', (tv_w, screen.height + 20), INK), 18)
bezel.alpha_composite(rounded(screen.convert('RGBA'), 9), (10, 10))
tx, ty = sx + 22, sy + 92
shadow = Image.new('RGBA', (W, H), (0, 0, 0, 0))
ImageDraw.Draw(shadow).rounded_rectangle((tx + 8, ty + 22, tx + tv_w - 8, ty + bezel.height + 18), 22, fill=(13, 16, 24, 90))
canvas.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(18)))
canvas.alpha_composite(bezel, (tx, ty))

# the logo and the tagline on the left
logo = Image.open(os.path.join(PUB, 'ydlogo3.png')).convert('RGBA')
lw = 360
logo = logo.resize((lw, round(lw * logo.height / logo.width)), Image.LANCZOS)
canvas.alpha_composite(logo, (34, 40))
d = ImageDraw.Draw(canvas)
f = grotesk(46, 700)
lines = [[('A game of ', INK), ('high', PINK_TEXT)], [('stakes', PINK_TEXT), (', ', INK), ('low blows', PINK_TEXT), (',', INK)],
         [('and ', INK), ('questionable', PINK_TEXT)], [('gifts', PINK_TEXT), ('.', INK)]]
y = 40 + logo.height + 18
for parts in lines:
    x = 52
    for text, col in parts:
        d.text((x, y), text, font=f, fill=col)
        x += f.getlength(text)
    y += 54
d.text((54, y + 16), 'The party game for your gift exchange.', font=grotesk(23, 500), fill=INK2)

out = os.path.join(PUB, 'og.png')
canvas.convert('RGB').save(out, 'PNG', optimize=True)
print(out, os.path.getsize(out) // 1024, 'KB')
