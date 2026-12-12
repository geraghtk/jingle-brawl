"""Contact sheets for the wardrobe review (Pillow: the ComfyUI venv's Python has it).

  python -I tools/art/snowcross/v2/montage.py OUT.png --cols 4 --cell 320 [--title TEXT] IMG [IMG ...]
      a grid of images, each labelled with its file name (an IMG written NAME=PATH is labelled NAME)
  python -I tools/art/snowcross/v2/montage.py OUT.png --pairs REFDIR RENDERDIR piece1,piece2,...
      pieces.png: for each piece its reference sheet (REFDIR/<piece>.png) beside its renders
      (RENDERDIR/<piece>_alone.png, <piece>_alone_side.png), one row a piece
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

args = sys.argv[1:]
out = args.pop(0)


def opt(name, default=None):
    if name in args:
        i = args.index(name)
        v = args[i + 1]
        del args[i:i + 2]
        return v
    return default


try:
    FONT = ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf', 18)
    BIG = ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf', 26)
except Exception:
    FONT = BIG = ImageFont.load_default()

title = opt('--title')
pairs = opt('--pairs')
if pairs:
    refdir = pairs
    rdir = args.pop(0)
    names = args.pop(0).split(',')
    RH = 300
    rows = []
    for n in names:
        ref = Image.open(os.path.join(refdir, n + '.png')).convert('RGB')
        ref = ref.resize((RH * 2, RH), Image.LANCZOS)
        cells = [ref]
        for v in ('alone', 'alone_side'):
            p = os.path.join(rdir, '%s_%s.png' % (n, v))
            if os.path.exists(p):
                cells.append(Image.open(p).convert('RGB').resize((RH, RH), Image.LANCZOS))
        rows.append((n, cells))
    W = max(sum(c.width for c in cells) + 8 * len(cells) for _, cells in rows)
    H = len(rows) * (RH + 34) + (40 if title else 0)
    im = Image.new('RGB', (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    y = 0
    if title:
        d.text((10, 6), title, fill=(30, 30, 30), font=BIG)
        y = 40
    for n, cells in rows:
        d.text((10, y + 6), n + '   (reference  |  model)', fill=(30, 30, 30), font=FONT)
        x = 0
        for c in cells:
            im.paste(c, (x, y + 30))
            x += c.width + 8
        y += RH + 34
    im.save(out)
    print('WROTE', out, im.size)
    sys.exit(0)

cols = int(opt('--cols', 4))
cell = int(opt('--cell', 320))
items = []
for a in args:
    if '=' in a and not os.path.exists(a):
        lab, p = a.split('=', 1)
    else:
        lab, p = os.path.splitext(os.path.basename(a))[0], a
    items.append((lab, p))
rows_n = (len(items) + cols - 1) // cols
top = 40 if title else 0
im = Image.new('RGB', (cols * cell, top + rows_n * (cell + 26)), (255, 255, 255))
d = ImageDraw.Draw(im)
if title:
    d.text((10, 6), title, fill=(30, 30, 30), font=BIG)
for k, (lab, p) in enumerate(items):
    x, y = (k % cols) * cell, top + (k // cols) * (cell + 26)
    if os.path.exists(p):
        im.paste(Image.open(p).convert('RGB').resize((cell, cell), Image.LANCZOS), (x, y + 26))
    d.text((x + 6, y + 4), lab, fill=(30, 30, 30), font=FONT)
im.save(out)
print('WROTE', out, im.size)
