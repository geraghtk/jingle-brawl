"""compare.png: the reference sheet on top, the model's front, side and back renders below at a like size.

  <ComfyUI venv python> -I compare.py <sheet.png> <shots dir> <out.png> [more render names, e.g. chase face]

The renders (review.py) have a transparent ground; each is cropped to the model, all three at one scale, and set on
the sheet's grey.
"""
import sys

from PIL import Image, ImageDraw

sheet_p, shots, out = sys.argv[1:4]
sheet = Image.open(sheet_p).convert('RGB')
W, H = sheet.size
names = ('front', 'side', 'back') + tuple(sys.argv[4:])
ims = [Image.open('%s/%s.png' % (shots, n)).convert('RGBA') for n in names]
boxes = [im.getchannel('A').point(lambda a: 255 if a > 8 else 0).getbbox() for im in ims]
tallest = max(b[3] - b[1] for b in boxes[:3])        # (the three views share one scale; extra panels fit their cell)
k = (H * 0.86) / tallest
cell = W // len(names)
bg = sheet.getpixel((6, 6))
row = Image.new('RGB', (W, H), bg)
for i, (im, b) in enumerate(zip(ims, boxes)):
    c = im.crop(b)
    kk = k if i < 3 else (H * 0.86) / c.height
    c = c.resize((max(1, int(c.width * kk)), max(1, int(c.height * kk))), Image.LANCZOS)
    if c.width > cell - 10:
        s = (cell - 10) / c.width
        c = c.resize((int(c.width * s), int(c.height * s)), Image.LANCZOS)
    x = i * cell + (cell - c.width) // 2
    y = int(H * 0.93) - c.height
    row.paste(c, (x, y), c)
    ImageDraw.Draw(row).text((i * cell + 12, 10), names[i], fill=(90, 90, 90))
img = Image.new('RGB', (W, H * 2), bg)
img.paste(sheet, (0, 0))
img.paste(row, (0, H))
img.save(out)
print('WROTE', out)
