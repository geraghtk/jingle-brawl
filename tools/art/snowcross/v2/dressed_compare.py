"""The reference sheet on top, the model's renders (dressed_review.py) below at a similar size.

  python -I tools/art/snowcross/v2/dressed_compare.py SHEET RENDER_DIR OUT.png [front,side,back]
(needs Pillow: the ComfyUI venv's Python has it)
"""
import os
import sys

from PIL import Image, ImageDraw

sheet, rdir, out = sys.argv[1:4]
views = (sys.argv[4] if len(sys.argv) > 4 else 'front,side,back').split(',')
top = Image.open(sheet).convert('RGB')
W = 1536
top = top.resize((W, round(top.height * W / top.width)), Image.LANCZOS)
cell = W // len(views)
canvas = Image.new('RGB', (W, top.height + cell + 4), (255, 255, 255))
canvas.paste(top, (0, 0))
d = ImageDraw.Draw(canvas)
for i, v in enumerate(views):
    im = Image.open(os.path.join(rdir, v + '.png')).convert('RGB').resize((cell, cell), Image.LANCZOS)
    canvas.paste(im, (i * cell, top.height + 4))
    d.text((i * cell + 10, top.height + 10), v, fill=(40, 40, 40))
canvas.save(out)
print('WROTE', out)
