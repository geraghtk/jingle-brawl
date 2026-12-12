"""The reference sheet on top, the model's front, side and back renders under it at the same size.

Run with Pillow (the ComfyUI venv has it):
  python -I tools/art/mecha/compare.py <ref.png> <shots dir> <out.png>
"""
import os
import sys

from PIL import Image

ref_path, shots, out = sys.argv[1:4]
ref = Image.open(ref_path).convert('RGB')
W, H = ref.size
row = Image.new('RGB', (W, H), (222, 223, 226))
names = ('front', 'side', 'back')
cell = W // len(names)
for k, n in enumerate(names):
    im = Image.open(os.path.join(shots, n + '.png')).convert('RGB')
    im = im.resize((round(im.width * H / im.height), H))
    row.paste(im, (k * cell + (cell - im.width) // 2, 0))
sheet = Image.new('RGB', (W, H * 2), (255, 255, 255))
sheet.paste(ref, (0, 0))
sheet.paste(row, (0, H))
sheet.save(out)
print('WROTE', out)
