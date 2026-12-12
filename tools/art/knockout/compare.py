"""compare.png for the nutcracker: the reference sheet on top, the side, front and back renders below at its scale.

  <ComfyUI python> -I tools/art/knockout/compare.py <ref.png> <shots dir>
"""
import os
import sys

from PIL import Image

ref = Image.open(sys.argv[1]).convert('RGB')
d = sys.argv[2]
W, H = ref.size
out = Image.new('RGB', (W, H * 2), (255, 255, 255))
out.paste(ref, (0, 0))
for i, tag in enumerate(('side', 'front', 'back')):
    im = Image.open(os.path.join(d, tag + '.png')).convert('RGB').resize((W // 3, H))
    out.paste(im, (i * (W // 3), H))
out.save(os.path.join(d, 'compare.png'))
print('WROTE', os.path.join(d, 'compare.png'))
