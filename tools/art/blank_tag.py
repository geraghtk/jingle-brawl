# The logo with its gift tag left blank (ydmark.png), for the small spots where the word YuleDuel sits beside it:
# python tools/art/blank_tag.py web/public/ydlogo3.png web/public/ydmark.png  (paints the tag card over its red and green letters)
import sys
import numpy as np
from PIL import Image, ImageFilter

src, out = sys.argv[1], sys.argv[2]
im = np.array(Image.open(src).convert('RGBA')).astype(float)
H, W = im.shape[:2]
r, g, b = im[..., 0], im[..., 1], im[..., 2]
x0, x1, y0, y1 = 575, 785, 240, 432
box = np.zeros((H, W), bool); box[y0:y1, x0:x1] = True
a = im[..., 3]
ink = box & (a > 200) & (((r > 150) & (g < 110) & (b < 110)) | (g > r + 30))
# grow the mask a little (anti-aliased edges)
m = Image.fromarray((ink * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(7))
mask = np.array(m) > 0
mask &= box & (a > 200) & ~((r < 150) & (g < 120) & (np.abs(r - g) < 45) & (r > 70))
cream = box & ~mask & (np.minimum(r, g) >= 200)
fill = im.copy()
# fill each masked pixel from the nearest cream pixels left and right on its row, and above and below in its column
for y in range(y0, y1):
    for x in np.where(mask[y])[0]:
        vals, wts = [], []
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            k, xx, yy = 1, x + dx, y + dy
            while y0 <= yy < y1 and x0 <= xx < x1 and not cream[yy, xx]:
                k += 1; xx += dx; yy += dy
            if y0 <= yy < y1 and x0 <= xx < x1:
                vals.append(im[yy, xx]); wts.append(1.0 / k)
        if vals:
            fill[y, x] = np.average(np.array(vals), axis=0, weights=np.array(wts))
res = Image.fromarray(fill.clip(0, 255).astype(np.uint8))
# soften only the filled area
soft = res.filter(ImageFilter.GaussianBlur(3))
mimg = Image.fromarray((mask * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2))
res = Image.composite(soft, res, mimg)
res.save(out)
print('masked', int(mask.sum()))
