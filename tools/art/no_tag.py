# The small logo mark (web/public/ydmark.png): the elephant in its gift box with no tag and no bow, for the
# spots where the word YuleDuel sits beside it (the top bars, the footers, the tab icons). Made from the full logo:
#   python tools/art/no_tag.py web/public/ydlogo3.png web/public/ydmark.png
# The cuts are measured on the full logo (841 x 551): the tag and its bow are everything right of the box's
# right edge and of the elephant's ear that is not the elephant itself. Needs numpy, scipy and Pillow.
import sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

src, out = sys.argv[1], sys.argv[2]
a = np.asarray(Image.open(src).convert('RGBA')).copy().astype(int)
H, W = a.shape[:2]
assert (W, H) == (841, 551), 'the cuts below are measured on the 841 x 551 logo'
r, g, b = a[..., 0], a[..., 1], a[..., 2]
yy, xx = np.mgrid[0:H, 0:W]
edge = 448 + (400 - yy) * 0.225                     # the box's right edge, a line through its outline
grey = (abs(r - g) < 28) & (abs(g - b) < 40)        # the elephant: white, blue-grey and its black line
tan = (r > g + 12) & (g > b + 12) & ~((r > 150) & (g < 90))   # the tag's card and its brown line (not the box's red)
kill = (yy >= 296) & (xx > edge + 2)                # nothing of the box lies right of its own edge
kill |= (yy < 296) & (xx > 455) & ~grey             # above the box's rim, only the elephant stays
kill |= (yy < 300) & (yy > 262) & (xx > 460)        # where the ribbon ran down to the tag's hole
kill |= (yy <= 262) & (yy > 205) & (xx > 492)       # the bow's line under the ear
kill |= (yy > 286) & (yy < 372) & (xx > 450) & tan  # the sliver of card left against the box's corner
a[kill, 3] = 0
lab, n = ndi.label(a[..., 3] > 30)                  # what is left of the bow floats free: keep the one big piece
sizes = ndi.sum(a[..., 3] > 30, lab, range(1, n + 1))
a[lab != 1 + int(np.argmax(sizes)), 3] = 0
im = Image.fromarray(a.astype(np.uint8), 'RGBA')
x0, y0, x1, y1 = im.getbbox()
im = im.crop((x0 - 6, y0 - 6, x1 + 6, y1 + 6))
im.save(out, optimize=True)
print(out, im.size)
