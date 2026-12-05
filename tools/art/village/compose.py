# The village map of Elf Tower Wars (one field) and its sprites, composed from the painted pieces in pieces/.
#   python tools/art/village/compose.py                 -> web/public/art/village: map.webp, the towers, the toys
#   python tools/art/village/compose.py --mock out.png  -> one picture of a game in progress (towers, elves, toys, top bar)
# The street is drawn here along the same corners as CLASH in web/src/core/minigames/towerproto/view.ts, and the
# tower spots this prints ("posts", in map units) are CLASH_POSTS there: change one and the other must follow.
# Needs numpy, scipy, Pillow (the ComfyUI venv has them). See README.md beside this file.
import sys, math, random, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
MOCK = sys.argv[sys.argv.index('--mock') + 1] if '--mock' in sys.argv else None
STREET = int(sys.argv[sys.argv.index('--street') + 1]) if '--street' in sys.argv else 0      # 0: the first map, laid out by hand; 1, 2, ...: a generated street (streets.py)
MAPNAME = f'map-{STREET}' if STREET else 'map'
sys.path.insert(0, HERE)
import streets as ST
EXPORT = None if MOCK else os.path.join(ROOT, 'web', 'public', 'art', 'village')
import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw, ImageFilter, ImageFont
W, H, S = 1920, 1080, 2
K = 0.8                                          # zoomed out: everything on the map this much smaller, the map itself as big
random.seed(21)
RED, GREEN, INK = (255, 51, 102), (24, 184, 138), (29, 42, 58)
# The play area is W x H (what a 16:9 screen shows). The village is painted BX and BY further on every side, so a
# screen of another shape shows more village instead of bars. Every coordinate below is in play-area pixels.
BX, BY = 384, 216; CW, CH = W + 2 * BX, H + 2 * BY
P = lambda x, y: ((x + BX) * S, (y + BY) * S)

# ---- the path: red tree (bottom left) to green tree (top right); the second half is the first turned half a turn
M = 1200                                       # the map sits below the panels: it turns about (960, 600)
half = [(150, 870), (480, 870), (480, 400), (800, 400), (800, 600), (960, 600)]
pts = half + [(W - x, M - y) for x, y in reversed(half)][1:]
def chaikin(p, n=3):
    for _ in range(n):
        q = [p[0]]
        for a, b in zip(p, p[1:]): q += [(a[0] * .75 + b[0] * .25, a[1] * .75 + b[1] * .25), (a[0] * .25 + b[0] * .75, a[1] * .25 + b[1] * .75)]
        p = q + [p[-1]]
    return p
line = chaikin(pts)
FORKS = []; alts = []; LANES = [0] * 8
if STREET:
    st_ = ST.street(STREET); half = [tuple(q) for q in st_['half']]; pts = ST.whole(half)
    line, FORKS = ST.rounded(half, st_['fork']); alts = [f['alt'] for f in FORKS]; LANES = ST.lanes(FORKS)
seg = [math.dist(a, b) for a, b in zip(line, line[1:])]; total = sum(seg)
def at(t):
    want = t * total
    for (a, b), L in zip(zip(line, line[1:]), seg):
        if want <= L: f = want / L; return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f), ((b[0] - a[0]) / L, (b[1] - a[1]) / L)
        want -= L
    return line[-1], (1, 0)
def road_gap(x, y):
    best = 1e9
    for (ax, ay), (bx, by) in [s_ for l_ in [line] + alts for s_ in zip(l_, l_[1:])]:
        vx, vy = bx - ax, by - ay; L2 = vx * vx + vy * vy or 1; f = max(0, min(1, ((x - ax) * vx + (y - ay) * vy) / L2))
        best = min(best, math.hypot(x - ax - vx * f, y - ay - vy * f))
    return best
ROAD = 145                                     # the street's width (times K: 116 px, 11.6 of the map's units), room for two toys to pass
HALF = ROAD * 0.8 / 2
plaza = [(pts[0], 112), (pts[-1], 112), ((960, 600), 100)]

# ---- the ground: a painted field of snow, washed faintly with each team's colour on its own side
def layer(): return Image.new('RGBA', (CW * S, CH * S), (0, 0, 0, 0))
paint = Image.open(f'{HERE}/ground.png').convert('RGB').resize((CW * S, CH * S), Image.LANCZOS).filter(ImageFilter.GaussianBlur(2))
bg = Image.blend(Image.new('RGB', (CW * S, CH * S), (233, 241, 249)), paint, 0.62).convert('RGBA')
wash = layer(); wd = ImageDraw.Draw(wash)
wd.rectangle((0, 0, CW * S * .44, CH * S), fill=RED + (16,)); wd.rectangle((CW * S * .56, 0, CW * S, CH * S), fill=GREEN + (16,))
bg = Image.alpha_composite(bg, wash.filter(ImageFilter.GaussianBlur(120)))
dr = ImageDraw.Draw(bg, 'RGBA')
OUT = (104, 124, 152, 255)                      # the ground's own outline: a soft blue-grey, lighter than the pieces' ink
def stroke(dr, points, width, fill, dx=0, dy=0):
    width *= K
    p = [((x + dx + BX) * S, (y + dy + BY) * S) for x, y in points]; r = width * S / 2
    dr.line(p, fill=fill, width=int(width * S), joint='curve')
    for x, y in (p[0], p[-1]): dr.ellipse((x - r, y - r, x + r, y + r), fill=fill)
def road_shape(dr, width, fill, dx=0, dy=0, grow=0):
    for l_ in [line] + alts: stroke(dr, l_, width, fill, dx, dy)
    for (x, y), r in plaza:
        rr = (r + grow) * K; dr.ellipse(P(x + dx - rr, y + dy - rr * .8) + P(x + dx + rr, y + dy + rr * .8), fill=fill)

# parks: uneven patches of trodden snow (no two alike), outlined like everything else on the map
def blob(cx, cy, rx, ry, seed, n=64):
    rnd = random.Random(seed); ph = [rnd.uniform(0, 6.28) for _ in range(4)]; am = [rnd.uniform(.05, .13) for _ in range(4)]
    pts_ = []
    for i in range(n):
        a_ = 6.2832 * i / n; k = 1 + sum(am[j] * math.sin((j + 2) * a_ + ph[j]) for j in range(4))
        pts_.append((cx + math.cos(a_) * rx * k, cy + math.sin(a_) * ry * k))
    return pts_
def make_parks():
    """Parks for a generated street: the roomiest open spots, each with its twin half a turn round."""
    cand = []
    for x in range(140, W // 2 + 1, 28):
        for y in range(330, H - 110, 28):
            g = road_gap(x, y) - HALF - 46
            if g >= 100: cand.append((min(g, 150, x - 70, y - 250, H - 40 - y), x, y))
    out = []
    for g, x, y in sorted(cand, reverse=True):
        if g < 100 or len(out) >= 4: break
        rx, ry = g, g * .78
        for c in ((x, y), (W - x, M - y)):
            if len(out) < 4 and all(math.hypot(c[0] - ox, c[1] - oy) > rx + orx + 90 for ox, oy, orx, _ in out) and 250 + ry < c[1] < H - 40 - ry and math.dist(c, pts[0]) > rx + 190 and math.dist(c, pts[-1]) > rx + 190: out.append((c[0], c[1], rx, ry))
    return out
if STREET: parkc = make_parks(); parks = [blob(cx, cy, rx, ry, 3 + 2 * i) for i, (cx, cy, rx, ry) in enumerate(parkc)]; pond_at = (parkc[0][0], parkc[0][1] - 6, parkc[0][2] * .5, parkc[0][3] * .4) if parkc and parkc[0][2] >= 118 else None
else: parks = [blob(640, 650, 104, 150, 3), blob(962, 322, 150, 104, 5), blob(958, 884, 152, 112, 8), blob(W - 640, M - 650, 104, 150, 13)]; pond_at = (1000, 318, 74, 40)
for poly in parks:
    sh = layer(); ImageDraw.Draw(sh).polygon([P(x + 5, y + 8) for x, y in poly], fill=(120, 150, 190, 90)); bg = Image.alpha_composite(bg, sh.filter(ImageFilter.GaussianBlur(5 * S))); dr = ImageDraw.Draw(bg, 'RGBA')
    dr.polygon([P(x, y) for x, y in poly], fill=(214, 231, 228, 255)); dr.line([P(x, y) for x, y in poly + poly[:1]], fill=OUT, width=3 * S, joint='curve')
    inner = [(x + (sum(q[0] for q in poly) / len(poly) - x) * .12 + 4, y + (sum(q[1] for q in poly) / len(poly) - y) * .12 + 5) for x, y in poly]
    dr.polygon([P(x, y) for x, y in inner], fill=(222, 237, 234, 255))
lanes = [[(230, 520), (230, 740), (340, 870)], [(120, 300), (340, 300), (480, 450)], [(640, 220), (640, 400)], [(340, 1040), (340, 870)], [(680, 1040), (680, 950), (800, 760)], [(960, 440), (960, 600)], [(960, 600), (960, 760)]]
lanes += [[(W - x, M - y) for x, y in l] for l in lanes[:5]]
# a frozen pond in the top park: uneven, a snowy lip, ice with skate lines
if pond_at:
    PX, PY, PRX, PRY = pond_at; pond = blob(PX, PY, PRX, PRY, 31); kx = PRX / 74
    dr.polygon([P(x + (x - PX) * .13, y + (y - PY) * .16) for x, y in pond], fill=(252, 253, 255, 255), outline=OUT)
    dr.polygon([P(x, y) for x, y in pond], fill=(176, 208, 232, 255)); dr.line([P(x, y) for x, y in pond + pond[:1]], fill=OUT, width=3 * S, joint='curve')
    dr.polygon([P(PX + (x - PX) * .86 + 3, PY + (y - PY) * .82 + 4) for x, y in pond], fill=(198, 224, 242, 255))
    for x0, y0, x1, y1 in ((-40, -6, -10, -18), (-15, 12, 30, -2), (10, 20, 40, 12)): dr.line(P(PX + x0 * kx, PY + y0 * kx) + P(PX + x1 * kx, PY + y1 * kx), fill=(232, 243, 251, 255), width=2 * S)
# the street: an uneven verge of shovelled snow, the kerb's outline, then cobbles laid along it
# the verge: the snow shovelled off the street, heaped unevenly along both sides (thin here, piled there)
vl = layer(); vd = ImageDraw.Draw(vl); lip_ = layer(); lpd = ImageDraw.Draw(lip_)
def heap(x, y, r):
    lpd.ellipse(P(x - r + 2, y - r * .85 + 4) + P(x + r + 2, y + r * .85 + 4), fill=(196, 212, 233, 255)); vd.ellipse(P(x - r, y - r * .85) + P(x + r, y + r * .85), fill=(252, 253, 255, 255))
for li_, poly_ in enumerate([line] + alts):
  tot_ = ST.length(poly_)
  for sgn in (1, -1):
    rv = random.Random((7 if sgn > 0 else 8) + li_ * 10); ph = [rv.uniform(0, 6.28) for _ in range(3)]; dist = 0.0
    while dist < tot_:
        (x, y), (ux, uy) = ST.at(poly_, dist / tot_); u = dist / 100
        wv = 13 + 6 * math.sin(u * 1.3 + ph[0]) + 4 * math.sin(u * 3.1 + ph[1]) + 2.5 * math.sin(u * 7.3 + ph[2])
        if rv.random() < .035: wv *= rv.uniform(1.5, 2.1)                         # a bigger pile now and then
        wv = max(4, wv); heap(x - uy * sgn * (HALF + 1 + wv * .45), y + ux * sgn * (HALF + 1 + wv * .45), wv)
        dist += 5
for f_ in FORKS:
    a_, _d = at(f_['from']); b_, _d = at(f_['to']); mx, my = (a_[0] + b_[0]) / 2, (a_[1] + b_[1]) / 2; room_ = road_gap(mx, my) - HALF
    if 20 < room_ < 120:
        for i in range(40): a2 = 6.2832 * i / 40; heap(mx + math.cos(a2) * room_ * .45, my + math.sin(a2) * room_ * .45, room_ * .7)
        heap(mx, my, room_ * .9)
for (px, py), r in plaza:
    rv = random.Random(int(px)); ph = rv.uniform(0, 6.28)
    for i in range(90):
        a_ = 6.2832 * i / 90; wv = max(4, 12 + 5 * math.sin(a_ * 3 + ph) + 4 * math.sin(a_ * 7 + ph * 2)); rr = (r + 15) * K + wv * .4
        heap(px + math.cos(a_) * rr, py + math.sin(a_) * rr * .8, wv)
bg = Image.alpha_composite(bg, lip_.filter(ImageFilter.GaussianBlur(1.2 * S))); bg = Image.alpha_composite(bg, vl.filter(ImageFilter.GaussianBlur(.8 * S))); dr = ImageDraw.Draw(bg, 'RGBA')
road_shape(dr, ROAD + 8, OUT, 0, 0, 15)                                  # the kerb line
mask = Image.new('L', bg.size, 0); road_shape(ImageDraw.Draw(mask), ROAD, 255, 0, 0, 11)
cob = Image.new('RGB', bg.size, (168, 182, 202)); cdw = ImageDraw.Draw(cob)
def stone(x, y, ux, uy, a=6.4, b=4.5):
    c = random.randint(-7, 7); col = (246, 249, 253) if random.random() < .05 else (204 + c, 215 + c, 229 + c)
    cdw.polygon([P(x + ux * i * a - uy * j * b, y + uy * i * a + ux * j * b) for i, j in ((-1, -.6), (-.6, -1), (.6, -1), (1, -.6), (1, .6), (.6, 1), (-.6, 1), (-1, .6))], fill=col)
row = 0; dist = 0.0
while dist < total:
    for k, o in enumerate((-48, -36, -24, -12, 0, 12, 24, 36, 48)):
        (x, y), (ux, uy) = at(min(1, (dist + (7.5 if k % 2 else 0)) / total)); stone(x - uy * o, y + ux * o, ux, uy)
    dist += 15
for poly_ in alts:                                                              # (a fork's other branch: its own cobbles, up to where it meets the main line's)
    tot_ = ST.length(poly_); dist = 0.0
    while dist < tot_:
        for k, o in enumerate((-48, -36, -24, -12, 0, 12, 24, 36, 48)):
            (x, y), (ux, uy) = ST.at(poly_, min(1, (dist + (7.5 if k % 2 else 0)) / tot_))
            if min(math.hypot(x - uy * o - qx, y + ux * o - qy) for qx, qy in line[::2]) > HALF + 4: stone(x - uy * o, y + ux * o, ux, uy)
        dist += 15
for (px, py), r in plaza:
    rr = (r + 11) * K; cdw.ellipse(P(px - rr, py - rr * .8) + P(px + rr, py + rr * .8), fill=(168, 182, 202))
    q = 6
    while q < rr:
        n_ = max(5, int(6.2832 * q / 15))
        for i in range(n_): a_ = 6.2832 * (i + (q // 12 % 2) * .5) / n_; stone(px + math.cos(a_) * q, py + math.sin(a_) * q * .8, -math.sin(a_), math.cos(a_) * .8, 6.2, 4.4)
        q += 11.5
edge = Image.new('L', bg.size, 0); road_shape(ImageDraw.Draw(edge), ROAD, 255, 0, 0, 11); inset = Image.new('L', bg.size, 0); road_shape(ImageDraw.Draw(inset), ROAD - 22, 255, 5, 8, 2)
shade = Image.composite(Image.new('RGB', bg.size, (150, 168, 192)), cob, Image.eval(inset, lambda v: 255 - v).filter(ImageFilter.GaussianBlur(6 * S)))
cob = Image.blend(cob, shade, 0.5)
bg.paste(cob, (0, 0), mask); dr = ImageDraw.Draw(bg, 'RGBA')
canvas = bg

# ---- the pieces
def piece(name, h, mute=0.07):
    im = Image.open(f'{HERE}/pieces/{name.rstrip("~")}.png').convert('RGBA')
    if name.endswith('~'): im = im.transpose(Image.FLIP_LEFT_RIGHT)
    arr = np.asarray(im).copy(); al = arr[..., 3].astype(np.float32)
    arr[..., 3] = np.clip((al - 120) * 255 / 110, 0, 255).astype(np.uint8); im = Image.fromarray(arr)       # (its faint painted shadow goes: ours is drawn)
    # the grey shadow painted under a piece goes too: grey pixels reached from outside without crossing its outline
    rgb = arr[..., :3].astype(np.int16); mx = rgb.max(-1); mn = rgb.min(-1)
    grey = (arr[..., 3] > 0) & (mx - mn < 46) & (mx > 105) & (mx < 218)
    gone = ndimage.binary_propagation(ndimage.binary_dilation(arr[..., 3] == 0, iterations=2) & grey, mask=grey)
    arr[..., 3][ndimage.binary_dilation(gone, iterations=1) & grey] = 0; im = Image.fromarray(arr)
    a = arr[..., 3] > 150; ys, xs = np.where(a); im = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    im = im.resize((round(im.width * h * S / im.height), h * S), Image.LANCZOS)
    if name.startswith(('sdrift', 'smound')):                                # snow on snow: no ink line, a soft pale edge, melting into the ground
        q = np.asarray(im).astype(np.float32); lum = q[..., :3].mean(-1, keepdims=True); k = np.clip((205 - lum) / 110, 0, 1) * .86
        q[..., :3] = q[..., :3] * (1 - k) + np.array([188, 206, 228], np.float32) * k
        q[..., :3] = q[..., :3] * .8 + np.array([240, 245, 251], np.float32) * .2
        al = Image.fromarray(q[..., 3].astype(np.uint8)).filter(ImageFilter.MinFilter(5)).filter(ImageFilter.GaussianBlur(2.2 * S))
        im = Image.fromarray(q.astype(np.uint8)); im.putalpha(al)
    if mute: snow = Image.new('RGBA', im.size, (236, 242, 248, 255)); m = Image.blend(im, snow, mute); m.putalpha(im.getchannel('A')); im = m
    return im
items = []
def add(name, h, cx, base, mute=0.07): h = round(h * K); items.append((base, name, h, cx, mute))
def both(name, h, cx, base, mute=0.07):
    add(name, h, cx, base, mute); add(name.replace('red', 'green'), h, W - cx, max(h * K + 150, M - base + h * K * .5), mute)
if not STREET:
    both('hall-red-1', 250, 235, 560); both('shop-red-1', 186, 105, 345); both('bakery-red-0', 172, 330, 330); both('shop-red-0', 176, 660, 320)
    both('cot-red-1', 146, 80, 700); both('shop-red-2', 186, 335, 760)
    both('cot-red-2', 140, 790, 315)
    both('cot-red-0', 140, 250, 1070); both('shop-red-0', 178, 400, 1072); both('cot-red-1', 142, 560, 1070); both('stall-red-0', 140, 720, 1064); both('shop-red-1', 170, 90, 1040)
    both('stall-red-1', 124, 690, 540)
    for n, h, x, y in (('snowman-1', 96, 640, 740), ('bench-1', 54, 575, 770), ('gifts-1', 70, 700, 775), ('pine-2', 120, 560, 690), ('pine-1', 104, 720, 700), ('signpost-1', 86, 545, 480), ('fence-1', 62, 600, 812), ('fence-2~', 62, 696, 800)):
        add(n, h, x, y, 0.08); add(n, h, W - x, max(h * K + 150, M - y + h * K * .5), 0.08)
    for n, h, x, y in (('bandstand-1', 150, 880, 345), ('bench-2', 54, 1062, 290), ('snowman-2', 94, 1085, 395), ('pine-1', 118, 852, 425), ('pine-2', 104, 1100, 270),
                       ('sleigh-2', 92, 960, 940), ('snowman-0', 92, 870, 890), ('bench-0', 50, 1050, 880), ('gifts-2', 76, 1040, 980), ('pine-2', 126, 860, 985), ('pine-1', 112, 1070, 1000)):
        add(n, h, x, y, 0.08)
    for x, y, h in ((40, 480, 124), (30, 900, 136), (170, 190, 104), (500, 190, 100), (1130, 1060, 112), (1420, 1064, 104), (1750, 1060, 112), (1885, 300, 124), (1890, 640, 130), (1130, 200, 100), (790, 1066, 108), (1300, 190, 96), (430, 1000, 96), (1885, 900, 110), (36, 200, 100)):
        add('pine-1' if (x // 5) % 2 else 'pine-2', h, x, y, 0.12)
for tt in (0.05, 0.2, 0.345, 0.655, 0.8, 0.95):
    (x, y), (dx, dy) = at(tt); lx, ly = x - dy * (HALF + 16), y + dx * (HALF + 16)
    if road_gap(lx, ly) >= HALF + 10: add('lamp-2', 108, lx, ly + 30, 0.08)
if not STREET: add('bakery-green-2', 164, W - 540, 945); add('shop-green-0', 170, 1560, 1070)
add('tree-red-2', 270, pts[0][0] - 8, pts[0][1] + 78, 0); add('tree-green-2', 270, pts[-1][0] + 8, pts[-1][1] + 78, 0)
# round each park: little pines in twos and threes and a run of fence, unevenly
for pi, poly in enumerate(parks):
    for i in range(0, len(poly), 9):
        if random.random() < .7:
            x, y = poly[i]
            for q in range(random.choice((1, 2, 2, 3))): add(random.choice(('pine-1', 'pine-2')), random.randint(58, 84), x + q * 26 - 14 + random.uniform(-5, 5), y + 16 + random.uniform(-8, 8), 0.1)
    x, y = poly[(pi * 13 + 30) % len(poly)]; add(('fence-0', 'fence-1~', 'fence-2', 'fence-0~')[pi], 62, x - 34, y + 14, 0.08); add(('fence-2~', 'fence-0', 'fence-1', 'fence-2')[pi], 62, x + 42, y + 6, 0.08)
# and on the open ground
if not STREET:
    for name, h, x, y in (('rock-0', 84, 80, 990), ('logs-1', 80, 430, 420), ('snowpile-1', 76, 1500, 560), ('logs-0', 72, 1490, 800), ('rock-2', 70, 1840, 760), ('snowpile-3', 70, 270, 830), ('rock-1', 74, 1180, 260), ('logs-2', 70, 760, 1010)):
        add(name, h, x, y, 0.06)
else:
    # a generated street: the village is laid out round it. Parks have their things; houses, pines and odds and ends go
    # where there is room, on the red elves' half, and each has its twin in green on the other (`both`)
    for pi, (cx, cy, rx, ry) in enumerate(parkc):
        k_ = rx / 130; kit = [(('snowman-1', 96, 0, 12), ('bench-1', 54, -52, 34), ('gifts-1', 70, 48, 38), ('pine-2', 120, -58, -22), ('pine-1', 104, 54, -18)),
                              (('bandstand-1', 150, 0, 24), ('bench-2', 54, -78, 44), ('snowman-2', 94, 80, 48)),
                              (('sleigh-2', 92, 0, 28), ('snowman-0', 92, -70, 2), ('bench-0', 50, 66, 8), ('gifts-2', 76, 58, 62))][pi % 3]
        if pond_at and pi == 0: kit = (('bench-2', 54, 70, 40), ('snowman-2', 94, -78, 46), ('pine-1', 100, 80, -30))
        for n, h, ox, oy in kit: add(n, h, cx + ox * k_, cy + oy * k_ + h * K * .5, 0.08)
    rs = random.Random(500 + STREET); taken = []
    def room(x, base, h, road):
        r = h * K * .44; foot = (x, base - h * K * .2)
        tb = max(h * K + 150, M - base + h * K * .5); tfoot = (W - x, tb - h * K * .2)           # (its twin on the green half, where `both` puts it)
        return (road_gap(*foot) >= road + h * .14 and base - h * K > 165 and tb <= H - 6 and all(math.hypot(x - ox, (base - oy) * 1.25) > r + orr + 14 for ox, oy, orr in taken)
                and road_gap(*tfoot) >= road + h * .14 and all(math.hypot(W - x - ox, (tb - oy) * 1.25) > r + orr + 14 for ox, oy, orr in taken)
                and all(math.hypot(tfoot[0] - px_, tfoot[1] - py_) > max(prx, pry) + r * .6 for px_, py_, prx, pry in parkc)
                and all(math.hypot(x - px_, foot[1] - py_) > max(prx, pry) + r * .6 for px_, py_, prx, pry in parkc)
                and all(math.hypot(x - tx, (base - h * K * .4) - ty) > 160 + h * .25 for tx, ty in (pts[0], pts[-1])))
    def scatter(names, hs, n, road, mute, x1=930):
        for _ in range(n):
            for _try in range(160):
                h = rs.randint(*hs); x = rs.randint(60, x1); base = rs.randint(250, H - 8)
                if room(x, base, h, road): name = rs.choice(names); both(name, h, x, base, mute); taken.append((x, base, h * K * .44)); taken.append((W - x, max(h * K + 150, M - base + h * K * .5), h * K * .44)); break
    scatter(('hall-red-1',), (240, 250), 1, 96, 0.07)
    scatter(('shop-red-0', 'shop-red-1', 'shop-red-2', 'bakery-red-0'), (166, 188), 5, 92, 0.07)
    scatter(('cot-red-0', 'cot-red-1', 'cot-red-2', 'stall-red-0', 'stall-red-1'), (126, 148), 6, 90, 0.07)
    scatter(('pine-1', 'pine-2'), (96, 134), 9, 84, 0.12)
    scatter(('rock-0', 'rock-1', 'rock-2', 'logs-0', 'logs-1', 'logs-2', 'snowpile-1', 'snowpile-3', 'signpost-1'), (68, 84), 5, 82, 0.06)

# drifts and mounds of snow: painted pieces, on open ground only, each a different one, some turned round
rnd = random.Random(44); kinds = [('sdrift-1', 34), ('sdrift-3', 40), ('sdrift-4', 24), ('sdrift-5', 50), ('smound-0', 50), ('smound-2', 46), ('smound-3', 44), ('smound-5', 48)]
placed = []
for i in range(15):
    name, h = kinds[i % len(kinds)]; h = round(h * rnd.uniform(.9, 1.5))
    for _ in range(200):
        x, y = rnd.randint(70, W - 70), rnd.randint(230, H - 30)
        if (road_gap(x, y - 10) > 128 and all(math.hypot(x - px, y - py) > 140 for px, py in placed)
                and not any(abs(x - cx_) < h_ * .45 + 48 and base_ - h_ - 10 < y < base_ + 40 for base_, _n, h_, cx_, _m in items)
                and all(math.hypot(x - sum(q[0] for q in poly) / len(poly), y - sum(q[1] for q in poly) / len(poly)) > 168 for poly in parks)):
            placed.append((x, y)); add(name + ('~' if rnd.random() < .5 else ''), h, x, y, 0.0); break
# beyond the play area the village carries on: pines mostly, a few houses in that side's colour, a drift here and there
rb = random.Random(77); out_ = []
for _ in range(900):
    x, y = rb.randint(-BX + 50, W + BX - 50), rb.randint(-BY + 110, H + BY - 6)
    if (-30 < x < W + 30 and 150 < y < H + 40) or (y < 170 and -30 < x < W + 30 and y > -30): continue      # (inside, or in the top bar's strip)
    if any(math.hypot(x - px, (y - py) * 1.3) < 150 for px, py in out_) or any(abs(x - cx_) < h_ * .5 + 60 and base_ - h_ - 30 < y < base_ + 190 for base_, _n, h_, cx_, _m in items): continue
    out_.append((x, y)); c = 'red' if x < W / 2 else 'green'; roll = rb.random()
    if roll < .56: add(rb.choice(('pine-1', 'pine-2')), rb.randint(96, 140), x, y, 0.12)
    elif roll < .82: add(rb.choice((f'cot-{c}-0', f'cot-{c}-1', f'cot-{c}-2', f'shop-{c}-0', f'shop-{c}-1', f'shop-{c}-2', f'bakery-{c}-0', f'stall-{c}-0')), rb.randint(140, 180), x, y)
    else: add(rb.choice(('sdrift-1', 'sdrift-5', 'smound-0', 'smound-3', 'rock-1', 'logs-1')) + rb.choice(('', '~')), rb.randint(44, 70), x, y, 0.03)
TOWER = HALF + 50                              # how far from the middle of the street a tower's spot is
spots = []; flags = []
def spot_ok(cx, cy):
    foot = (cx, cy + 46)
    return (75 <= cx <= W - 75 and cy >= 226 and foot[1] <= H - 22 and road_gap(*foot) >= HALF + 30 and road_gap(cx, cy) >= HALF + 22 and not any(math.hypot(cx - q[2], cy + 6 - q[3]) < 112 for q in spots)
            and all(math.hypot(cx - tx, foot[1] - (ty + 30)) > 165 for tx, ty in (pts[0], pts[-1])))
for side in (0, 1):
    for k in range(8):
        pos = 0.57 + 0.05 * k; t = (1 - pos) if side == 0 else pos
        (x, y), (dx, dy) = ST.place(line, FORKS, t, LANES[k]) if STREET else at(t); sgn = 1 if k % 2 == 0 else -1
        cx, cy = x - dy * TOWER * sgn, y + dx * TOWER * sgn - 8
        if STREET:
            # a generated street: the side of it with room (clear of every stretch of street, the edges and the other towers)
            # (first where the post is, either side; then a little way along the street from it, nearest first)
            tries = [(x_ - dy_ * TOWER * g, y_ + dx_ * TOWER * g - 8) for off in (0, .008, -.008, .016, -.016, .024, -.024, .032, -.032)
                     for ((x_, y_), (dx_, dy_)) in [ST.place(line, FORKS, t + off, LANES[k])] for g in (sgn, -sgn)]
            good = [c for c in tries if spot_ok(*c)]
            if good: cx, cy = good[0]
            else:                                                                 # (a tight corner: the roomiest spot that is on the map and off the cobbles)
                fair = [c for c in tries if 75 <= c[0] <= W - 75 and c[1] >= 226 and c[1] + 46 <= H - 22 and not any(math.hypot(c[0] - q[2], c[1] + 6 - q[3]) < 104 for q in spots)]
                cx, cy = max(fair or tries, key=lambda c: min(road_gap(c[0], c[1] + 46), road_gap(*c)))
                print('!! a tight spot for post', side, k, 'gap', round(min(road_gap(cx, cy + 46), road_gap(cx, cy))), 'of', round(HALF + 30))
        elif any(math.hypot(cx - q[2], cy + 6 - q[3]) < 112 for q in spots): sgn = -sgn; cx, cy = x - dy * TOWER * sgn, y + dx * TOWER * sgn - 8      # (never shoulder to shoulder on the inside of a bend)
        cy = max(cy, 226)                                                        # (a manned tower's top stays clear of the top bar)
        manned = (side == 0 and k in (0, 2, 3, 6)) or (side == 1 and k in (0, 1, 4, 5))
        if not EXPORT: add(('tw-snow-2', 'tw-cannon-2', 'tw-frost-2')[k % 3] if manned else 'tw-bare-2', 156 if manned else 118, cx, cy + 46, 0.02)
        spots.append((side, k, cx, cy + 6)); flags.append((side, manned, cx, cy + 46))
keep = []
for it in items:
    base, name, h, cx, mute = it
    fixed = name.startswith(('tower-elf', 'tw-', 'tree-', 'fountain', 'lamp', 'bridge'))
    heap = name.startswith(('drift', 'bank'))
    foot = (cx, base - h * .2)
    if heap and (road_gap(cx, base - h * .45) < 74 or any(math.hypot(foot[0] - sx, foot[1] - (sy + 40)) < 74 for _, _, sx, sy in spots) or any(math.hypot(cx - tx, base - ty) < 130 for tx, ty in (pts[0], pts[-1]))): continue
    if not fixed and not heap and (road_gap(*foot) < 86 + h * .14 or any(math.hypot(foot[0] - sx, foot[1] - (sy + 40)) < 78 + h * .2 for _, _, sx, sy in spots)
                      or any(math.hypot(cx - tx, (base - h * .4) - ty) < 150 + h * .25 for tx, ty in (pts[0], pts[-1]))): continue
    if not fixed and base > -20 and base - h < 140 and -40 < cx < W + 40: continue                                # (clear of the panels at the top)
    keep.append(it)
casts = layer(); contact = layer(); cd = ImageDraw.Draw(contact)
made = []
for base, name, h, cx, mute in sorted(keep, key=lambda t: t[0]):
    im = piece(name, h, mute); made.append((base, im, cx))
    w = im.width / S
    al = np.asarray(im.getchannel('A')).astype(np.float32); hh = al.shape[0]
    ramp = np.clip((np.arange(hh) / hh - .55) / .25, 0, 1)[:, None]; foot = Image.fromarray((al * ramp * .42).astype(np.uint8))
    tint = Image.new('RGBA', im.size, (70, 96, 142, 0)); tint.putalpha(foot)
    if not name.startswith(('tree-', 'sdrift', 'smound')): casts.alpha_composite(tint, (max(0, round((cx + BX) * S - im.width / 2 + im.width * .07)), max(0, round((base + BY) * S - im.height + im.width * .045))))
    cw, ch = w * .7, max(5, w * .07)
    cd.ellipse(P(cx - cw / 2, base - ch * .8) + P(cx + cw / 2, base + ch * .35), fill=(64, 88, 130, 130))
canvas = Image.alpha_composite(canvas, casts.filter(ImageFilter.GaussianBlur(3 * S)))
for base, im, cx in made: canvas.alpha_composite(im, (round((cx + BX) * S - im.width / 2), round((base + BY) * S - im.height)))

fd = ImageDraw.Draw(canvas, 'RGBA')
if EXPORT: flags = []; spots_all = spots; spots = []
for side, manned, cx, base in flags:
    col = RED if side == 0 else GREEN; x = cx - 30; y0 = base - (156 if manned else 118) * K * .72; y1 = y0 - 40
    fd.line(P(x, y0) + P(x, y1), fill=INK + (255,), width=round(2.5 * S))
    fd.polygon([P(x, y1), P(x - 26, y1 + 9), P(x, y1 + 19)], fill=col + (255,), outline=INK + (255,)); fd.line([P(x, y1), P(x - 26, y1 + 9), P(x, y1 + 19)], fill=INK + (255,), width=round(1.5 * S))
# ---- what moves, for scale: elves in some towers, and toys on the street
dr2 = ImageDraw.Draw(canvas, 'RGBA')
chosen = [s for s in spots if (s[0] == 0 and s[1] in (0, 2, 3, 6)) or (s[0] == 1 and s[1] in (0, 1, 4, 5))]
for (side, k, x, y), av in zip(chosen, ('owl', 'gnome', 'penguin', 'yeti', 'sprout', 'polarbear', 'fox', 'star')):
    a = Image.open(f'{ROOT}/web/public/art/avatars/{av}.webp').convert('RGBA').resize((42 * S, 42 * S), Image.LANCZOS); r = 25 * S
    x += BX; y += BY
    dr2.ellipse((x * S - r + 6, y * S - r + 10, x * S + r + 6, y * S + r + 10), fill=(60, 80, 110, 70))
    dr2.ellipse((x * S - r, y * S - r, x * S + r, y * S + r), fill=(255, 255, 255, 255), outline=(RED if side == 0 else GREEN) + (255,), width=5 * S)
    canvas.alpha_composite(a, (round(x * S - 21 * S), round(y * S - 21 * S)))
toys_ = ((0.30, 'toy-red-2', 62), (0.335, 'toy-red-2', 62), (0.365, 'mouse-red-1', 42), (0.38, 'mouse-red-1', 42), (0.44, 'brute-red-0', 84), (0.475, 'toy-red-2', 62),
        (0.525, 'toy-green-2', 62), (0.555, 'brute-green-2', 84), (0.62, 'toy-green-2', 62), (0.65, 'mouse-green-1', 42), (0.665, 'mouse-green-1', 42), (0.72, 'toy-green-2', 62))
toys = () if EXPORT else toys_
for tt, name, h in sorted(toys, key=lambda q: at(q[0])[0][1]):
    (x, y), (ux, uy) = at(tt); col = RED if 'red' in name else GREEN; im = piece(name, h, 0); r = h * .36
    go = ux if 'red' in name else -ux; faces = 1 if name == 'mouse-green-1' else -1
    if abs(go) > .3 and (go > 0) != (faces > 0): im = im.transpose(Image.FLIP_LEFT_RIGHT)
    dr2.ellipse(P(x - r, y - r * .5) + P(x + r, y + r * .5), fill=col + (255,), outline=INK + (255,), width=round(1.5 * S))
    canvas.alpha_composite(im, (round((x + BX) * S - im.width / 2), round((y + BY + r * .2) * S - im.height)))
# a soft darkening at the edges, so the eye stays on the street
vg = Image.new('L', (CW, CH), 0); ImageDraw.Draw(vg).ellipse((BX - W * .12, BY - H * .2, BX + W * 1.12, BY + H * 1.2), fill=255)
vg = vg.filter(ImageFilter.GaussianBlur(160)).resize(canvas.size)
dark = Image.new('RGBA', canvas.size, (120, 146, 184, 255)); canvas = Image.composite(canvas, Image.blend(canvas, dark, 0.28), vg)
whole = canvas.convert('RGBA').resize((CW, CH), Image.LANCZOS)
final = whole.crop((BX, BY, BX + W, BY + H))            # (the mock-up shows what a 16:9 screen does)
if EXPORT:
    os.makedirs(EXPORT, exist_ok=True)
    whole.convert('RGB').save(f'{EXPORT}/{MAPNAME}.webp', quality=86, method=6); print('map', MAPNAME, whole.size, 'play area', (W, H), 'bleed', (BX, BY))
    for src, dst, h in () if STREET else (('tw-bare-2', 'tower', 190), ('tw-snow-2', 'tower-snowball', 250), ('tw-cannon-2', 'tower-cannon', 250), ('tw-frost-2', 'tower-frost', 250),
                        ('toy-red-2', 'soldier-red', 150), ('toy-green-2', 'soldier-green', 150), ('mouse-red-1', 'mouse-red', 110), ('mouse-green-1~', 'mouse-green', 110), ('brute-red-0', 'brute-red', 200), ('brute-green-2', 'brute-green', 200)):
        im = piece(src, h // S, 0); im.save(f'{EXPORT}/{dst}.webp', quality=90, method=6, exact=True); print(dst, im.size)
    print('posts', [(s_[0], s_[1], round(s_[2] / 10, 2), round(s_[3] / 10, 2)) for s_ in spots_all])
    if STREET:                                                               # what the game needs to know about this street (streets.py --ts)
        os.makedirs(f'{HERE}/streets', exist_ok=True)
        json.dump({'id': STREET, 'line': line, 'forks': FORKS, 'postLanes': LANES,
                   'posts': [[(s_[2], s_[3]) for s_ in spots_all if s_[0] == side] for side in (0, 1)]}, open(f'{HERE}/streets/{STREET}.json', 'w'))
    sys.exit(0)

# ---- the game's panels over the top: each team's presents and elves, and the wave clock
f = lambda size, wght=700: (lambda ft: (ft.set_variation_by_axes([wght]), ft)[1])(ImageFont.truetype(f'{ROOT}/web/public/fonts/v1/space-grotesk-latin-wght-normal.woff2', size))
hud = ImageDraw.Draw(final, 'RGBA')
def panel(x0, col, title, names):
    hud.rounded_rectangle((x0, 22, x0 + 640, 130), radius=22, fill=(255, 255, 255, 236)); hud.rounded_rectangle((x0, 118, x0 + 640, 130), radius=6, fill=col + (255,))
    hud.text((x0 + 22, 30), title, font=f(34), fill=col + (255,))
    for i in range(10): hud.rounded_rectangle((x0 + 330 + i * 26, 40, x0 + 350 + i * 26, 60), radius=4, fill=col + (255,), outline=INK + (255,), width=2)
    hud.text((x0 + 598, 30), '10', font=f(34), fill=INK + (255,))
    x = x0 + 22
    for nm, coins in names:
        w = hud.textlength(nm, font=f(22, 600)); hud.rounded_rectangle((x, 78, x + w + 62, 110), radius=16, fill=(240, 243, 247, 255))
        hud.text((x + 12, 80), nm, font=f(22, 600), fill=INK + (255,)); hud.ellipse((x + w + 22, 80, x + w + 50, 108), fill=(255, 197, 61, 255), outline=INK + (255,), width=2)
        hud.text((x + w + 30, 82), str(coins), font=f(18), fill=INK + (255,)); x += w + 74
panel(24, RED, 'Red elves', (('Holly', 7), ('Sam', 4), ('Nico', 9), ('Priya', 3)))
panel(W - 664, GREEN, 'Green elves', (('Marisol', 6), ('Kofi', 8), ('Yuki', 2), ('Bo', 5)))
hud.rounded_rectangle((W / 2 - 96, 16, W / 2 + 96, 136), radius=22, fill=(13, 16, 24, 245))
hud.text((W / 2, 40), 'WAVE 4', font=f(22), fill=(255, 255, 255, 255), anchor='mm'); hud.text((W / 2, 92), '58', font=f(64), fill=(255, 255, 255, 255), anchor='mm')
final.convert('RGB').save(MOCK); print('ok', MOCK, final.size)
