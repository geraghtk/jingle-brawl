# Streets for the village maps of Elf Tower Wars (one field).
#   python tools/art/village/streets.py --sheet out.png [--n 12]   -> a sheet of the first n streets, to look at
#   python tools/art/village/streets.py --ts                        -> web/src/core/minigames/towerproto/maps.ts,
#                                                                      from the streets compose.py has baked (streets/*.json)
# A street runs from the red elves' tree to the green elves', and its second half is its first turned half a turn
# about the middle of the map, so it is the same walk from either end. In each half it forks once: for a stretch
# there are two branches round a block (one corner of the street, and the opposite corner of the same rectangle),
# so both are as long. compose.py paints a street (`--street N`) and says where its towers stand.
# Coordinates are play-area pixels (1920 x 1080); the game's units are a tenth of them.
import sys, os, math, json, random

W, H, M = 1920, 1080, 1200                       # the street turns about (960, 600)
MID = (W / 2, M / 2)
POSTS = [0.57 + 0.05 * k for k in range(8)]      # where a team's posts are along the street (CLASH_PATHS in paths.ts)
APART = 205                                      # two stretches of street are at least this far apart, middle to middle
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))

rot = lambda q: (W - q[0], M - q[1])


def chaikin(p, n=3):
    for _ in range(n):
        q = [p[0]]
        for a, b in zip(p, p[1:]): q += [(a[0] * .75 + b[0] * .25, a[1] * .75 + b[1] * .25), (a[0] * .25 + b[0] * .75, a[1] * .25 + b[1] * .75)]
        p = q + [p[-1]]
    return p


def length(p): return sum(math.dist(a, b) for a, b in zip(p, p[1:]))


def sample(p, step=24):
    """Points every `step` along a line."""
    out = []; carry = 0.0
    for a, b in zip(p, p[1:]):
        L = math.dist(a, b)
        if L == 0: continue
        d = carry
        while d < L: out.append((a[0] + (b[0] - a[0]) * d / L, a[1] + (b[1] - a[1]) * d / L)); d += step
        carry = d - L
    return out + [p[-1]]


def whole(half): return half + [rot(q) for q in reversed(half)][1:]


def rounded(half, fork):
    """The street as it is drawn: its main line, and each fork's other branch with where it leaves and rejoins
    the main line (as a share of the main line's length)."""
    main = chaikin(whole(half))
    if fork is None: return main, []
    i, D = fork
    other = chaikin(half[:i] + [D] + half[i + 1:] + [rot(q) for q in reversed(half)][1:])     # (the second half keeps its own corner)
    diff = [k for k, (a, b) in enumerate(zip(main, other)) if math.dist(a, b) > 1e-6]
    k0, k1 = diff[0] - 1, diff[-1] + 1
    total = length(main); a, b = length(main[:k0 + 1]) / total, length(main[:k1 + 1]) / total
    alt = other[k0:k1 + 1]
    return main, [{'from': a, 'to': b, 'alt': alt}, {'from': 1 - b, 'to': 1 - a, 'alt': [rot(q) for q in reversed(alt)]}]


def clear(main, forks):
    """Does no stretch of street come too near another (but where a branch leaves or rejoins)?"""
    import numpy as np
    lines = [np.array(sample(main))] + [np.array(sample(f['alt'])) for f in forks]
    pts = np.concatenate(lines)
    if (pts[:, 0] < 95).any() or (pts[:, 0] > W - 95).any() or (pts[:, 1] < 285).any() or (pts[:, 1] > H - 95).any(): return False   # (the top bar's strip stays clear)
    ends = np.array([f['alt'][0] for f in forks] + [f['alt'][-1] for f in forks]) if forks else np.zeros((0, 2))
    near = [(np.hypot(l[:, None, 0] - ends[None, :, 0], l[:, None, 1] - ends[None, :, 1]).min(1) < 340) if len(ends) else np.zeros(len(l), bool) for l in lines]
    for i, la in enumerate(lines):
        for j in range(i, len(lines)):
            lb = lines[j]; d = np.hypot(la[:, None, 0] - lb[None, :, 0], la[:, None, 1] - lb[None, :, 1])
            if i == j: skip = np.abs(np.arange(len(la))[:, None] - np.arange(len(lb))[None, :]) * 24 < APART * 1.9      # (the same stretch, a little further on)
            else: skip = near[i][:, None] & near[j][None, :]
            if (d[~skip] < APART).any(): return False
    return True


# The streets: each a first half, tree to middle, as corners, and the corner its fork is at. A fork is a block the
# street goes two ways round: the main line turns at the corner B (after A, before C), the other branch goes
# straight on at A, turns at the block's fourth corner, and meets the main line again at C, where both go straight
# on. So the street steps like a staircase there (right, up, right, up), and both ways round are as long.
# Four layouts, and each again turned upside down. They keep 205 between stretches, room for towers outside the
# first and last columns and rows, and the top bar's strip clear (`clear` checks; so does `python streets.py --sheet`).
LAYOUTS = [
    ([(185, 855), (345, 855), (345, 625), (650, 625), (650, 380), (860, 380), (860, 600), (960, 600)], 2),
    ([(200, 345), (200, 520), (520, 520), (520, 800), (800, 800), (800, 600), (960, 600)], 2),
    ([(185, 855), (185, 640), (480, 640), (480, 380), (760, 380), (760, 600), (960, 600)], 2),
    ([(185, 420), (350, 420), (350, 700), (660, 700), (660, 855), (870, 855), (870, 600), (960, 600)], 2),
]
COUNT = len(LAYOUTS) * 2


def street(n):
    """Street number `n` (1 .. COUNT): its first half's corners from the tree to the middle, and its fork (the
    corner the main line turns at, and the corner the other branch turns at instead)."""
    if not 1 <= n <= COUNT: raise SystemExit(f'there are {COUNT} streets')
    half, i = LAYOUTS[(n - 1) % len(LAYOUTS)]
    if n > len(LAYOUTS): half = [(x, M - y) for x, y in half]                        # (the same, upside down)
    A, B, C = half[i - 1], half[i], half[i + 1]
    return {'seed': n, 'half': half, 'fork': (i, (A[0] + C[0] - B[0], A[1] + C[1] - B[1]))}


def at(poly, t):
    """The point a share `t` along a line, and the way the line runs there."""
    want = max(0, min(1, t)) * length(poly)
    for a, b in zip(poly, poly[1:]):
        L = math.dist(a, b)
        if L and want <= L: f = want / L; return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f), ((b[0] - a[0]) / L, (b[1] - a[1]) / L)
        want -= L
    a, b = poly[-2], poly[-1]; L = math.dist(a, b) or 1
    return poly[-1], ((b[0] - a[0]) / L, (b[1] - a[1]) / L)


def lanes(forks):
    """Which branch each post stands beside: by turns along a fork, so both branches have a post."""
    out = []; n = 0
    for q in POSTS:
        on = bool(forks) and forks[1]['from'] < q < forks[1]['to']
        out.append(n % 2 if on else 0); n += 1 if on else 0
    return out


def place(main, forks, along, lane):
    """The point `along` the street on a branch (0: the main line), and the way the street runs there."""
    for f in forks:
        if lane and f['from'] < along < f['to']: return at(f['alt'], (along - f['from']) / (f['to'] - f['from']))
    return at(main, along)


def main_():
    a = sys.argv[1:]
    if '--ts' in a:
        folder = f'{HERE}/streets'; maps = [json.load(open(f'{folder}/{f}')) for f in sorted(os.listdir(folder), key=lambda s: int(s.split('.')[0]))]
        u = lambda q: f'[{round(q[0] / 10, 2):g}, {round(q[1] / 10, 2):g}]'
        rows = []
        for m in maps:
            forks = ', '.join(f"{{ from: {f['from']:.4f}, to: {f['to']:.4f}, alt: [{', '.join(u(q) for q in f['alt'])}] }}" for f in m['forks'])
            rows.append(f"  {{\n    id: {m['id']},\n    line: [{', '.join(u(q) for q in m['line'])}],\n    forks: [{forks}],\n    posts: [{', '.join('[' + ', '.join(u(q) for q in side) + ']' for side in m['posts'])}],\n    postLanes: {json.dumps(m['postLanes'])},\n  }},")
        out = f'{ROOT}/web/src/core/minigames/towerproto/maps.ts'
        open(out, 'w', newline='\n').write(
            "// The village's streets: made by tools/art/village (streets.py, compose.py), not by hand. Run\n"
            "// `python tools/art/village/streets.py --ts` after baking a map; see tools/art/village/README.md.\n"
            "// Each is a street painted on /art/village/map-<id>.webp, in the map's units (192 x 108): its main line from the\n"
            "// red elves' tree to the green elves', the other branch of each fork with where it leaves and rejoins the main\n"
            "// line (a share of the main line's length), where each team's towers stand, and the branch each post is beside.\n"
            "export interface VillageMap { id: number; line: [number, number][]; forks: { from: number; to: number; alt: [number, number][] }[]; posts: [number, number][][]; postLanes: number[] }\n"
            "export const VILLAGE_MAPS: VillageMap[] = [\n" + '\n'.join(rows) + '\n];\n')
        print('wrote', out, len(maps), 'maps'); return
    from PIL import Image, ImageDraw
    n = int(a[a.index('--n') + 1]) if '--n' in a else 12
    n = min(n, COUNT)
    cols = 4; cw, ch = 480, 270; sheet = Image.new('RGB', (cols * cw, math.ceil(n / cols) * ch), (236, 242, 248)); dr = ImageDraw.Draw(sheet)
    for k in range(n):
        s = street(k + 1); main, forks = rounded(s['half'], s['fork']); print(k + 1, 'clear' if clear(main, forks) else '!! too close or out of bounds', 'half', round(length(s['half'])), [round(f['from'], 3) for f in forks]); ox, oy = (k % cols) * cw, (k // cols) * ch
        P = lambda q: (ox + q[0] / 4, oy + q[1] / 4)
        dr.rectangle((ox, oy, ox + cw - 1, oy + ch - 1), outline=(150, 160, 180)); dr.rectangle((ox, oy, ox + cw - 1, oy + 150 / 4), fill=(215, 222, 232))
        for f in forks: dr.line([P(q) for q in f['alt']], fill=(120, 140, 170), width=29, joint='curve')
        dr.line([P(q) for q in main], fill=(150, 168, 196), width=29, joint='curve')
        ln = lanes(forks)
        for side in (0, 1):
            for i, q in enumerate(POSTS):
                (x, y), _d = place(main, forks, q if side else 1 - q, ln[i]); c = (24, 184, 138) if side else (255, 51, 102)
                dr.ellipse(P((x - 26, y - 26)) + P((x + 26, y + 26)), fill=c)
        dr.text((ox + 6, oy + 4), f'{k + 1}', fill=(20, 30, 50))
    sheet.save(a[a.index('--sheet') + 1]); print('ok')


if __name__ == '__main__': main_()
