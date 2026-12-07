"""Cut the Conveyor's chosen toys (conveyor.py takes) into their four pieces and place each on the toy skeleton.

    python conveyor_place.py cut_dir [--sheet out.png]

The skeleton is 100 x 84 (web/src/ui/conveyorBelt.tsx): the top meets the body at y 30, the body the base at
y 62, the sides tuck behind the body's edges. Every piece is saved on the whole skeleton canvas (600 x 504) as
web/public/art/conveyor/<kind>-<slot>.webp, so a screen draws any kind's piece in any slot at the same place:
that is what makes a creature. Also writes the raccoon, and web/src/ui/conveyorArt.ts (each piece's box, for
the small pictures on buttons and tags).
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "web/public/art/conveyor"
S = 6                       # pixels per skeleton unit
W, H = 100 * S, 84 * S
INK = (29, 42, 58)
SLOTS = ["base", "body", "sides", "top"]
SIDES_FROM = {"train": "piston-2"}      # a kind whose side piece is its own take (its outer end on the left)
PICK = {"bear": "bear-3", "robot": "robot-1", "train": "train-5", "car": "car-0", "raccoon": "raccoon-5"}


def grid():
    y, x = np.mgrid[0:512, 0:512]
    return x, y


def rr(x, y, x0, y0, x1, y1, r):
    """A rounded rectangle, so a cut has no square corner."""
    dx = np.maximum(np.maximum(x0 + r - x, x - (x1 - r)), 0); dy = np.maximum(np.maximum(y0 + r - y, y - (y1 - r)), 0)
    return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (dx * dx + dy * dy <= r * r)


# Each kind: where its pieces are in the 512 px take (masks of x, y), by slot. The left side is cut and mirrored.
def masks(kind):
    x, y = grid()
    if kind == "bear":
        return {"top": (y < 184) & (x > 160) & (x < 356), "body": rr(x, y, 163, 180, 360, 345, 62),
                "sides": (y >= 180) & (y < 300) & (x < 176), "base": (y >= 330) & (x > 160) & (x < 356)}
    if kind == "robot":
        return {"top": (y < 187) & (x >= 176) & (x <= 336), "body": rr(x, y, 181, 188, 297, 309, 6),
                "sides": (x < 184) & (y > 160) & (y < 270), "base": y >= 305}
    if kind == "train":
        return {"top": (y < 216) & (x > 170) & (x < 340), "body": (y >= 210) & (y < 350) & (x > 150) & (x < 360),
                "sides": None, "base": y >= 346}                 # its sides are another take: SIDES_FROM
    if kind == "car":
        m = np.minimum(x, 512 - x)                                # the car is its own mirror, near enough
        door = ((m < 168) & (y < 198)) | ((m < 153) & (y < 238))
        tyres = (y >= 333) | ((m < 167) & (y >= 266))
        return {"top": rr(x, y, 170, 60, 342, 199, 10), "body": (y >= 196) & (y < 336) & ~door & ~tyres,
                "sides": door & (x < 256), "base": tyres}
    raise KeyError(kind)


# Where each piece goes on the skeleton (x0, y0, x1, y1). The joins are shared: neck y 30, hip y 62, and a side
# tucks in to x 31 behind the body (every body is at least 42 wide).
PLACE = {
    "bear": {"top": (28, 0, 72, 33), "body": (26, 29, 74, 65), "base": (29, 61, 71, 83), "sides": (5, 29, 33, 50)},
    "robot": {"top": (33, 1, 67, 32), "body": (29, 29, 71, 65), "base": (20, 60, 80, 83), "sides": (3, 27, 32, 48)},
    "train": {"top": (33, 0, 67, 32), "body": (27, 29, 73, 65), "base": (24, 61, 76, 83), "sides": (2, 33, 33, 53)},
    "car": {"top": (32, 5, 68, 32), "body": (24, 29, 76, 65), "base": (23, 59, 77, 83), "sides": (4, 8, 32, 46)},
}


def clean(rgba):
    """Drop the take's ground shadow and the white between its legs: big pale colourless patches."""
    a = np.asarray(rgba).astype(np.int16)
    rgb, al = a[..., :3], a[..., 3]
    pale = (rgb.max(2) - rgb.min(2) < 27) & (rgb.min(2) > 100) & (al > 0)
    lab, n = ndimage.label(pale)
    if n:
        sizes = ndimage.sum(pale, lab, range(1, n + 1))
        low = ndimage.center_of_mass(pale, lab, range(1, n + 1))   # (only down by the ground: a white lamp stays)
        big = [i + 1 for i, s in enumerate(sizes) if s >= 500 and low[i][0] > 290]
        gone = ndimage.binary_dilation(np.isin(lab, big), iterations=1)
        al = np.where(gone, 0, al)
    out = a.copy(); out[..., 3] = al
    return Image.fromarray(out.astype(np.uint8), "RGBA")


def piece(im, mask):
    a = np.asarray(im).copy()
    a[..., 3] = np.where(mask, a[..., 3], 0)
    solid = a[..., 3] > 40
    a[..., 3] = np.where(solid, a[..., 3], 0)                    # (no faint haze: it would stretch the piece's box)
    lab, n = ndimage.label(solid)
    if n > 1:                                                    # only the piece: no crumbs of its neighbours
        sizes = ndimage.sum(solid, lab, range(1, n + 1))
        keep = [i + 1 for i, s in enumerate(sizes) if s >= 0.12 * sizes.max()]
        a[..., 3] = np.where(np.isin(lab, keep), a[..., 3], 0)
    p = Image.fromarray(a, "RGBA")
    return p.crop(p.getbbox())


def inked(canvas):
    """A dark line round the piece (the cut edges get one too), like the rest of the game's art."""
    al = np.asarray(canvas)[..., 3].astype(np.float32) / 255
    rim = np.clip(ndimage.gaussian_filter(ndimage.grey_dilation(al, size=(7, 7)), 0.8), 0, 1)
    back = np.zeros((H, W, 4), np.uint8); back[..., :3] = INK; back[..., 3] = (rim * 255).astype(np.uint8)
    out = Image.fromarray(back, "RGBA"); out.alpha_composite(canvas)
    return out


def place(kind, im, side=None):
    out = {}
    m = masks(kind)
    for slot in SLOTS:
        x0, y0, x1, y1 = PLACE[kind][slot]
        p = piece(im, m[slot]) if m[slot] is not None else side
        c = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        if slot == "sides":                                      # kept in shape, its inner edge on x1, and mirrored
            k = min((x1 - x0) / p.width, (y1 - y0) / p.height)
            q = p.resize((round(p.width * k * S), round(p.height * k * S)), Image.LANCZOS)
            c.alpha_composite(q, (x1 * S - q.width, round((y0 + y1) / 2 * S - q.height / 2)))
            c.alpha_composite(c.transpose(Image.FLIP_LEFT_RIGHT))
        else:
            c.alpha_composite(p.resize(((x1 - x0) * S, (y1 - y0) * S), Image.LANCZOS), (x0 * S, y0 * S))
        out[slot] = inked(c)
    return out


# The factory's props (conveyor.py --props): the chosen take of each, by the name it is saved under.
PROPS = {"tool-0": "tool-press-1", "tool-1": "tool-rivet-3", "tool-2": "tool-grip-0", "tool-3": "tool-hook-3",
         "hopper": "hopper-0", "checker": "checker-0", "bin": "bin-1"}
TEAM_HUES = {"a": 345 / 360, "b": 162 / 360}                     # ui/teamColors.ts SIDE_COLORS


def unpink(im):
    """The props are rendered on pink: drop what is left of it (the shadow, and the pink seen through a gap)."""
    a = np.asarray(im).astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    pink = ((r > 185) & (b > g + 10) & (g > 110) & (r > b)) | ((r > 228) & (g > 195) & (b > 200) & (r > g + 6))
    a[..., 3] = np.where(ndimage.binary_dilation(pink, iterations=1), 0, a[..., 3])
    return piece(Image.fromarray(a.astype(np.uint8), "RGBA"), np.ones(a.shape[:2], bool))


def rehue(im, hue):
    """The sleigh's red tub in a team's colour: only the red moves, the gold stays."""
    import colorsys
    a = np.asarray(im).astype(np.float32) / 255
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx, mn = a[..., :3].max(2), a[..., :3].min(2)
    red = (r == mx) & (mx - mn > 0.3) & (np.abs(g - b) < 0.22) & (g < 0.45)
    out = a.copy()
    for y, x in zip(*np.nonzero(red)):
        h, sat, v = colorsys.rgb_to_hsv(r[y, x], g[y, x], b[y, x])
        out[y, x, :3] = colorsys.hsv_to_rgb(hue, sat * 0.92, min(1, v * 1.12))
    return Image.fromarray((out * 255).astype(np.uint8), "RGBA")


def props(src, raw):
    for name, take in PROPS.items():
        p = unpink(Image.open(src / f"{take}.png").convert("RGBA"))
        p.save(OUT / f"{name}.webp", quality=90, exact=True); print(name, p.size)
    sl = unpink(Image.open(src / "sleigh-3.png").convert("RGBA"))
    for team, hue in TEAM_HUES.items():
        rehue(sl, hue).save(OUT / f"sleigh-{team}.webp", quality=90, exact=True)
    print("sleigh", sl.size)
    Image.open(raw / "wall-3.png").convert("RGB").save(OUT / "wall.webp", quality=78)


def main():
    if "--props" in sys.argv:                                    # python conveyor_place.py props_out_dir --props
        return props(Path(sys.argv[1]) / "cut", Path(sys.argv[1]) / "raw")
    src = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
    boxes, all_ = {}, {}
    for kind in ("bear", "robot", "train", "car"):
        im = clean(Image.open(src / f"{PICK[kind]}.png").convert("RGBA"))
        if kind == "robot":                                      # the model lettered its name plate: plain instead
            from PIL import ImageDraw
            ImageDraw.Draw(im).rounded_rectangle((217, 163, 276, 180), 4, fill=(92, 192, 214, 255))
        side = None
        if kind in SIDES_FROM:
            side = clean(Image.open(src / f"{SIDES_FROM[kind]}.png").convert("RGBA")); side = piece(side, np.ones((512, 512), bool))
        ps = place(kind, im, side); all_[kind] = ps
        boxes[kind] = []
        for slot in SLOTS:
            ps[slot].save(OUT / f"{kind}-{slot}.webp", quality=90, exact=True)
            l, t, r, b = ps[slot].getbbox()
            boxes[kind].append([round(v / S, 1) for v in (l - 4, t - 4, r - l + 8, b - t + 8)])
    rc = clean(Image.open(src / f"{PICK['raccoon']}.png").convert("RGBA")); rc = rc.crop(rc.getbbox())
    k = min(80 * S / rc.width, 78 * S / rc.height)
    rc = rc.resize((round(rc.width * k), round(rc.height * k)), Image.LANCZOS)
    c = Image.new("RGBA", (W, H), (0, 0, 0, 0)); c.alpha_composite(rc, ((W - rc.width) // 2, 82 * S - rc.height))
    c.save(OUT / "raccoon.webp", quality=90, exact=True)
    ts = ["// Written by tools/art/conveyor_place.py: where each piece's picture lies on the toy skeleton (x, y, width,",
          "// height in its 100 x 84 units), by kind and slot (base, body, sides, top). Do not edit by hand.",
          "export const PIECE_BOX: Record<string, [number, number, number, number][]> = {"]
    ts += [f"  {k}: {str(v).replace(' ', '')}," for k, v in boxes.items()] + ["};", ""]
    (ROOT / "web/src/ui/conveyorArt.ts").write_text("\n".join(ts), encoding="utf-8", newline="\n")
    if "--sheet" in sys.argv:                                   # each toy whole, then a row of creatures
        kinds = list(all_)
        order = ["base", "sides", "body", "top"]
        combos = [[k] * 4 for k in kinds] + [["car", "bear", "robot", "train"], ["bear", "robot", "car", "robot"], ["train", "car", "bear", "bear"], ["robot", "train", "train", "car"]]
        sheet = Image.new("RGBA", (4 * (W + 20), 2 * (H + 20)), (214, 178, 204, 255))
        for i, combo in enumerate(combos):                       # combo: kind of base, body, sides, top
            by = dict(zip(SLOTS, combo))
            for slot in order:
                sheet.alpha_composite(all_[by[slot]][slot], ((i % 4) * (W + 20) + 10, (i // 4) * (H + 20) + 10))
        sheet.convert("RGB").save(sys.argv[sys.argv.index("--sheet") + 1])


if __name__ == "__main__":
    main()
