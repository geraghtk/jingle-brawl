"""The duel wheel's trim (web/public/art/wheel/): Flux schnell in the local ComfyUI, in the games' flat 2D look
(as towers.py). The slices, labels and pegs are drawn by the app (ui/DuelWheel.tsx) so they are exact for any
number of games; these are the fixed pieces laid over them.

    python wheel.py out_dir [--seeds 6] [--only rim,cap]     takes of each piece + a contact sheet (sheet.png)
    python wheel.py out_dir --place rim=2,cap=0,pointer=3    the chosen takes into web/public/art/wheel

`rim` is cut to a true ring: the outside by flood fill, the inside by the largest plain disc found round the
picture's middle, both then forced to circles about one centre, so it sits exactly on the app's drawn wedges.
`rim.json` beside it records the hole's size as a share of the picture (the app sizes the slices from it).
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from gen import cut, render

STYLE = ("A flat vector cartoon illustration of {subject}. Clean bold shapes, thick dark outline, smooth soft cel "
         "shading, bright friendly colors, simple and polished like a modern mobile game asset. A single object, "
         "centered, whole and fully inside the picture. No sticker border, no white rim. Isolated on a "
         "plain solid flat medium grey background, no ground, no shadow, no text, no letters, no numbers.")
PIECES = {
    "rim": "a big perfectly round circular ring frame seen exactly from the front, like the outer rim of a carnival "
           "prize wheel: a thick hoop painted in red and white candy cane stripes with a thin gold edge and evenly "
           "spaced round gold studs, the large middle of the ring completely empty and filled with the same plain "
           "grey as the background, nothing inside the ring",
    "rim-gold": "a big perfectly round circular ring frame seen exactly from the front, like the outer rim of a "
                "carnival prize wheel: a thick glossy dark navy hoop with a gold edge and evenly spaced round warm "
                "glowing light bulbs all the way round, the large middle of the ring completely empty and filled "
                "with the same plain grey as the background, nothing inside the ring",
    "cap": "a round glossy medallion button seen exactly from the front, a bright red poker chip with a white "
           "snowflake in the middle and a gold edge, perfectly circular",
    "cap-star": "a round glossy gold medallion button seen exactly from the front with a big white five-pointed star "
                "in the middle on a bright red disc, a thick gold edge, perfectly circular",
    "pointer": "a single chunky pointer arrow for a prize wheel seen exactly from the front, pointing straight down, "
               "shaped like a fat teardrop pin, bright red with a gold edge and a small gold ball at its top",
    "pointer-holly": "a single chunky pointer for a prize wheel seen exactly from the front, pointing straight "
                     "down: a fat downward gold arrowhead with a sprig of two green holly leaves and three red "
                     "berries at its top",
}
OUT = Path(__file__).resolve().parents[2] / "web" / "public" / "art" / "wheel"
SIZE = {"rim": 1024, "cap": 256, "pointer": 256}


def ring(img):
    """A drawn hoop on grey, as a true ring: (rgba, hole radius / outer radius)."""
    a = np.asarray(img).astype(np.int16)
    h, w = a.shape[:2]
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = np.median(border, axis=0)
    near = np.abs(a - bg).max(axis=2) <= 30
    lab, _ = ndimage.label(near)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    outside = np.isin(lab, list(edge))
    solid = ~outside
    ys, xs = np.nonzero(solid)
    # the hole: the plain region in the middle. Its centroid is the ring's centre (the bounding box is not: Flux
    # likes to put a floor shadow under the hoop), and the hoop's width, never its height, gives the outside
    mid = lab[int((ys.min() + ys.max()) / 2), int((xs.min() + xs.max()) / 2)]
    if not mid or mid in edge:
        raise ValueError("the middle of the ring is not empty")
    hole = lab == mid
    cy, cx = ndimage.center_of_mass(hole)
    r_out = min(cx - xs.min(), xs.max() - cx)
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(yy - cy, xx - cx)
    r_in = dist[~hole & (dist < r_out)].min() if (~hole & (dist < r_out)).any() else 0
    # true circles: trim a little into the paint on both edges so no grey fringe is left
    keep = (dist <= r_out - 2) & (dist >= r_in + 2)
    alpha = ndimage.gaussian_filter(keep.astype(np.float32), 0.8)
    rgba = np.dstack([np.asarray(img), (np.clip(alpha, 0, 1) * 255).astype(np.uint8)])
    im = Image.fromarray(rgba, "RGBA").crop((int(cx - r_out), int(cy - r_out), int(cx + r_out) + 1, int(cy + r_out) + 1))
    return im, float((r_in + 2) / (r_out - 2))


def alone(img):
    """The one object in the picture, without the floor shadow Flux adds under it: (rgba, None)."""
    a = np.asarray(img).astype(np.int16)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    near = np.abs(a - np.median(border, axis=0)).max(axis=2) <= 28
    lab, n = ndimage.label(~ndimage.binary_dilation(near, iterations=1))
    if n > 1:                                                    # paint out everything but the biggest piece
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        keep = lab == (int(np.argmax(sizes)) + 1)
        keep = ndimage.binary_dilation(keep, iterations=3)
        img = Image.fromarray(np.where(keep[..., None], np.asarray(img), np.median(border, axis=0).astype(np.uint8)).astype(np.uint8))
    return cut(img), None


def tight(im, colourful=False):
    """Trimmed to what is really there and squared again. `colourful`: grey (a leftover shadow) goes too."""
    a = np.asarray(im).copy()
    solid = a[..., 3] > 60
    if colourful:
        rgb = a[..., :3].astype(np.int16)
        sat = rgb.max(axis=2) - rgb.min(axis=2)
        lab, n = ndimage.label(ndimage.binary_fill_holes(solid & (sat > 45)))
        if n:
            sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
            solid = ndimage.binary_dilation(lab == (int(np.argmax(sizes)) + 1), iterations=2) & solid
    a[..., 3] = np.where(solid, a[..., 3], 0)
    im = Image.fromarray(a, "RGBA")
    im = im.crop(im.getbbox())
    side = int(max(im.size) * 1.04)
    sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    sq.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return sq


def piece(name, img):
    return ring(img) if name.startswith("rim") else alone(img)


def sheet(out, names, seeds):
    cell = 256
    im = Image.new("RGB", (cell * seeds, (cell + 22) * len(names)), (238, 240, 244))
    d = ImageDraw.Draw(im)
    for r, n in enumerate(names):
        for s in range(seeds):
            p = out / "cut" / f"{n}-{s}.png"
            if not p.exists():
                continue
            t = Image.open(p).convert("RGBA")
            t.thumbnail((cell - 12, cell - 12))
            im.paste(t, (s * cell + (cell - t.width) // 2, r * (cell + 22) + 22 + (cell - t.height) // 2), t)
            d.text((s * cell + 6, r * (cell + 22) + 4), f"{n}={s}", fill=(20, 24, 32))
    im.save(out / "sheet.png")


def main():
    out = Path(sys.argv[1])
    if "--place" in sys.argv:
        OUT.mkdir(parents=True, exist_ok=True)
        for pair in sys.argv[sys.argv.index("--place") + 1].split(","):
            name, seed = pair.split("=")
            kind = name.split("-")[0]
            im, hole = piece(name, Image.open(out / "raw" / f"{name}-{seed}.png").convert("RGB"))
            if hole is None:
                im = tight(im, colourful=kind == "cap")
            im = im.resize((SIZE[kind], SIZE[kind]), Image.LANCZOS)
            im.save(OUT / f"{kind}.webp", quality=90, method=6)
            if hole is not None:
                (OUT / f"{kind}.json").write_text(json.dumps({"hole": round(hole, 4)}) + "\n", encoding="utf-8")
            print(kind, "<-", name, seed, im.size, "" if hole is None else f"hole {hole:.3f}")
        return
    seeds = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 6
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else list(PIECES)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "cut").mkdir(parents=True, exist_ok=True)
    for name in only:
        for s in range(seeds):
            raw = out / "raw" / f"{name}-{s}.png"
            if not raw.exists():
                render(STYLE.replace("{subject}", PIECES[name]), 7000 + s).save(raw)
            try:
                piece(name, Image.open(raw).convert("RGB"))[0].save(out / "cut" / f"{name}-{s}.png")
            except ValueError as e:
                print(name, s, "skipped:", e, flush=True)
                continue
            print(name, s, flush=True)
    sheet(out, only, seeds)


if __name__ == "__main__":
    main()
