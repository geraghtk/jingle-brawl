"""Make the game's pictures follow one rule per family (docs/DESIGN.md, "Art and icons").

    python tools/art/normalize.py all <art_dir> [<out_art_dir>]   # every family by its rule (FAMILIES, OVERRIDES)
    python tools/art/normalize.py sticker <in.webp|dir> <out_dir> [--rim 0.0234] [--fill 0.94] [--peel 22] [--dark-l 0.38]
    python tools/art/normalize.py peel    <in.webp|dir> <out_dir> [--peel 22]     # strip the model's rim, keep no rim
    python tools/art/normalize.py defringe <in.webp|dir> <out_dir>                 # game art: clean edge colours only

sticker  (avatars, icons): find the true subject (everything inside and including the dark outline), strip
         whatever the image model left round it (its own white sticker border, the grey offset "backing"
         that shows as a crescent on one side, grey fringe from the cut), then give it OUR rim: the
         silhouette dilated by `rim` x the canvas side, white, smooth, round joins, the same all the way
         round. Re-centred, scaled so the rimmed sticker's longer side is `fill` x the canvas, saved at the
         same size. Defaults per family: avatars (256 px) rim 0.0234 (6 px), icons (160 px) 0.0375 (6 px):
         about 0.8 px at their use sizes (an avatar's picture is ~35 px on a 40 px tile, an icon ~22 px).
peel     the same subject, no rim added: the outline's outer edge is un-mixed from the white it was drawn
         against, so it is anti-aliased onto transparency (the Gremlin).
defringe (game art): every half-transparent edge pixel takes the colour of the nearest opaque pixel (the
         cut's grey background no longer tints the edge); alpha is kept, so the picture's size, place and
         measured points do not move.

How the subject is found (at 4x, premultiplied): `dark` = opaque pixels darker than the outline threshold;
closed outlines are filled (`binary_fill_holes(closing(dark))`), so a white subject inside a dark outline
(a snowman, a beard, an envelope) is kept whole; then everything light grey / white that the outside can
reach within `peel` px (at the file's size) is the model's border and goes. A subject is the union of the
two. Small specks apart from it go.
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

K = 4                      # work at 4x for smooth edges


def to_f(im):
    return np.asarray(im.convert("RGBA")).astype(np.float32) / 255.0


def resize_premul(a, size):
    """Resize an RGBA float array without the transparent pixels' colour bleeding into the edge."""
    al = a[..., 3:4]
    pm = np.concatenate([a[..., :3] * al, al], axis=2)
    out = np.stack([np.asarray(Image.fromarray(pm[..., c]).resize(size, Image.LANCZOS)) for c in range(4)], axis=2)
    out = np.clip(out, 0, 1)
    al2 = out[..., 3:4]
    rgb = np.where(al2 > 1e-4, out[..., :3] / np.maximum(al2, 1e-4), 0)
    return np.concatenate([np.clip(rgb, 0, 1), al2], axis=2)


def lum(rgb):
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


ROOT = Path(__file__).resolve().parents[2]
# Each family's rule (docs/DESIGN.md). rim and fill are shares of the canvas side.
FAMILIES = {
    "avatars": ("sticker", {"rim": 0.0234, "fill": 0.94}),
    "icons": ("sticker", {"rim": 0.0375, "fill": 0.94}),
    "gremlin": ("peel", {}),
    "whack": ("peel", {}),                     # the pop-ups: the model's white border left speckles outside the outline
    "towers": ("defringe", {}),                # measured art (anchored at its bottom edge): alpha, size and place kept
    "wheel": ("defringe", {}),                 # rim.json and the pointer's tip are measured: alpha kept
    "ringtoss": ("defringe", {}),              # pegs are measured on the reindeer: alpha kept
}
# Pictures that need their own numbers (review these by eye after any change)
OVERRIDES = {
    "icons/rps.webp": {"dark_l": 0.62},        # the sheet of paper is outlined in dark grey, not black
    "whack/hole-back.webp": {"mode": "defringe"},   # white snow by design: only clean the edge colours
    "whack/hole-front.webp": {"mode": "defringe"},
    "whack/mallet.webp": {"mode": "defringe"},      # Blender render: clean already
    "ringtoss/reindeer.webp": {"dust": True},       # a broken ring of dust where its floor shadow was painted out
}


def subject_of(a, peel_px, dark_l=0.38, gap=3):
    """The true subject's mask (at a's resolution): inside and including the dark outline."""
    rgb, al = a[..., :3], a[..., 3]
    solid = al > 0.5
    L = lum(rgb)
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    dark = solid & (L < dark_l)
    closed = ndimage.binary_closing(dark, structure=disk(gap * K // 2 + 1), iterations=1)
    inside = ndimage.binary_fill_holes(closed) & solid
    light = solid & (sat < 0.16) & (L > 0.42)               # white border, grey backing, grey fringe
    # the outside, grown through light pixels for at most peel_px (geodesic)
    reach = ndimage.binary_dilation(~solid, iterations=int(peel_px * K), mask=light | ~solid)
    peeled = reach & light & ~inside
    subj = (solid & ~peeled) | inside
    subj = ndimage.binary_opening(subj, structure=disk(K))  # the last hairline of a crescent
    subj = ndimage.binary_fill_holes(subj)
    lab, n = ndimage.label(subj)
    if n > 1:
        sizes = ndimage.sum(subj, lab, range(1, n + 1))
        subj = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s >= 0.004 * sizes.max()])
    return subj, inside, dark


def soft(mask, sigma):
    return np.clip(ndimage.gaussian_filter(mask.astype(np.float32), sigma), 0, 1)


def over_white(rgb, al):
    return rgb * al[..., None] + (1 - al[..., None])


def place(a, out, fill):
    """Crop to the content, scale so its longer side is fill x out, centre on an out x out canvas."""
    ys, xs = np.nonzero(a[..., 3] > 0.01)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    c = a[y0:y1, x0:x1]
    k = fill * out / max(c.shape[:2])
    w, h = max(1, round(c.shape[1] * k)), max(1, round(c.shape[0] * k))
    small = resize_premul(c, (w, h))
    canvas = np.zeros((out, out, 4), np.float32)
    ox, oy = (out - w) // 2, (out - h) // 2
    canvas[oy:oy + h, ox:ox + w] = small
    return canvas


def sticker(im, rim=0.0234, fill=0.94, peel=22, dark_l=0.38):
    out = im.width
    a = resize_premul(to_f(im), (im.width * K, im.height * K))
    subj, inside, dark = subject_of(a, peel, dark_l)
    rgb, al = a[..., :3], a[..., 3]
    col = over_white(rgb, al)                                 # the source was drawn against white: half-cut edge pixels go to white
    a_s = soft(subj, 0.6 * K)
    a_s = np.minimum(a_s, soft(ndimage.binary_dilation(subj, iterations=K // 2), 0.4 * K))
    # our rim: the silhouette grown by R (Euclidean distance: round joins), anti-aliased. R is set against
    # the final scale: s = fill*out*K / (side + 2R) and R*s must be rim*out*K, so R = rim*side / (fill - 2*rim)
    ys, xs = np.nonzero(subj)
    side = max(ys.max() - ys.min(), xs.max() - xs.min()) + 1
    R = rim * side / (fill - 2 * rim)
    d = ndimage.distance_transform_edt(~subj)
    a_r = soft(d <= R, 0.5 * K)
    rgb_o = col * a_s[..., None] + (1 - a_s[..., None])      # the subject over the white rim
    al_o = np.maximum(a_r, a_s)
    res = np.concatenate([rgb_o, al_o[..., None]], axis=2)
    return to_img(place_down(res, out, fill))


def place_down(a, out, fill):
    big = place(a, out * K, fill)
    return resize_premul(big, (out, out))


def to_img(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8), "RGBA")


def peel(im, peel_px=22, keep_frame=True, dark_l=0.38):
    """The subject with the model's border stripped and no rim: the outline's edge un-mixed from white."""
    w, h = im.size
    a = resize_premul(to_f(im), (w * K, h * K))
    subj, inside, dark = subject_of(a, peel_px, dark_l)
    rgb, al = a[..., :3], a[..., 3]
    col = over_white(rgb, al)
    a_s = soft(subj, 0.5 * K)
    # un-mix the outermost band: a pixel that is outline blended with white gets alpha from its darkness
    band = subj & (ndimage.distance_transform_edt(subj) <= 2.5 * K)
    L = lum(col)
    near_dark = ndimage.distance_transform_edt(~dark, return_distances=False, return_indices=True)
    ref = col[near_dark[0], near_dark[1]]
    Lr = lum(ref)
    cover = np.clip((1 - L) / np.maximum(1 - Lr, 0.05), 0, 1)
    whiteish = band & (L > Lr + 0.08) & ((col.max(axis=2) - col.min(axis=2)) < 0.2)
    a_s = np.where(whiteish, np.minimum(a_s, cover), a_s)
    col = np.where(whiteish[..., None], ref, col)
    # the soft edge reaches a little past the mask: those pixels take the nearest subject pixel's colour
    iy, ix = ndimage.distance_transform_edt(~subj, return_distances=False, return_indices=True)
    col = np.where(subj[..., None], col, col[iy, ix])
    res = np.concatenate([col, a_s[..., None]], axis=2)
    if keep_frame:                                            # same size and place: the art may be measured
        return to_img(decontaminate(resize_premul(res, (w, h))))
    return to_img(res)


def decontaminate(a):
    """A half-transparent edge pixel that is grey and much lighter than the opaque pixel just inside it is the
    cut's background or the model's white border mixed in: it takes the inside pixel's colour (alpha kept)."""
    rgb, al = a[..., :3], a[..., 3]
    opaque = al >= 0.92
    if not opaque.any():
        return a
    iy, ix = ndimage.distance_transform_edt(~opaque, return_distances=False, return_indices=True)
    inner = rgb[iy, ix]
    L, Lin = lum(rgb), lum(inner)
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    bad = (al > 0.02) & ~opaque & (sat < 0.12) & (L - Lin > 0.2)
    out = a.copy()
    out[..., :3] = np.where(bad[..., None], inner, rgb)
    return out


def defringe(im, dust=False):
    a = to_f(im)
    if dust:                                   # pieces under 0.15% of the biggest one go
        lab, n = ndimage.label(a[..., 3] > 0.12)
        if n > 1:
            sizes = ndimage.sum(np.ones(lab.shape), lab, range(1, n + 1))
            small = np.isin(lab, [i + 1 for i, v in enumerate(sizes) if v < 0.0015 * sizes.max()])
            keep = (lab > 0) & ~small
            gone = ndimage.binary_dilation(small, iterations=2) & ~ndimage.binary_dilation(keep, iterations=1)
            a[..., 3] = np.where(gone | small, 0, a[..., 3])
    al = a[..., 3]
    opaque = al > 0.92
    if not opaque.any():
        return im
    idx = ndimage.distance_transform_edt(~opaque, return_distances=False, return_indices=True)
    rgb = a[..., :3].copy()
    edge = (al > 0) & ~opaque
    rgb[edge] = a[..., :3][idx[0], idx[1]][edge]
    rgb[al == 0] = 0
    return to_img(np.concatenate([rgb, al[..., None]], axis=2))


def run(mode, im, **kw):
    if mode == "sticker":
        return sticker(im, **kw)
    if mode == "peel":
        return peel(im, **{("peel_px" if k == "peel" else k): v for k, v in kw.items() if k in ("peel", "dark_l")})
    if mode == "defringe":
        return defringe(im, dust=kw.get("dust", False))
    sys.exit(f"unknown mode {mode}")


def save(im, path):
    im.save(path, "WEBP", quality=90, alpha_quality=100, method=6)   # lossy colour, exact alpha: about the old files' size


def main():
    if sys.argv[1] == "all":
        # python normalize.py all <src_art_dir> [<dst_art_dir>]: every family by its rule (in place when no dst)
        src = Path(sys.argv[2])
        dst = Path(sys.argv[3]) if len(sys.argv) > 3 else src
        for folder, (mode, kw) in FAMILIES.items():
            (dst / folder).mkdir(parents=True, exist_ok=True)
            for f in sorted((src / folder).glob("*.webp")):
                if Image.open(f).mode != "RGBA":
                    continue                           # an opaque backdrop (towers/field, ringtoss/backdrop): nothing to cut
                im = Image.open(f).convert("RGBA")
                k = dict(kw)                           # icons/naughty.webp (the imp at 256 px) takes the icons' rim too
                k.update(OVERRIDES.get(f"{folder}/{f.name}", {}))
                m = k.pop("mode", mode)
                save(run(m, im, **k), dst / folder / f.name)
                print(m, f"{folder}/{f.name}", flush=True)
        return
    mode, src, dst = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    argv = sys.argv[4:]
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("*.webp")) if src.is_dir() else [src]
    only = argv[argv.index("--only") + 1].split(",") if "--only" in argv else None
    for f in files:
        if only and f.stem not in only:
            continue
        kw = {k[2:].replace("-", "_"): float(argv[argv.index(k) + 1]) for k in ("--rim", "--fill", "--peel", "--dark-l") if k in argv}
        kw.update(OVERRIDES.get(f"{src.name}/{f.name}", {}) if src.is_dir() else {})
        kw.pop("mode", None)
        save(run(mode, Image.open(f).convert("RGBA"), **kw), dst / f.name)
        print(mode, f.name, flush=True)


if __name__ == "__main__":
    main()
