"""Audit the game's pictures (web/public/art): contact sheets and measurements.

    python tools/art/audit.py <out_dir> [--only avatars,icons] [--art web/public/art]
    python tools/art/audit.py --check [--art web/public/art]      # the mechanical rules; exits 1 on a break

Sheets: one per folder (split into pages), each picture at its use size and at 3x, on white, the app's
grey (#eceef2) and a saturated colour (an avatar's own tile colour from web/src/core/avatars.ts, drawn as
the app draws it: a rounded tile with the picture at 88%; icons on pink #ff3366 and ink #0d1018).
Measurements (report.json + a printed table), per picture:
  rim      the white rim round the silhouette: its width (px, at the file's size) sampled all round the
           contour, as the distance from the edge in to the dark outline; per 16 directions; min / median /
           max and where it is thinnest; `uneven` = thinnest direction / median
  white    share of the outer 2 px band that is near-white (a sticker rim is ~1, game art ~0)
  edge     opaque pixels on each side of the canvas (content cut off by the canvas)
  fringe   share of the half-transparent edge pixels that are grey (the cut's leftover background)
  specks   pieces apart from the main one
  centre   the content's offset from the canvas centre, as a share of the canvas
  fill     the content's box as a share of the canvas (w, h)
  shadow   half-transparent dark grey pixels under the subject (a baked floor shadow)
--check fails on: a sticker whose rim is uneven (min direction < 55% of the median, or a direction with no
rim), a sticker whose rim width is off the family's target, content touching the canvas edge (stickers),
grey fringe, specks, a picture at the wrong size, a landing-page game card (web/public/site/game-*.webp) with
the model's border left on it.
"""
import json, math, re, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "web/public/art"

# How big each folder's pictures are drawn in the app (px on screen at 1x), for the "use size" column
USE = {"avatars": 40, "icons": 22, "gremlin": 96, "whack": 120, "wheel": 0.25, "ringtoss": 0.3}
SIZES = {"avatars": (256, 256), "icons": (160, 160)}
STICKERS = {"avatars", "icons"}
# the family's rim, as a share of the canvas side (normalize.py FAMILIES makes it; --check holds it)
RIM = {"avatars": 0.0234, "icons": 0.0375}
SITE_PEELED = {"game-knockout", "game-mecha", "game-workshop", "game-snowball", "game-critic"}   # web/public/site: card art, peeled
EXCEPT_SIZE = {"icons/naughty.webp": (256, 256)}     # the imp avatar reused as an icon


def tile_colours():
    src = (ROOT / "web/src/core/avatars.ts").read_text(encoding="utf-8")
    return {m[0]: m[1] for m in re.findall(r"id: '(\w+)'.*?color: '(#[0-9a-fA-F]{6})'", src)}


def hexrgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def lum(rgb):
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


DIRS = ["right", "down-right", "down", "down-left", "left", "up-left", "up", "up-right"]


def measure(path):
    im = Image.open(path).convert("RGBA")
    a = np.asarray(im).astype(np.float32)
    rgb, al = a[..., :3], a[..., 3] / 255.0
    h, w = al.shape
    solid = al > 0.5
    out = {"size": [w, h]}
    if not solid.any():
        return out | {"empty": True}
    L = lum(rgb)
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    # the dark outline: dark and opaque
    dark = solid & (L < 95)
    # silhouette edge: solid pixels with a non-solid 4-neighbour (and the canvas border counts as outside)
    pad = np.pad(solid, 1)
    inner = pad[1:-1, 1:-1] & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    boundary = solid & ~inner
    # outer 2 px band
    dist_out = ndimage.distance_transform_edt(solid)
    band = solid & (dist_out <= 2.5)
    white = band & (rgb.min(axis=2) > 215)
    out["white"] = round(float(white.sum() / max(band.sum(), 1)), 3)
    # rim width: from the edge in to the nearest dark pixel
    if dark.sum() > 20:
        d2dark = ndimage.distance_transform_edt(~dark)
        ys, xs = np.nonzero(boundary)
        cy, cx = ndimage.center_of_mass(solid)
        ang = (np.degrees(np.arctan2(ys - cy, xs - cx)) + 360) % 360       # 0 = right, 90 = down (image coords)
        rw = d2dark[ys, xs]
        sect = ((ang + 11.25) // 22.5).astype(int) % 16
        per = []
        for s in range(16):
            v = rw[sect == s]
            per.append(round(float(np.median(v)), 1) if len(v) else None)
        vals = [p for p in per if p is not None]
        med = float(np.median(rw))
        mn = min(vals)
        i = per.index(mn)
        out["rim"] = {"median": round(med, 1), "min": mn, "max": max(vals), "p10": round(float(np.percentile(rw, 10)), 1),
                      "thinnest": DIRS[(i // 2) % 8] if i % 2 == 0 else DIRS[(i // 2) % 8] + "+",
                      "uneven": round(mn / med, 2) if med > 0 else None, "dirs": per}
    # clipped by the canvas
    out["edge"] = {"top": int((al[0] > 0.12).sum()), "bottom": int((al[-1] > 0.12).sum()),
                   "left": int((al[:, 0] > 0.12).sum()), "right": int((al[:, -1] > 0.12).sum())}
    # grey fringe: a half-transparent edge pixel that is grey and much lighter than the opaque pixel just inside
    # it (the cut's background left on the edge). A grey stone or an outline's anti-aliasing is not fringe.
    semi = (al > 0.08) & (al < 0.92)
    opaque = al >= 0.92
    if opaque.any():
        iy, ix = ndimage.distance_transform_edt(~opaque, return_distances=False, return_indices=True)
        Lin = L[iy, ix]
        grey = semi & (sat < 28) & (L > 90) & (L - Lin > 60)
    else:
        grey = np.zeros_like(semi)
    out["fringe"] = round(float(grey.sum() / max(semi.sum(), 1)), 3)
    out["fringe_px"] = int(grey.sum())
    # specks: dust apart from the picture (under 0.15% of its biggest piece; stars and confetti are pieces)
    lab, n = ndimage.label(al > 0.12)
    if n > 1:
        sizes = ndimage.sum(np.ones_like(al), lab, range(1, n + 1))
        big = sizes.max()
        out["specks"] = int(sum(1 for s in sizes if s < 0.0015 * big))
        out["pieces"] = int(sum(1 for s in sizes if s >= 0.0015 * big))
    else:
        out["specks"], out["pieces"] = 0, 1
    box = Image.fromarray((al * 255).astype(np.uint8)).point(lambda v: 255 if v > 30 else 0).getbbox()
    x0, y0, x1, y1 = box
    out["fill"] = [round((x1 - x0) / w, 2), round((y1 - y0) / h, 2)]
    out["centre"] = [round(((x0 + x1) / 2 - w / 2) / w, 3), round(((y0 + y1) / 2 - h / 2) / h, 3)]
    out["pad"] = {"left": x0, "top": y0, "right": w - x1, "bottom": h - y1}
    # a baked shadow: soft dark grey under the subject (in its bottom quarter)
    soft_dark = (al > 0.05) & (al < 0.85) & (sat < 40) & (L < 120)
    bottom = np.zeros_like(solid)
    bottom[int(y0 + (y1 - y0) * 0.75):y1] = True
    out["shadow"] = int((soft_dark & bottom).sum())
    return out


def classify(folder, m):
    if m.get("empty"):
        return "empty"
    rim = m.get("rim")
    if m["white"] < 0.25:
        return "no rim"
    if not rim:
        return "other (no dark outline)"
    if rim["uneven"] is not None and (rim["uneven"] < 0.55 or rim["min"] <= 1.0):
        return "sticker, uneven rim"
    return "sticker, even rim"


# ---------------------------------------------------------------- sheets

def font(n):
    for f in ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(f, n)
        except OSError:
            pass
    return ImageFont.load_default()


def rounded_tile(side, colour):
    t = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    ImageDraw.Draw(t).rounded_rectangle([0, 0, side - 1, side - 1], radius=int(side * 0.32), fill=colour)
    return t


def on_tile(pic, side, colour):
    t = rounded_tile(side, colour)
    s = int(round(side * 0.88))
    p = pic.copy()
    p.thumbnail((s, s), Image.LANCZOS)
    t.alpha_composite(p, ((side - p.width) // 2, (side - p.height) // 2))
    return t


def scaled(pic, use):
    if isinstance(use, float):
        return pic.resize((max(1, int(pic.width * use)), max(1, int(pic.height * use))), Image.LANCZOS)
    k = use / max(pic.size)
    return pic.resize((max(1, round(pic.width * k)), max(1, round(pic.height * k))), Image.LANCZOS)


def cell(folder, name, pic, tiles):
    """One picture: [use size on 3 backgrounds] + [3x on the same three], labelled."""
    use = USE.get(folder, 0.5)
    small = scaled(pic, use)
    big = scaled(pic, max(small.size) * 3) if not isinstance(use, float) else pic.resize((int(pic.width * use * 3), int(pic.height * use * 3)), Image.LANCZOS)
    if folder == "avatars":
        sat = hexrgb(tiles.get(name, "#ff3366"))
        bgs = [(255, 255, 255), (0xec, 0xee, 0xf2), sat]
    elif folder == "icons":
        bgs = [(255, 255, 255), (0xec, 0xee, 0xf2), (0xff, 0x33, 0x66), (0x0d, 0x10, 0x18)]
    else:
        bgs = [(255, 255, 255), (0xec, 0xee, 0xf2), (0x0d, 0x10, 0x18)]
    g = 8
    bw = max(big.width, 60) + g
    sw = max(small.width, 30) + g
    H = 22 + max(big.height, small.height) + g
    W = len(bgs) * (sw + bw) + g
    c = Image.new("RGB", (W, H), (200, 202, 208))
    d = ImageDraw.Draw(c)
    d.text((4, 2), name, fill=(13, 16, 24), font=font(14))
    x = g
    for i, bg in enumerate(bgs):
        for im, cw in ((small, sw), (big, bw)):
            box = Image.new("RGBA", (cw - g, H - 22 - g), bg + (255,))
            if folder == "avatars" and i == 2:
                # the app's real tile: a rounded square of the avatar's colour on the grey page
                box = Image.new("RGBA", box.size, (0xec, 0xee, 0xf2, 255))
                t = on_tile(pic, max(im.size), bg + (255,))
                box.alpha_composite(t, ((box.width - t.width) // 2, (box.height - t.height) // 2))
            else:
                box.alpha_composite(im, ((box.width - im.width) // 2, (box.height - im.height) // 2))
            c.paste(box.convert("RGB"), (x, 22))
            x += cw
    return c


def sheets(folder, files, out, tiles, per_page=8, tag=""):
    cells = [cell(folder, f.stem, Image.open(f).convert("RGBA"), tiles) for f in files]
    paths = []
    for p in range(0, len(cells), per_page):
        chunk = cells[p:p + per_page]
        W = max(c.width for c in chunk)
        H = sum(c.height for c in chunk) + 4 * len(chunk)
        sheet = Image.new("RGB", (W, H), (120, 124, 132))
        y = 0
        for c in chunk:
            sheet.paste(c, (0, y))
            y += c.height + 4
        path = out / f"{folder}{tag}-{p // per_page + 1}.png"
        sheet.save(path)
        paths.append(path)
    return paths


def files_of(art, folder):
    return sorted((art / folder).glob("*.webp"))


def table(rows):
    print(f"{'picture':28} {'class':22} {'white':>5} {'rim med/min/max':>16} {'thin':>11} {'uneven':>6} {'fringe':>6} {'specks':>6} {'edge(tblr)':>14} {'fill':>10} {'shadow':>6}")
    for k, m, cl in rows:
        r = m.get("rim") or {}
        e = m.get("edge", {})
        print(f"{k:28} {cl:22} {m.get('white', 0):5.2f} {str(r.get('median', '-')) + '/' + str(r.get('min', '-')) + '/' + str(r.get('max', '-')):>16} "
              f"{r.get('thinnest', '-'):>11} {str(r.get('uneven', '-')):>6} {m.get('fringe', 0):6.2f} {m.get('specks', 0):6} "
              f"{'%d,%d,%d,%d' % (e.get('top', 0), e.get('bottom', 0), e.get('left', 0), e.get('right', 0)):>14} {str(m.get('fill')):>10} {m.get('shadow', 0):6}")


def check(art):
    bad = []
    for folder in sorted(p.name for p in art.iterdir() if p.is_dir()):
        for f in files_of(art, folder):
            key = f"{folder}/{f.name}"
            m = measure(f)
            want = EXCEPT_SIZE.get(key, SIZES.get(folder))
            if want and tuple(m["size"]) != want:
                bad.append(f"{key}: size {m['size']} (want {list(want)})")
            if m.get("specks"):
                bad.append(f"{key}: {m['specks']} stray specks")
            if m.get("fringe_px", 0) > max(40, 0.004 * m["size"][0] * m["size"][1]):
                bad.append(f"{key}: grey fringe ({m['fringe_px']} px)")
            if folder in STICKERS:
                e = m["edge"]
                if any(e.values()):
                    bad.append(f"{key}: touches the canvas edge {e}")
                r = m.get("rim")
                if m["white"] < 0.6 or not r:
                    bad.append(f"{key}: no white sticker rim (white {m['white']})")
                else:
                    target = RIM[folder] * m["size"][0]
                    if r["uneven"] is None or r["uneven"] < 0.55 or r["min"] < 0.4 * target:
                        bad.append(f"{key}: uneven rim (min {r['min']} at {r['thinnest']}, median {r['median']})")
                    if not (0.6 * target <= r["median"] <= 1.6 * target):
                        bad.append(f"{key}: rim {r['median']} px, the family's is {target:.1f}")
            elif m.get("white", 0) > 0.5 and folder in ("gremlin", "whack") and not f.stem.startswith("hole"):
                bad.append(f"{key}: a white rim on game art (white {m['white']})")
    # the landing page's game cards (tools/art/site.py): no rim, so none of the model's border or backing may be left
    for f in sorted((art.parent / "site").glob("game-*.webp")):
        if f.stem in SITE_PEELED and measure(f).get("fringe_px", 0) > 40:
            bad.append(f"site/{f.name}: the model's border is still on it (grey fringe {measure(f)['fringe_px']} px)")
    for b in bad:
        print("FAIL", b)
    print(f"{len(bad)} problem(s)")
    return 1 if bad else 0


def compare(out, folder, dirs, names=None, per_page=6):
    """Before / after: each picture from each dir in a row (big on white, grey, its tile / pink, ink; and at
    use size on the tile), one row per picture. dirs: [(label, path)]."""
    tiles = tile_colours()
    files = sorted(Path(dirs[0][1]).glob("*.webp"))
    if names:
        files = [f for f in files if f.stem in names]
    use = USE.get(folder, 40)
    use = use if isinstance(use, int) else 96            # scale-based folders: a 96 px thumbnail
    rows = []
    for f in files:
        pics = [(lab, Image.open(Path(d) / f.name).convert("RGBA")) for lab, d in dirs if (Path(d) / f.name).exists()]
        sat = hexrgb(tiles.get(f.stem, "#ff3366")) if folder == "avatars" else (0xff, 0x33, 0x66)
        B = 132
        bgs = [(255, 255, 255), (0xec, 0xee, 0xf2), sat, (0x0d, 0x10, 0x18)]
        W = len(pics) * (len(bgs) * (B + 4) + use * 2 + 24) + 10
        row = Image.new("RGB", (W, B + 26), (200, 202, 208))
        d = ImageDraw.Draw(row)
        x = 6
        for lab, p in pics:
            d.text((x, 2), f"{f.stem}  [{lab}]", fill=(13, 16, 24), font=font(13))
            for i, bg in enumerate(bgs):
                box = Image.new("RGBA", (B, B), bg + (255,))
                if folder == "avatars" and i == 2:
                    box = Image.new("RGBA", (B, B), (0xec, 0xee, 0xf2, 255))
                    box.alpha_composite(on_tile(p, B, bg + (255,)))
                else:
                    q = p.copy(); q.thumbnail((B - 6, B - 6), Image.LANCZOS)
                    box.alpha_composite(q, ((B - q.width) // 2, (B - q.height) // 2))
                row.paste(box.convert("RGB"), (x, 22)); x += B + 4
            for bg in (sat, (0x0d, 0x10, 0x18)):
                box = Image.new("RGBA", (use + 8, use + 8), (0xec, 0xee, 0xf2, 255) if folder == "avatars" else bg + (255,))
                if folder == "avatars":
                    box.alpha_composite(on_tile(p, use, bg + (255,)), (4, 4))
                else:
                    q = scaled(p, use); box.alpha_composite(q, (4 + (use - q.width) // 2, 4 + (use - q.height) // 2))
                row.paste(box.convert("RGB"), (x, 22 + (B - use) // 2)); x += use + 12
            x += 14
        rows.append(row)
    paths = []
    for p in range(0, len(rows), per_page):
        chunk = rows[p:p + per_page]
        sheet = Image.new("RGB", (max(r.width for r in chunk), sum(r.height + 4 for r in chunk)), (110, 114, 122))
        y = 0
        for r in chunk:
            sheet.paste(r, (0, y)); y += r.height + 4
        path = Path(out).with_name(f"{Path(out).stem}-{p // per_page + 1}.png")
        sheet.save(path); paths.append(path); print("sheet", path)
    return paths


def main():
    argv = sys.argv[1:]
    if argv and argv[0] == "--compare":
        # audit.py --compare <out.png> <folder> label=dir label=dir ... [--names a,b]
        names = argv[argv.index("--names") + 1].split(",") if "--names" in argv else None
        rest = [a for a in argv[3:] if "=" in a]
        compare(argv[1], argv[2], [tuple(a.split("=", 1)) for a in rest], names)
        return
    art = Path(argv[argv.index("--art") + 1]) if "--art" in argv else ART
    if "--check" in argv:
        sys.exit(check(art))
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    only = argv[argv.index("--only") + 1].split(",") if "--only" in argv else None
    tag = argv[argv.index("--tag") + 1] if "--tag" in argv else ""
    tiles = tile_colours()
    report, rows = {}, []
    for folder in sorted(p.name for p in art.iterdir() if p.is_dir()):
        if only and folder not in only:
            continue
        fs = files_of(art, folder)
        for f in fs:
            m = measure(f)
            cl = classify(folder, m)
            m["class"] = cl
            report[f"{folder}/{f.name}"] = m
            rows.append((f"{folder}/{f.stem}", m, cl))
        for p in sheets(folder, fs, out, tiles, per_page=8 if folder in ("avatars", "icons", "gremlin", "whack") else 4, tag=tag):
            print("sheet", p)
    (out / f"report{tag}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    table(rows)


if __name__ == "__main__":
    main()
