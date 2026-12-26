"""The landing page's pictures (web/index.html): Flux schnell in the local ComfyUI, cut out of a plain background.

    python site.py out_dir [--seeds 4] [--only knockout,mecha]     takes of each piece + out/sheet.png
    python site.py out_dir --place knockout=2,mecha=1,...          the chosen takes into the site's folders

The pieces are the five game stickers the rules page and the wheel lacked (Nutcracker Knockout, Mecha Santa
Mayhem, Some Assembly Required, AI Art Critic, Elf Snowball Chaos), in the icons' die-cut sticker style (prompts.json's `style`).
The facts strip's phone is the app's own icon now (web/public/art/icons/phone.webp, 2026-11-28).
Game stickers are saved at 320 px into web/public/site/ (the landing page's game cards; the model's border
peeled off by normalize.py, since a card's tint shows any of it left on one side)
and at 160 px into web/public/art/icons/ (knockout.webp, mecha.webp, workshop.webp, critic2.webp, snowball.webp).
"How a night works" has no pictures of its own any more: its four panels are built in web/index.html and
web/public/site.css from the app's stickers, avatars and wheel art (the soft illustrations made here read as
too cute beside the game, 2026-11-28).
Prompts never name anyone else's characters, films or brands.
"""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw
from gen import cut, render
from normalize import peel, save

ROOT = Path(__file__).resolve().parents[2]
STICKER = json.loads((Path(__file__).parent / "prompts.json").read_text(encoding="utf-8"))["style"]
PIECES = {
    # the game stickers
    "knockout": (STICKER, "a cute wind-up toy nutcracker robot boxer in a fighting stance, wooden soldier face with a "
                          "big square jaw and a tall black hat, bright red boxing gloves raised, a brass wind-up key "
                          "sticking out of its back"),
    "mecha": (STICKER, "a giant friendly clockwork Santa robot striding forward, riveted bright red metal body, a "
                       "white metal beard, round glowing eyes, a big brass wind-up key on its back, one big boot "
                       "stepping onto a small snowy rooftop with a chimney"),
    "workshop": (STICKER, "a cheeky Christmas workshop elf from the waist up, very big head, pointy ears, a hot pink pointed hat and a mint "
                          "green jacket, grinning and hugging a big sky blue toy robot head as large as its own, a wooden hammer in one hand"),
    "critic": (STICKER, "a cute round robot art critic wearing a monocle and a little beret, holding a magnifying "
                        "glass up to a small wooden easel with a messy crayon scribble drawing on it"),
    "snowball": (STICKER, "a gleeful mischievous Christmas elf from the waist up, very big head, pointy ears, a hot pink pointed hat, a "
                          "mint green jacket, laughing and holding one huge round snowball high over its head with both hands, about "
                          "to throw it"),
}
SITE = ROOT / "web" / "public" / "site"
ICONS = ROOT / "web" / "public" / "art" / "icons"
ICON_NAME = {"knockout": "knockout", "mecha": "mecha", "workshop": "workshop", "critic": "critic2", "snowball": "snowball"}


def tight(im, pad=0.03):
    """Trimmed to what is there and squared, a little room round it."""
    im = im.crop(im.getbbox())
    side = int(max(im.size) * (1 + 2 * pad))
    sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    sq.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return sq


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


def place(out, picks):
    SITE.mkdir(parents=True, exist_ok=True)
    for pair in picks.split(","):
        name, seed = pair.split("=")
        raw = Image.open(out / "raw" / f"{name}-{seed}.png").convert("RGB")
        im = tight(cut(raw, out=1024))
        # the card art sits on a tinted card with no rim: the model's own white border and grey backing go
        big = peel(im.resize((320, 320), Image.LANCZOS))
        path = SITE / f"game-{name}.webp"
        save(big, path)
        icon = ICONS / f"{ICON_NAME[name]}.webp"
        im.resize((160, 160), Image.LANCZOS).save(icon, quality=90, method=6)
        print(f"  {icon.name}: {icon.stat().st_size // 1024} KB")
        print(f"{path.name} <- {name}={seed}: {big.size}, {path.stat().st_size // 1024} KB")


def main():
    out = Path(sys.argv[1])
    if "--place" in sys.argv:
        place(out, sys.argv[sys.argv.index("--place") + 1])
        return
    seeds = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 4
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else list(PIECES)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "cut").mkdir(parents=True, exist_ok=True)
    for name in only:
        style, subject = PIECES[name]
        for s in range(seeds):
            raw = out / "raw" / f"{name}-{s}.png"
            if not raw.exists():
                render(style.replace("{subject}", subject), 7000 + s).save(raw)
            img = Image.open(raw).convert("RGB")
            cut(img).save(out / "cut" / f"{name}-{s}.png")
            print(name, s, flush=True)
    sheet(out, only, seeds)


if __name__ == "__main__":
    main()
