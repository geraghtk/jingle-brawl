"""The Great Gift Conveyor's toys in the game's flat 2D look (Flux schnell in the local ComfyUI).

    python conveyor.py out_dir [--seeds 6] [--only bear,robot] [--pick 0,3]

Each toy is rendered whole, seen from the front in a spread pose (so its top, body, sides and base can be cut
apart: conveyor_place.py). Raw takes go to out/raw, cut-outs to out/cut and a labelled sheet to out/sheet.png.
"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw
from gen import cut, render

STYLE = ("A flat vector cartoon illustration of {subject}. Clean bold simple shapes, thick dark outline, smooth soft "
         "cel shading, bright friendly colors, polished like a modern mobile game. Seen exactly straight from the "
         "front, perfectly symmetrical, centered, the whole toy inside the picture with space around it. No sticker "
         "border, no white rim, no frame. Isolated on a plain solid flat medium grey background, no shadow, no "
         "ground, no text, no letters.")
WHO = {
    "bear": "a chubby plush teddy bear toy standing upright, both short arms stretched straight out sideways to the "
            "left and right, two stubby legs, a big round head with two round ears, honey brown fur, a cream tummy "
            "patch, cream muzzle and paw pads, a happy little face",
    "robot": "a retro tin toy robot standing upright, a boxy square head with a small antenna and a visor with two "
             "round eyes, a boxy chest with a panel of coloured buttons, both arms stretched straight out sideways "
             "to the left and right ending in pincer claws, and instead of legs one wide tank tread base, light "
             "steel blue",
    "train": "the front of a cute toy steam locomotive seen exactly head-on from the front, like a face-on portrait: "
             "one tall funnel chimney on top, a big round red boiler front with a golden ring and a lamp, a red "
             "cowcatcher grille at the bottom, and its two front wheels seen edge-on as narrow upright dark wheels "
             "standing on the ground at the bottom left and bottom right. No side view, no round spoked wheels",
    "piston": "one single chunky toy steam engine piston: a short fat horizontal red cylinder with golden bands, a "
              "steel rod sticking out of its left end, and a small white puff of steam at the tip of the rod, seen "
              "from the side",
    "car": "a chunky yellow toy car seen head-on from the front, a rounded roof with a windscreen on top, a wide "
           "body with two round headlights and a grille, both side doors swung wide open sticking out to the left "
           "and to the right like wings, two fat black tyres at the bottom",
    "raccoon": "a mischievous little raccoon sitting upright, a black bandit mask, a striped tail curling up at "
               "one side, grey fur, a cheeky grin, little paws held together",
}

# The factory the toys ride through: each a cut-out, but the wall (a wide, quiet picture behind everything).
PROP = ("A flat vector cartoon illustration of {subject}. Clean bold simple shapes, thick dark outline, smooth soft cel "
        "shading, polished like a modern mobile game. Seen straight from the front, centered, the whole thing inside "
        "the picture with space around it. No sticker border, no white rim, no frame. Isolated on a plain solid flat "
        "light pink background, no shadow, no ground, no text, no letters, no numbers.")
PROPS = {
    "tool-press": "a factory stamping press head hanging down on a short steel piston rod from the top edge: a wide flat "
                  "round rubber stamp pad at the bottom, steel grey and yellow",
    "tool-rivet": "a factory riveting gun head hanging down on a short steel rod from the top edge: a chunky yellow and "
                  "steel grey nozzle pointing straight down",
    "tool-grip": "a factory robot gripper hanging down on a short steel rod from the top edge: a two-finger mechanical "
                 "claw pointing down, open, steel grey with yellow joints",
    "tool-hook": "a small factory crane hook hanging down on a short chain from the top edge: a steel hook with a "
                 "yellow and black striped pulley block",
    "hopper": "a chunky boxy toy factory machine, navy blue steel plates with rivets, a wide funnel on top, a round "
              "pressure gauge, a few pipes and a small chimney, a blank yellow name plate on its front",
    "checker": "a chunky boxy toy factory inspection machine, navy blue steel plates with rivets, a big round glass "
               "lens like one eye on its front, a small satellite dish on top, a blank yellow name plate",
    "sleigh": "an empty Christmas sleigh seen exactly from the side, a deep red tub with golden trim and a curled front, "
              "on two golden curled runners",
    "bin": "an open steel factory scrap bin on little wheels, dented, grey blue, seen from the front",
}
WALL = ("A flat vector cartoon background of the inside wall of a cosy toy workshop, seen straight on: wooden wall "
        "panels, a long shelf with a few simple toy boxes, two small round frosted windows, some pipes and a row of "
        "cog wheels. Very pale, washed out, low contrast, muted pastel grey blue, soft and quiet, nothing bold, "
        "empty, no people, no characters, no text, no letters.")


def wide(prompt, seed, w, h):
    import json, io as _io, time
    from gen import workflow, call
    wf = workflow(prompt, seed); wf["4"]["inputs"].update(width=w, height=h)
    pid = json.loads(call("/prompt", {"prompt": wf}))["prompt_id"]
    while True:
        hist = json.loads(call(f"/history/{pid}"))
        if pid in hist and hist[pid].get("outputs"):
            img = hist[pid]["outputs"]["7"]["images"][0]
            return Image.open(_io.BytesIO(call(f"/view?filename={img['filename']}&subfolder={img['subfolder']}&type={img['type']}"))).convert("RGB")
        time.sleep(0.5)


def props(out, seeds):
    """python conveyor.py out_dir --props [--seeds 4]: the factory's props (cut out) and the wall (wide, whole)."""
    tiles = []
    for name, subject in PROPS.items():
        for s in range(seeds):
            raw = out / "raw" / f"{name}-{s}.png"
            if not raw.exists():
                render(PROP.format(subject=subject), 8100 + s).save(raw); print("rendered", name, s, flush=True)
            im = cut(Image.open(raw).convert("RGB"), out=512, pad=0.02); im.save(out / "cut" / f"{name}-{s}.png")
            tiles.append((f"{name}-{s}", im))
    for s in range(seeds):
        raw = out / "raw" / f"wall-{s}.png"
        if not raw.exists():
            wide(WALL, 8200 + s, 1536, 512).save(raw); print("rendered wall", s, flush=True)
    cols = seeds
    sheet = Image.new("RGB", (cols * 260, (len(tiles) // cols) * 280 + seeds * 180), (200, 208, 222))
    d = ImageDraw.Draw(sheet)
    for i, (name, im) in enumerate(tiles):
        x, y = (i % cols) * 260, (i // cols) * 280
        sm = im.resize((252, 252)); sheet.paste(sm, (x + 4, y + 4), sm); d.text((x + 6, y + 262), name, fill=(20, 30, 50))
    for s in range(seeds):
        w = Image.open(out / "raw" / f"wall-{s}.png").resize((510, 170)); sheet.paste(w, (0, (len(tiles) // cols) * 280 + s * 180))
    sheet.save(out / "props.png"); print("sheet", out / "props.png")


def main():
    if "--props" in sys.argv:
        out = Path(sys.argv[1]); (out / "raw").mkdir(parents=True, exist_ok=True); (out / "cut").mkdir(exist_ok=True)
        return props(out, int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 4)
    args = sys.argv[1:]
    out = Path(args[0]); (out / "raw").mkdir(parents=True, exist_ok=True); (out / "cut").mkdir(exist_ok=True)
    seeds = int(args[args.index("--seeds") + 1]) if "--seeds" in args else 6
    only = args[args.index("--only") + 1].split(",") if "--only" in args else list(WHO)
    pick = [int(x) for x in args[args.index("--pick") + 1].split(",")] if "--pick" in args else range(seeds)
    tiles = []
    for who in only:
        for s in pick:
            name = f"{who}-{s}"
            raw = out / "raw" / f"{name}.png"
            if not raw.exists():
                render(STYLE.format(subject=WHO[who]), 8000 + s).save(raw)
                print("rendered", name, flush=True)
            im = cut(Image.open(raw).convert("RGB"), out=512, pad=0.02)
            im.save(out / "cut" / f"{name}.png")
            tiles.append((name, im))
    cols = len(list(pick)) or 1
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 260, rows * 280), (222, 214, 226))
    d = ImageDraw.Draw(sheet)
    for i, (name, im) in enumerate(tiles):
        x, y = (i % cols) * 260, (i // cols) * 280
        sm = im.resize((252, 252))
        sheet.paste(sm, (x + 4, y + 4), sm)
        d.text((x + 6, y + 262), name, fill=(20, 30, 50))
    sheet.save(out / "sheet.png")
    print("sheet", out / "sheet.png")


if __name__ == "__main__":
    main()
