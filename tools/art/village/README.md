# The village map (Elf Tower Wars, one field)

The shared screen's picture of Santa's village (`web/public/art/village/`) is composed, not painted in one go:
a one-shot generated map ignores where the street has to be. The street, verge, parks, pond and cobbles are
drawn by `compose.py`; the buildings, trees, towers, toys and drifts are generated pieces placed round them.

```bash
PY=/c/Users/Kevin/Apps/ComfyUI/.venv/Scripts/python.exe      # numpy, scipy, Pillow
$PY tools/art/village/compose.py                   # writes map.webp, the four towers and the six toys
$PY tools/art/village/compose.py --mock out.png    # a game in progress on the map, to look at
# the maps with forking streets (1 to 8):
$PY tools/art/village/streets.py --sheet out.png   # every street, and whether its stretches are clear of each other
$PY tools/art/village/compose.py --street 3        # writes map-3.webp and streets/3.json (add --mock out.png to look first)
$PY tools/art/village/streets.py --ts              # then: the game's copy of every baked street (maps.ts)
```

| File | What it is |
|---|---|
| `streets.py` | The streets of maps 1 and up: four layouts with a fork in either half, each again upside down (`LAYOUTS`). `--sheet out.png` draws them all and checks their clearances; `--ts` writes `web/src/core/minigames/towerproto/maps.ts` from what has been baked. |
| `streets/` | What `compose.py --street N` found for each street (its line, forks, tower spots): the input to `streets.py --ts`. |
| `compose.py` | The composer. Its street corners are `CLASH` in `web/src/core/minigames/towerproto/view.ts`; the tower spots it prints (`posts`) are `CLASH_POSTS` there. Change one side and the other must follow. |
| `pieces/` | The cut-out pieces it places (`<item>-<take>.png`), as `tools/art/gen.py` made them. |
| `prompts.json`, `prompts-toys.json` | The prompts those pieces came from (`gen.py <file> <out> --seeds N`; take `n` is ComfyUI seed 1000 + n). The toys' style leaves out "snow lying on top". |
| `ground.png`, `ground.py` | The painted snow under everything, and the script that made it (take 2, seed 5002, of the prompt below). |

What the composer does to every piece: drops the grey shadow the model paints under it (grey reached from outside
without crossing the outline), sizes it, and gives it a soft shadow of its own foot. Drifts lose their ink outline
and fade into the snow.

The play area is the middle 1920 x 1080 of the map (what a 16:9 screen shows); the village is painted `BX`, `BY`
further on every side (the map is 2688 x 1512) and the stage shows as much of that as the screen's shape leaves
room for. Coordinates in the script are play-area pixels.

The street is `ROAD` wide (145, times the zoom `K`: 11.6 of the map's units), room for two toys to pass; the verge,
lamps and tower spots keep their distance from its edge (`HALF`, `TOWER`).

Rules the map follows (the owner's): nothing stands in the street; the street throws no shadow (it lies in the snow);
the snowy verge and the drifts are uneven, no two alike; parks are irregular; no shadows as ovals; fences vary and
face both ways; the top strip stays clear for the top bar; quiet, so the towers and toys are what you see.

The ground's prompt: "A painted game map background seen from directly above: an empty field of deep fresh snow,
nothing on it. Soft sculpted snow with gentle wind ripples, shallow hollows in pale blue shadow and smooth raised
swells catching warm light, a few faint animal tracks. Stylised hand-painted cartoon game art, soft and clean, pale
cool whites and light blues, low contrast, calm, even lighting from the top left. No objects, no trees, no
buildings, no people, no text."
