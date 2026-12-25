# Game art

## Blender characters

Use the [model review guide](../../docs/MODEL_REVIEW.md) for ComfyUI references, variant exports and in-game comparisons. The same guide supports Codex, Claude and manual review.

## Winter skyline

Run `blender --background --factory-startup --python-exit-code 1 --python tools/art/winter_town.py` from the repository root to build `web/public/art/winter-town.glb`. Blender exports a single painted mesh with vertex colours. The strip repeats every 24 world units. Keep that spacing in step with `web/src/ui/winterTown.ts`. Preview the gables, clock and firs behind both Mecha Santa and Knockout. The fir trunks meet a continuous bank of snow. Close each cottage on both sides up to the sloped roof. Check both edges of the frame as the camera passes. Keep the bank level at the tile seam and close the spaces behind the cottages so the sky cannot show under the trees through a rooftop gap.

## Avatars and icons

The sticker avatars (`web/public/art/avatars/`) and icons (`web/public/art/icons/`) are made with
Flux schnell in a local ComfyUI, then cut out of their plain background.

```bash
# ComfyUI running on :8188 with models/checkpoints/flux1-schnell-fp8.safetensors
# (here: C:\Users\Kevin\Apps\ComfyUI, `.venv\Scripts\python main.py --port 8188`)
PY=/c/Users/Kevin/Apps/ComfyUI/.venv/Scripts/python.exe     # has numpy, scipy, Pillow
$PY tools/art/gen.py tools/art/prompts.json out --seeds 2 [--only av-fox,duel]
$PY tools/art/grid.py sheet.png out '^av-'                  # a labelled sheet to pick from
```

`prompts.json` holds the shared style (a bold cartoon with a thick dark outline as its outermost edge, flat bright colours, never called a sticker: that word makes the model draw its own rim and shadow,
and NO white border: the model drew one as an offset backing that came out one-sided) and one subject
per item: `av-<id>` for avatars, the rest are icons. Each item renders once per seed (ComfyUI seed
1000 + n) into `out/raw/`, and `out/cut/` has it cut out, trimmed and squared. Pick the best take, size it
(avatars 256 px, icons 160 px), then give it the family's rim and save it as `<name>.webp`:

```bash
$PY tools/art/normalize.py sticker picked_dir web/public/art/icons --rim 0.0375   # icons (avatars: --rim 0.0234)
$PY tools/art/normalize.py all web/public/art          # or: every family by its rule, in place
$PY tools/art/audit.py --check                          # the mechanical rules; exits 1 on a break
$PY tools/art/audit.py sheets_dir [--only avatars]      # contact sheets + report.json: look at them
$PY tools/art/audit.py --compare out.png icons before=old_dir after=web/public/art/icons
```

`normalize.py` modes: `sticker` (strip the model's border and the cut's grey fringe, find the subject by
its dark outline, add our even white rim, re-centre to 94%), `peel` (the same, no rim: the Gremlin and
the whack pop-ups), `defringe` (edge colours only; alpha, size and place kept: measured game art). A
picture that needs its own numbers goes in `OVERRIDES` (e.g. `rps`: its paper is outlined in grey). Files
are saved as lossy WebP q90 with exact alpha, about the size of the old ones.

Regenerated in the 2026-11-28 sweep, all with the current style and the prompts now in `prompts.json`:
`rps` (take 0, seed 1000: the old one had lost its sheet of paper in the cut), the new `phone` (take 2,
seed 1002), `reprisal` (take 2, seed 1002: the old reindeer looked too evil; the new one charges with a
cheeky smirk and a brown nose) and `av-gingerbread` (take 0, seed 1000, of the prompt that asks for the
thick black outline: the first prompt drew a thin brown one, unlike the owl, fox and penguin).

- The snowball elf (`site.py`, seed 2) had its floor shadow and the grey between its legs taken out by hand.
- A new avatar also needs a line in `web/src/core/avatars.ts` (id, label, tile colour).
- A new icon needs its emoji mapped in `web/src/ui/icons.tsx`.
- Unit tests check that every avatar and icon has its picture.
- `naughty.webp` is the imp avatar, reused as the icon for a gift's naughty level.
- The Gremlin (Pass the Gremlin): `gremlin-calm` / `-uneasy` / `-unstable`, saved as
  `web/public/art/gremlin/{calm,uneasy,unstable}.webp` (256 px; one seed's take of each mood so they match).
  The prompt never says "gremlin": Flux draws the film's creatures for that word.

## Reindeer Ring Toss

`reindeer.py` renders the Ring Toss reindeer wide (1536 x 896), flat cartoon style with no sticker border,
and cuts it out without squaring (`--variant bg`: the winter backdrop). The chosen take (variant g, seed 4:
whimsical but battle-ready, a party hat whose tip is the 5-point peg, very wide antlers) had its left half
mirrored, so both sides score alike, and the grey ground shadow under its beard removed; it and
`backdrop.webp` (bg seed 2) are in `web/public/art/ringtoss/`. The snowdrift it stands in is drawn in
`ui/ringtoss/scene.ts`. A new reindeer means measuring its antler tips and hat tip and moving the pegs
(`ringtoss.ts` PEGS) and the placement (`DEER`, `TIP_H` and the view's `SX`/`SZ` in
`ui/ringtoss/scene.ts`) together. `reindeer_blender.py` builds one in Blender instead (exact tip
positions, but it looked less finished than the Flux art; kept for reference).

## Whack-an-Elf pop-ups (Flux, 2D)

The elf, the golden elf and the Grump are flat 2D like the rest of the game (the Blender ones looked
like a different game). `whack2d.py out --seeds 5` renders takes of the elf and the Grump (full
figures on grey; a contact sheet (`sheet.png` in the output folder) to pick from); `whack2d_place.py out/cut --elf elf-up-3 --grump
grump-up-2` cuts the top of each chosen take onto the hole's 384 px canvas (its cut edge below the
lip, so it rises out of the hole) and writes all six pictures to `web/public/art/whack/`: the golden
elf is the elf recoloured (same pose), and each `-bonk` is the same picture tilted with stars (two
takes of "the same character, dazed" never matched). The Grump is an original character (a sour
lime-green troll in a top hat and scarf): the prompt never names anyone else's. In this game he is
recoloured brown (`brown()`: only the lime pixels move), so he is not lost among the green elves;
`whack2d_place.py --brown` recolours the two placed pictures where they lie.

## Some Assembly Required's toys (Flux, 2D)

`conveyor.py out --seeds 6` renders takes of the bear, the robot, the train, the car and the raccoon, each whole
and seen from the front in a spread pose (with a labelled sheet to pick from in the output folder). `conveyor_place.py out/cut`
cuts each chosen take (`PICK`) into its four pieces (`masks`: where each piece is in the take), drops the ground
shadow, gives every piece a dark rim, and saves it on the whole toy skeleton (`PLACE`: neck at y 30, hip at y 62,
a side tucked behind the body) as `web/public/art/conveyor/<kind>-<slot>.webp`. Any kind's piece then sits right
in any slot, which is what makes a creature; `--sheet out.png` shows the four toys and four creatures. It also
writes `web/src/ui/conveyorArt.ts` (each piece's box, for buttons and tags). A new take means new numbers in
`masks`. The train's side piece is its own take (`SIDES_FROM`: a piston), since a train seen head-on has nothing
at its sides. `conveyor.py out --props` renders the factory's props on pink and the wall wide; `conveyor_place.py
out --props` keys the pink out, tints the sleigh for each team (`rehue`: only the red moves) and saves them beside
the toys. The robot's name plate is painted plain (the model lettered it).

## Whack-an-Elf holes and mallet (Blender)

`whack.py` builds the Whack-an-Elf pieces from primitives in Blender (cel shading + inverted-hull
outline, to sit with the stickers) and renders them with one camera, so the layers line up:

```bash
/c/Users/Kevin/Apps/blender-5.2.3-windows-x64/blender.exe -b --python tools/art/whack.py -- out --size 384
```

`hole-back` + `hole-front` (the near lip, drawn over the pop-up), `elf` / `gold` / `grump` and their
`-bonk` faces, `mallet`. Save them as WebP in `web/public/art/whack/` (384 px, mallet 256 px). The
script prints `CLIP_LINE_PCT`, where a pop-up disappears into the hole; `.wh-pit` in
`web/src/ui/party.css` clips at it (`inset(... 19% ...)` for 81).

## Elf Snowball Chaos: Santa's village

The village maps, the towers and the toys (`web/public/art/village/`) are composed by `tools/art/village/compose.py`,
and the forking streets laid out by `tools/art/village/streets.py`. The steps are in `tools/art/village/README.md`.

## Duel wheel (Flux, 2D)

`wheel.py out --seeds 6` renders takes of the wheel's three fixed pieces (the rim, the hub cap, the pointer) and a
contact sheet; `wheel.py out --place rim=2,cap=0,pointer=3` writes the chosen ones into `web/public/art/wheel/`:
`rim.webp` (1024 px, a navy hoop of gold bulbs cut to a true ring with a transparent hole), `cap.webp` (256, the
red snowflake chip on the hub) and `pointer.webp` (256, a gold arrow with holly, pointing down). `rim.json` records
the hole's radius as a share of the outer one; `RIM_HOLE` in `web/src/ui/wheelLayout.ts` must match it (a test
reads the file). The slices, names, icons and pegs are drawn by the app (`web/src/ui/DuelWheel.tsx`), so they are
exact for any number of games; the pointer's tip is measured at (132, 250) of its picture (`PTR` in
`DuelWheel.tsx`): move the art and those numbers together. Games without a sticker icon use a picture from their
own art on the wheel (`APP_ART` in `wheelLayout.ts`).

## The small logo mark

`no_tag.py` makes `web/public/ydmark.png` (the elephant in its gift box with no tag and no bow, for the top bars,
footers and tab icons, where the word YuleDuel sits beside it) from the full logo `web/public/ydlogo3.png`:

```bash
python tools/art/no_tag.py web/public/ydlogo3.png web/public/ydmark.png
```

It cuts away the tag and its bow and trims the picture to what is left (needs numpy, scipy and Pillow). The full
logo is for Setup and the join screen.

## Site icons

`icons.py` makes the favicons (16 and 32 px), the iOS home-screen icon (on the page background, since iOS shows no
transparency; the colour is read from `--bg` in `web/src/ui/frost.css`), the manifest's 192 and 512
icons and a maskable 512 (the whole mark inside the safe 80% circle) into `web/public/icons/` from
`web/public/ydmark.png`:

```bash
python tools/art/icons.py
```

Needs Pillow. Rerun it if the mark or `--bg` changes.
