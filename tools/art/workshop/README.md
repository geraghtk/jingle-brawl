# The Toy Workshop's pictures

Felt, knit and wood, built from numbers in Blender. The game's page is `docs/games/workshop.md`.

```bash
bash tools/art/workshop/build.sh <empty folder outside the repo>   # renders everything (about a minute), then packs it into the game
```

| File | What it is |
|---|---|
| `core.py`, `cuddly.py` | The how-to-play film's materials and modelling helpers: felt, ribs, fluff, satin, renderer |
| `fkit.py` | The knitted elf and its poses (`Elf.pose`), the four toys by layer (`toy`), the light and the camera |
| `sprites.py` | An elf's sheet: 27 poses (stand, 8 walking, the same nine carrying, 4 hammering, 4 cheering, glum) in five directions; the stage turns them over for the left |
| `props.py` | Toy layers, presents, the raccoon |
| `room.py` | Both workshops as one picture from 50 degrees up (drawn a little wider than 16:9, because the stage stretches it to its window; the stations are where `web/src/core/minigames/workshop/plan.ts` has them), then each station alone, so an elf can stand behind it |
| `pack.py` | Sheets, crops and `web/src/ui/workshopArt.ts` |

If a station moves in `plan.ts`, move it in `room.py` too. The elves are seen from 28 degrees up, lower than the room, so their faces show.
