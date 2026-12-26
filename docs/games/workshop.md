# Some Assembly Required

Two teams, two workshops side by side on the shared screen. An order on the wall asks for a toy: fetch its parts, build it at the bench, wrap it, load the sleigh. The first full sleigh wins. Its id is `toy_workshop`.

## How it plays

- **The phone** is a controller: a thumb pad to walk and one button, which says what it will do where you stand (`jobOf`). Arrow keys and the space bar do the same.
- **Two benches, two orders at once** in each workshop, so four people have something to do. An order is a bear, a robot, a train or a car (never two alike at once), and both teams get the same ones in the same order. The board on the wall shows each toy's three parts and ticks them off.
- **Three parts a toy**: a base, a body and a top, all of its own kind. That toy's shelf hands out the next one it lacks (`nextPart`), and each is drawn and named as itself ("Take car wheels"). On every second order the body is a big part, from the box marked BIG PARTS (`bigWanted`).
- **The drop** runs down the middle, with one bridge low down, by the big parts' box and the sleigh. A big part has a short way over it; a small part for the upper bench is much quicker thrown. A part thrown at an empty-handed teammate is caught if they are still there when it lands. A throw that ends in the drop is lost. A throw at somebody with full hands bumps them.
- **A big part** crawls with one carrier (`alone`, under a fifth of a walk; `LONE` in a team of one) and goes at nearly a full walk with two. One alone has "help!" by their name, and their phone says to call a teammate (`wantsHand`). Two carriers go the way they push between them, so they have to agree.
- **The bench**: hammer once all three parts are in. A tap counts three times as much while a teammate stands at that bench to hold the toy.
- **A wrong part** makes a silly toy, with a name from `sillyName` (`web/src/core/minigames/workshop/words.ts`). It waddles off, stands on the team's window sill and does not count, and the order still wants its toy.
- **The raccoon** comes for a small thing left lying for five seconds. Walk up to it and it drops what it has.
- **The end**: a full sleigh is 2, 4, 5 or 6 toys for teams of one, two, three and four. At the bell (210 seconds) the team with more toys wins, then the one further on with its next toy; dead level goes to the host. The winners' sleigh hops and flies off over the roof while they cheer and the other team hangs its heads; then the shared ending comes up.

- **Learning it**: the instructions give the jobs in order (fetch, build, wrap, load), and the stations carry the same four numbers until the team loads its first toy.

## Files

| File | What it holds |
|---|---|
| `web/src/core/minigames/engines/floor.ts` | The engine, theme-free: walking round furniture, the drop and bridge, throwing and catching, carrying in pairs, the thief |
| `web/src/core/minigames/workshop/plan.ts` | The room: where each station is, where a hand stands, the engine's numbers |
| `web/src/core/minigames/workshop/words.ts` | The toy kinds, their parts' names, a silly toy's name |
| `web/src/core/minigames/workshop/workshop.ts` | The game definition, orders, stations, the ending, the view, simulated hands |
| `web/src/host/WorkshopStage.tsx` | The shared screen |
| `web/src/player/WorkshopCard.tsx` | The phone |
| `web/src/ui/workshop.css` | Both screens' styles |
| `web/src/ui/workshopArt.ts` | Where each picture goes, written by `tools/art/workshop/pack.py` |
| `web/src/core/minigames/demo/scripts.ts` | The demonstration beside the instructions (`workshop`) |
| `web/src/core/minigames/workshop/workshop.test.ts`, `web/src/core/minigames/engines/floor.test.ts` | Tests |
| `e2e/workshop.spec.js` | The game on real pages from the Game Lab |

## Pictures and sounds

- Everything is felt, knit and wood, rendered in Blender with the how-to-play film's materials. `tools/art/workshop/README.md` says how to render it all again.
- An elf's sheet (`web/public/art/workshop/`) is 27 poses across (stand, 8 walking, the same nine carrying, 4 hammering, 4 cheering, glum) and five ways down; the left is the right turned over.
- The sounds are the `workshop.*` moments in `web/src/ui/sfx.ts`, all on the shared screen, the Green side a little lower. Hammer blows climb as the toy comes together, and each toy loaded rings higher than the last. The phone only buzzes.

## Design rules

- Somebody walking to a place (a bot, or a tap) takes the shortest way round the furniture (`past`), and everybody keeps `BANK` clear of the drop. Whoever stands beside a piece of furniture is drawn in front of it.
- Nobody waits: with four a side, bots spend about one part in fifty with nothing to do (a test keeps it under a tenth).
- The two rooms fill the whole window, edge to edge: no frame or title while it is played, and the scores, clock and orders share the strip of wall at the top. Places and furniture spread out with a wider window (`useWide`); elves, toys and words keep their shape. Narrower than about 3:2, or wider than 5:2, there are plain margins.
- Nobody walks nearer the wall than `PLAN.top`, so no hat covers an order.
- The state holds a floor per team as of its last step. The room and every screen walk it on with the same `advance`, so nothing is sent per frame.
- Every two-person job can be done alone, slowly. Nobody is ever stuck.
- Names go under the feet, stacked downwards. Elves on one spot are drawn side by side, never over the drop (`spread`).
- Simulated games last about two minutes at a steady table: `npm run analyze:game -- toy_workshop --players 3v3`.

## Tables and paces

- A team one short always has a bot helper (`alwaysFill`). It goes by the score, not by the people's presses: a thumb on the pad sends many presses for one walk (`botMove`; `web/src/sim/workshop-fillin.balance.ts` holds it fair at two, three and four a side).
- A relaxed pace has a longer bell and fewer taps to build and wrap (`web/src/core/minigames/pace.ts`).
- On a video call each home needs its own shared screen (`remote.ts`: `own-screen`).
