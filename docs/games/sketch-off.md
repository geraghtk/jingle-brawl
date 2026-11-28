# Sketch-Off

Sketch-Off is a party game the whole table plays on their phones. Everyone draws the same prompt, then everyone votes for their favourite drawing (never their own). It settles a tied top bid, or decides an in-app duel when the duel picker chooses it.

## How it plays

The game is a `PartyGame` of type `sketch_off` (`web/src/core/party.ts`). It moves through four phases, always in this order.

| Phase | What happens | Ends when |
|---|---|---|
| `intro` | The prompt and the rules show. With `settings.readyCheck` on, the room waits (`awaiting`) until every connected player presses Ready (`party_ready`), then counts 3, 2, 1 (`PARTY_COUNT_MS`). | The count ends, or the host skips ahead. |
| `playing` | Everyone draws on a square pad. A phone sends a small snapshot now and then (`sketch_live`) and a final drawing (`sketch`). | The clock ends, or every drawing is in (`everyoneDone`). |
| `voting` | Each phone shows the drawings (no names) in a stable shuffle. Tap one to vote (`vote_sketch`). | The clock ends, or every possible vote is in. |
| `results` | Votes decide the ranking. The ceremony shows names, votes and what was won. | `RESULTS_MS`, then `completeTx` hands back to the duel or the tie. |

Each phase change is one write by `advanceParty` (`web/src/core/partyflow.ts`). It claims `minigame/claims/{phase}`, so the phase timer, an early finish and the host's Skip ahead cannot both pay rewards. The room's timers come from `hostAuto` (`web/src/core/hostauto.ts`): one step per phase, with a grace of 250 ms after the clock.

A tie reaches Sketch-Off through `startMinigameTiebreakTx` (`web/src/core/actions.ts`), which asks `partyGameFor` for a game (`party_mix` picks Sketch-Off or Whack-an-Elf by coin). A duel reaches it through the duel picker (`web/src/core/duelgame.ts`). The Game Lab starts it with goal `lab` (practice: no prize, results stay up until the host leaves).

## Files

| File | Role |
|---|---|
| `web/src/core/party.ts` | Types, `GAMES`, `SKETCH_PROMPTS`, scoring (`sketchScores`, `rank`, `tieWinners`, `rewards`, `results`), `everyoneDone`, the wall shuffle (`wallOrder`, `wallSlot`, `MAX_LIVE`). |
| `web/src/core/partyflow.ts` | Start, ready check, `advanceParty`, `completeTx`, and what phones write (`submitSketch`, `sketchLive`, `voteSketch`). |
| `web/src/core/hostauto.ts` | The room's timer per phase. |
| `web/src/core/projection.ts` | Builds `minigame.wall` for the TV and the console, hides other players' drawings from phones. |
| `web/src/core/intents.ts` | Shapes of `sketch`, `sketch_live`, `vote_sketch`, `party_ready` (a drawing is a data URL under `MAX_DRAWING`). |
| `web/src/core/table.ts` | What each seat may press (`offers`) and `perform`. |
| `web/src/player/PartyCard.tsx` | The phone: intro, `SketchPad`, `Voting`, ceremony. |
| `web/src/host/SketchStage.tsx` | The TV and console stage: intro, the wall, the gallery, the reveal. |
| `web/src/host/WhackStage.tsx` | `PartyFull`, the full-screen frame both party games share (`partyGameOn`). |
| `web/src/ui/sketch.css` | Styles for the stage and the phone's pad and gallery. |
| `web/src/ui/sketchGrid.ts` | How many columns and rows of square drawings fill an area (`sketchGrid`, `sketchTile`, `WALL`). |
| `web/src/ui/PartyReady.tsx`, `web/src/ui/Ceremony.tsx` | The Ready list and the shared ending. |
| `web/src/core/bots.ts`, `web/src/core/doodle.ts` | A bot hands in a generated scribble and votes for a random other drawing. |

## State and view

Fields on `game.minigame` (server state): `phase`, `seed`, `participants`, `tiedBidders`, `minigameGoal` (`pick_one`, `pick_two`, `duel`, `lab`), `prize`, `prompt`, `phaseEndsAt`, `playStartAt`, `awaiting`, `ready`, `submissions`, `live`, `votes`, `claims`, `results`.

What each screen receives (`projectGame`):

- Phones get only their own drawing while drawing. Others' submissions are replaced by a placeholder. At voting, the drawings are shown without names, in `rank(ids, {}, seed)` order (a seeded shuffle that is the same on every phone).
- The TV and the console get `minigame.wall` while drawing: slots `s00`, `s01`, and so on, each `{ img, done? }`. The slot order is `wallOrder`, a shuffle from the game's seed that no screen can map back to a name. Phones get no wall.
- `live` is deleted from every view. `advanceParty` also clears it when drawing ends.
- With results in, a duel game also carries `stakes` (what the winner takes), added by the projection.

## Tuning

| Value | Number | Where |
|---|---|---|
| Intro | 7 s (the clock when no ready check runs) | `GAMES.sketch_off.introMs` |
| Drawing | 60 s | `playMs` |
| Voting | 30 s | `voteMs` |
| Results | 9 s | `RESULTS_MS` |
| Ready count | 3 s | `PARTY_COUNT_MS` |
| Relaxed pace | drawing and voting clocks are 1.5 times as long | `pacedMs` in `web/src/core/minigames/pace.ts` |
| Live snapshot | 200 px JPEG every 1.2 s, only if the pad changed | `LIVE_PX`, `LIVE_MS` in `web/src/player/PartyCard.tsx` |
| Snapshot limit | 40,000 characters | `MAX_LIVE` |
| Final drawing | 320 px JPEG, quality 0.7 | `submit` in `web/src/player/PartyCard.tsx` |
| Wall margins | pad 3.5, gap 4.5, caption 5 (percent of the wall's height) | `WALL` |

## Design rules

- The big screen shows drawings but never names until the reveal, so voting is about the picture.
- A phone never receives another player's work before voting. The drawing is hidden in the projection, not just in the UI.
- The wall is one grid of square tiles, as big as the screen allows (`sketchGrid` tries every column count and keeps the largest tile). The stage measures its own area, so it fits a TV and a short laptop window alike.
- A drawing's frame, its done ring and its tilt must not touch the screen's frame or the prompt. `WALL.pad` and `WALL.gap` keep that apart.
- A phone hands in whatever is on the pad when time runs out (`submit` fires 400 ms before the end).
- The pad is a white canvas, so a JPEG reads the same everywhere.

## Scoring and rewards

- A drawing's score is the votes it received. Self votes and votes for a missing drawing do not count (`sketchScores`).
- Equal scores are ordered by a seeded coin, not by seat (`rank`).
- Winners (`tieWinners`): the best-placed tied bidder (one for `pick_one`, two for `pick_two` after a yield). For a duel the two duelists are the "tied" ones, so the better-placed duelist wins.
- Party points: 3, 2, 1 to the top three who scored above zero (tied bidders included). `settings.partyPrize` of `none` pays nothing.
- Elf Bonus: with `points_chips`, the best scorer outside the tie gets 1 chip from the North Pole Fund.
- The game never settles the duel itself. `completeTx` hands the winner(s) back to the duel flow, which charges and pays as usual.

## Tests

- `web/src/core/party.test.ts`: scoring, ranking, rewards, flow.
- `web/src/ui/sketchGrid.test.ts`: the wall's layout.
- `web/src/core/projection.test.ts`: the wall and the hidden drawings.
- `web/src/core/security.test.ts`: what a phone may not see or send.
- `web/src/core/hostauto.test.ts`: the phase timers.
- `web/src/core/minigames/lab.test.ts`: the Game Lab keeps party results up.
- `server/src/room/bots-room.test.ts` and `e2e/bots.spec.js`: bots play the game.

See also `docs/MINIGAMES.md` for how party games differ from runtime games, and `docs/games/whack-an-elf.md` for the other party game.
