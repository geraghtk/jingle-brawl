# Whack-an-Elf

Whack-an-Elf is a party game the whole table plays on their phones. Elves pop up in a 3 by 3 board; tap them fast and leave the Grump alone. It settles a tied top bid, or decides an in-app duel when the duel picker chooses it.

## How it plays

The game is a `PartyGame` of type `whack_elf` (`web/src/core/party.ts`). Phases:

| Phase | What happens | Ends when |
|---|---|---|
| `intro` | Rules and a legend of what each pop-up is worth. With `settings.readyCheck` on, the room waits for every connected player to press Ready (`party_ready`), then counts 3, 2, 1. | The count ends, or the host skips ahead. |
| `playing` | Every phone shows the same pop-ups (same seed). A phone counts its own taps and reports its score (`whack`). The TV shows the same board and a live race. | The clock ends, plus a grace of `WHACK_GRACE_MS`. |
| `results` | The ceremony shows the ranking and what was won. | `RESULTS_MS`, then the game hands back to the duel or the tie. |

There is no voting phase and no early finish: the clock always runs out (`everyoneDone` is false for this game).

Pop-ups are an elf, a golden elf (about 10 percent, scores double) and the Grump (about 16 percent, costs 3 points). Three hits in a row make a roll: every hit scores 1 more until an elf gets away or the Grump is tapped.

Phase moves are `advanceParty` (`web/src/core/partyflow.ts`), claimed per phase so a timer and a Skip ahead cannot both pay. Starting is shared with Sketch-Off: `startPartyGame` for a tie or a duel, goal `lab` for the Game Lab.

## Files

| File | Role |
|---|---|
| `web/src/core/party.ts` | `GAMES`, `whackSequence` (the pop-ups from the seed), `whackPoints`, `whackTap`, `whackBounds`, `whackScores`, ranking and rewards. |
| `web/src/core/partyflow.ts` | `reportWhack` (clamps a reported score), `advanceParty`, the ready check. |
| `web/src/core/hostauto.ts` | The phase timer (`WHACK_GRACE_MS` after playing). |
| `web/src/player/PartyCard.tsx` | The phone: `WhackBoard`, the whole screen is the board. |
| `web/src/host/WhackStage.tsx` | The TV's stage, and `PartyFull` (the full-screen frame for both party games). |
| `web/src/ui/whack.tsx` | `WhackHole`, `WhackLegend`, `preloadWhackArt`, the art names. |
| `web/src/ui/party.css`, `web/src/ui/arena.css` | Styles (`wh-*`, `whack-*`). |
| `web/public/art/whack/` | Art: `hole-back`, `hole-front`, `mallet`, `elf`, `gold`, `grump`, and a `-bonk` twin of each pop-up (all `.webp`, one shared 384 px canvas). Made by `tools/art/whack.py` and `tools/art/whack2d.py`. |
| `web/src/core/bots.ts` | A bot reports about what the people playing have scored; with nobody to go by, a steady share of what was possible. |

## State and view

Fields on `game.minigame`: `phase`, `seed`, `participants`, `tiedBidders`, `minigameGoal`, `prize`, `phaseEndsAt`, `playStartAt`, `awaiting`, `ready`, `scores` (`{ score, final? }` per player), `claims`, `results`.

- Scores are visible to everyone. A phone shows its own place from the others' last reports, and the TV draws a live race.
- The pop-up list is not stored. Every screen calls `whackSequence(seed)` and gets the same list: cell, time, kind and how long it stays up. A phone's tap is judged against its own copy.
- With results in, a duel game carries `stakes` (added by the projection).

## Tuning

| Value | Number | Where |
|---|---|---|
| Intro | 7 s clock (no ready check) | `GAMES.whack_elf.introMs` |
| Playing | 20 s | `playMs` |
| Results | 9 s | `RESULTS_MS` |
| Pop-up gap | 260 to 520 ms, first at 600 ms, none in the last 700 ms | `whackSequence` |
| Time up | 1000 ms at the start, falling to 550 ms at the end | `whackSequence` |
| Kinds | 10 percent gold, 16 percent Grump, the rest elf | `whackSequence` |
| Tap score | 3 in the first third of its time up, 2 in the second, 1 in the last; gold doubles; Grump -3 | `whackPoints` |
| Roll | from 3 hits in a row, +1 per hit | `WHACK_ROLL`, `WHACK_ROLL_BONUS` |
| Clock slack | a phone may run 1500 ms ahead | `WHACK_CLOCK_SLACK_MS` |
| Phone report | every 700 ms if the score changed, and a final one 150 ms before the end | `WhackBoard` in `web/src/player/PartyCard.tsx` |
| Grace | 1500 ms after the clock for late final reports | `WHACK_GRACE_MS` |

Relaxed pace does not change Whack-an-Elf (`pacedMs` is applied to Sketch-Off only).

## Design rules

- The phone counts its own taps. A network round trip per tap would make the game feel late.
- The room does not trust a score. `reportWhack` clamps it between `whackBounds(seed, elapsed).min` and `.max`. The most is every elf and golden elf up so far, tapped at its fastest in one unbroken roll. The least is every Grump and nothing else. A phone cannot claim a thousand.
- A pop-up sinks back down instead of vanishing (`WhackHole` keeps `kind` while it falls). A hit shows the bonked twin and a mallet swing.
- Feedback is felt: the Grump groans, gold rings, a roll climbs in pitch, taps buzz the phone.
- The whole phone screen is the board, so a thumb never has to find a small target.
- The TV plays the countdown, the start, the last five seconds and the finish out loud. Each phone plays its own bonks.
- Pictures are preloaded before the first pop-up so nothing flickers in.

## Scoring and rewards

- A player's score is the last score their phone reported (`whackScores`). Equal scores are ordered by a seeded coin.
- Winners: the best-placed tied bidder (two after a yield); for a duel the better-placed duelist.
- Party points: 3, 2, 1 to the top three who scored above zero. Elf Bonus: with `settings.partyPrize` of `points_chips`, the best scorer outside the tie gets 1 chip. `none` pays nothing. The Game Lab pays nothing.
- The game never settles the duel itself. The duel flow does that after the hand back.

## Tests

- `web/src/core/party.test.ts`: the sequence, scoring, bounds, rewards.
- `web/src/ui/whack.test.tsx`: the art and the hole.
- `web/src/core/hostauto.test.ts`: the phase timers.
- `server/src/room/bots-room.test.ts`: bots play the game.
- `e2e/whack.spec.js`: a duel decided by Whack-an-Elf, on a real TV and phones.

See also `docs/MINIGAMES.md` and `docs/games/sketch-off.md`.
