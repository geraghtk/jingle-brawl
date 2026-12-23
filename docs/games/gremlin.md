# Pass the Gremlin

A gremlin jumps from phone to phone. Whoever holds it solves a quick challenge, then passes it on. At a secret moment it goes berserk, and whoever holds it then loses.

It supports three modes, read from `supportedModes`: `direct_duel` (the two duelists pass it), `party_with_duelists` (the whole table passes it, a caught bystander is out) and `free_for_all` (one loser, no winner invented; it cannot settle a duel, so `canAlwaysResolve` refuses it there). The duel picker offers it to a table of three or more as `party_with_duelists`, to two as `direct_duel`.

In a bonus round it is `free_for_all` with `lastStanding`: whoever is caught is out (`out_intro`, then `next_round`), the fuse gets shorter, and it ends when one connected player is left. The last three earn `placePoints`; at two or three players the last place earns nothing.

## How it plays

1. Start. The pool is the two duelists in `direct_duel`, everyone at the table otherwise. A random pool member holds the gremlin. The server draws a secret deadline (`doomAt`) from a window: `doomMinMs` to `doomMaxMs`. The stage is `holding`.
2. Holding. The holder's phone shows a challenge (see below). Nobody else sees it. A right answer moves the stage to `pass_ready`. A wrong answer gives a new challenge of the same kind after `wrongCooldownMs`.
3. Passing. In `pass_ready` the holder may pass after `minHoldMs`. They pick a name or press Random. They cannot pass straight back to whoever passed to them, unless that is the only choice. Connected players are preferred as targets (`eligible`). The next holder gets a challenge of a different kind when the game has several kinds.
4. The doom. When `doomAt` comes, the room's `doom` deadline fires and whoever holds the gremlin loses, whatever they were doing. A pass that arrives after the deadline loses to it.
5. In `party_with_duelists`, a doomed bystander is out: stage `out_intro` for `introMs`, then a new main round (`roundNo` 2, 3, ...) with the pool minus the out players and a shorter window (`laterMinMs` to `laterMaxMs`). After `maxOut` bystanders are out, or when none are left, the stage is `sudden_death_intro`, then `round: 'sudden_death'` with only the duelists and the `tiebreakMinMs` to `tiebreakMaxMs` window. A doomed duelist ends the game at once, in any round.
6. End. Stage `doomed`, and the game reports a result.

Challenges (`web/src/core/minigames/gremlin/challenges.ts`), chosen by the host through `settings.gremlinChallenges` (one kind, or the mix by default):

- `quick_math`: an addition (2 to 20), a subtraction (result positive) or a times table (2 to 9). The phone types a number.
- `memory_flash`: a row of 4 symbols shows for `MEMORY_SHOW_MS`, then hides. The phone taps them back in order. No symbol appears twice in a row.
- `perfect_timing`: a marker swings end to end with a period of 1300 to 1800 ms. The phone stops it inside a band. The phone reports its tap time on the server clock. The server recomputes the marker from its own start and period and trusts the reported time only within `TIMING_LATENCY_MS`, else it uses the moment the press arrived.

## Files

| File | What it holds |
| --- | --- |
| `web/src/core/minigames/gremlin/gremlin.ts` | The `GameDefinition`: config, state, stages, reduce, doom, rewards, the views |
| `web/src/core/minigames/gremlin/challenges.ts` | The three challenge kinds and `nextChallenge` |
| `web/src/core/minigames/gremlin/view.ts` | `GremlinView` (what screens receive), `outPoints` |
| `web/src/core/duelgame.ts` | Starts it as a duel game and passes the host's `gremlinChallenges` pick as `challenges` |
| `web/src/core/minigames/pace.ts` | The relaxed pace for this game (`RELAXED`) |
| `web/src/player/GremlinCard.tsx` | The phone: keypad, symbol pad or timing bar for the holder; who has it, mood and trail for the rest; sound and buzz; mute switch |
| `web/src/host/GremlinStage.tsx` | The TV: the table, the middle readout, the sounds (TV only) |
| `web/src/ui/gremlin.tsx` | `GremlinFace`, the gremlin's sticker (falls back to the emoji) |
| `web/src/ui/gremlin.css` | Styles the card and the stage share |
| `web/src/ui/gremlinSeats.ts` | Seat positions on the oval, `passPath`, `seatSize` (drawing sums, no DOM) |
| `web/src/ui/gremlinTable.css` | The table's styles |
| `web/public/art/gremlin/calm.webp`, `uneasy.webp`, `unstable.webp` | One sticker for each danger level |
| `web/src/sim/gremlin-sim.ts`, `web/src/sim/gremlin-report.ts` | `npm run analyze:gremlin`: rounds played by the shared simulator (`arena-sim.ts`), with the Gremlin's own measures (who is doomed by speed and accuracy, passes, solved first time, sudden death, bystanders caught, everyone ganging up on one duelist) |

## State and view

State (`GremlinState`, server only): `cfg`, `stage` (`holding`, `pass_ready`, `out_intro`, `sudden_death_intro`, `doomed`), `round` (`main` or `sudden_death`), `roundNo`, `out` (bystanders caught, first out first), `pool`, `holder`, `prevHolder`, `holdSince`, `challenge` (holds the answer), `cooldownUntil`, `roundStartedAt`, `doomAt`, `window`, `passes` (the last 40), `stats` (holds, passes, ok, fail for each player), `bystanderDoomed`, `doomed`.

The public view (TV, console, every phone) never carries the answer or `doomAt`:

- `stage`, `round`, `roundNo`, `pool`, `holder`, `prevHolder`, `challengeKind`, `challengeLabel`, `solved`.
- `danger`: `calm`, `uneasy` or `unstable`, from elapsed time against the round's public window only (calm before half the window's minimum, uneasy before the minimum, unstable after).
- `trail` (the last 8 passes), `bystanderDoomed`, `doomed`, `out`, `maxOut`, `survive`.
- For the table: `holdSince`, `misses` (the holder's wrong answers), `held` (how often each player has held it).

The holder's phone also gets the challenge (`prompt`, or `sequence` and `showMs`, or `startAt`, `periodMs`, `band`), `issuedAt` and `cooldownUntil`. In `pass_ready` it gets `canPassAt` and `targets`.

Gotcha: stored state and views drop nulls and empty lists. `out`, `held` and `maxOut` can be missing, `prevHolder` and `doomed` come as null or absent, and a game saved with one `challenge` instead of `challenges` still loads (`kindsOf`). Read them defensively.

## Tuning

| Setting | Default | Why |
| --- | --- | --- |
| `doomMinMs`, `doomMaxMs` | 60000, 100000 | The main round's secret window. Long enough for many passes, short enough to stay tense |
| `tiebreakMinMs`, `tiebreakMaxMs` | 20000, 35000 | Sudden death between two players is shorter |
| `laterMinMs`, `laterMaxMs` | 35000, 55000 | A round after a bystander went out has fewer players, so a shorter fuse |
| `minHoldMs` | 1000 | A holder keeps it at least this long, so it cannot be flung on unseen |
| `wrongCooldownMs` | 700 | A wrong answer costs a short wait (400 at a relaxed pace) |
| `introMs` | 4000 | The pause before sudden death or the next round, to show who was caught |
| `maxOut` | 2 | After two bystanders are out the duelists finish alone |
| `surviveReward` | 1 | Party points for a bystander never caught |
| `challenges` | all three | The mix; the host can choose one kind |
| `TIMING_LEAD_MS` | 700 | The marker starts this long after the challenge is issued, so the phone has it first |
| `TIMING_LATENCY_MS` | 700 | How old a tap time the server believes |
| `TIMING_TOLERANCE` | 0.03 | A little give at the band's edges |
| `TIMING_BAND` | 0.18 | The band's width as a share of the track |
| `MEMORY_LENGTH`, `MEMORY_SHOW_MS` | 4, 2600 | Four symbols is a fair test at a glance |

## Design rules

- The deadline and the answer never leave the server: a screen that could see them would let a player time a pass. `gremlin.test.ts` checks every view.
- Whoever holds it at the doom loses, with no last-second pass: the phone cannot buy time once the room says it is over.
- The danger level comes from public numbers only (the window's minimum and elapsed time), so it hints without giving the deadline away.
- A random pass is uniform over who may take it, and a pass never goes straight back: the game has to move round the table.
- The tiebreak always ends on one of the two duelists, so a duel always has a winner (`canAlwaysResolve`).
- A caught bystander earns less than one never caught, and the Party reward stays small, because most bystanders are never caught.
- The table is drawn as a seat for everyone round an oval, spaced by distance along it, not by angle, so seats do not bunch at the ends. The last few passes are drawn as fading dotted lines that never cross the words in the middle.
- The TV says what kind of challenge the holder is doing, never the challenge itself.
- The TV plays the jumps and the doom out loud, and the console shows no game (the host's phone has its own sounds).
- A paused game moves every timer with `shiftTime` (hold, mood, the secret moment, the challenge's own clock), so the doom cannot fire during a pause.
- A host-chosen challenge kind is the game's kind (`gremlinChallenges` in `duelgame.ts` and the Game Lab).

## Scoring and rewards

- `direct_duel` and `party_with_duelists`: a doomed duelist loses the duel and the other wins (`singleLoser`, with the duelists named).
- `free_for_all`: one loser, everyone else survives, no champion.
- A doomed bystander in a party game is out and the game goes on, so it never settles the duel.
- Party points (only in `party_with_duelists`, a recommendation that `handoff()` applies once and logs): each bystander never caught earns `surviveReward` (1) if still at the table. A caught bystander earns `outPoints(i, surviveReward)`, which is the position it was caught at, capped one below `surviveReward`: with the default, nothing. Duelists get none (a duelist earns its point for fighting).
- Metrics on the result: passes, stats, `bystanderDoomed`, `out`, rounds.

## Tests

| File | What it pins |
| --- | --- |
| `web/src/core/minigames/gremlin/gremlin.test.ts` | Passing rules (holder only, solve first, minimum hold, no straight back, uniform random pass), secrets (no view carries the answer or deadline), the table's extra fields, danger level, deadline inside its window, results for each mode, bystander elimination and sudden death, rewards and their one-time hand-off, same seed same game |
| `web/src/core/minigames/gremlin/challenges.test.ts` | Memory row rules, the timing marker and the latency window, the band, only the holder sees a challenge, the mix changes kind on each pass, saved games load, unknown kinds are refused, the host's choice |
| `web/src/ui/gremlinSeats.test.ts` | Every player has a seat inside the scene, seats never overlap (even at twenty) and are evenly spread, a pass is drawn round the table and never through the words, the short way round |
| `web/src/sim/gremlin-sim.test.ts` | 300 simulated party rounds never stall and always settle the duel on a duelist; free-for-all rounds end with a loser and no winner |
| `server/src/room/gremlin-room.test.ts` | In a room: the server dooms the holder and a late pass loses, a restart pauses the round with its time intact, a reconnecting phone gets its same problem, three at the table still end with one duelist winning |
| `e2e/gremlin.spec.js` | Real pages: solve, pass, doom, the TV never shows the answer; each challenge kind on a phone; the sound switch is remembered; a caught bystander is out and survivors earn Party points |
