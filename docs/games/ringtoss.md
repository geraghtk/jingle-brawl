# Reindeer Ring Toss

Everyone flicks rings from their phone at a reindeer on the TV. The antler tips and the hat tip are the targets, and a ring on all five is a full set. The server decides where every ring lands.

It supports `direct_duel`, `party_with_duelists` and `free_for_all` (read from `supportedModes`). In the two duel modes the duelists are compared by score; a free-for-all gives placements and cannot settle a duel (`canAlwaysResolve`). In a bonus round (`payTable`) those places pay 3, 2 and 1 Party points.

## How it plays

The stages are `practice`, `throwing`, `tiebreak` and `done` (`Stage`).

1. `practice`: each player has `practiceThrows` rings and `practiceMs`. Rings land and show on the TV, but score nothing and count toward no set. It moves on when everyone has thrown (after the last ring lands), or at the clock. The game has its own practice, so the platform's practice round leaves it out (`OWN_PRACTICE` in `web/src/core/duelgame.ts`).
2. `throwing`: the scored round runs to the clock (`roundMs`). Rings are unlimited, but come `batch` at a time. When a player throws the last of a batch, the next batch is in their hand `reloadMs` later (`reloadAt`, `inHand`). A player may throw again `cooldownMs` after their last ring.
3. Scoring a ring: a ring that lands in a target's zone scores that target's 1 point. The set tracks the targets ringed since the player's last full set (`got`). Ringing the fifth different target is a full set: `setBonus` more points, the set resets, and the player can make another (`sets`).
4. `tiebreak`: if the two duelists are level on points, each throws one more ring (`tiebreakMs`), up to `tiebreakRounds` times, only the duelists.
5. `done`: still level after the extra rings, the ring that came closest to the hat (`golden` peg, `off`) wins. Level even then (nobody threw), no winner is invented and the host decides.

A throw is a swipe. The phone sends the swipe's path (`[x, y, t]` in screen heights and ms). The server turns it into a launch (`launchFrom`): the whole stroke's direction aims, turned down by `AIM_GAIN`, and the speed at release is the power. `landing()` gives where it comes down and how long it flies. `score()` finds the best target the landing falls in. A player who cannot flick can use the buttons (aim, then hold to charge, `launchFromControls`), which make the same launch within the same limits.

## Files

| File | What it holds |
| --- | --- |
| `web/src/core/minigames/ringtoss/ringtoss.ts` | The `GameDefinition`: `PEGS`, config, stages, throws, sets, tiebreak, result, rewards, views |
| `web/src/core/minigames/ringtoss/view.ts` | `RingView`, `RingThrow`, `ringView()` (normalises a view as it arrives) |
| `web/src/core/minigames/ringtoss/flair.ts` | The TV's show derived from the view: runs, the leader, the last five seconds, the one target a set still needs, which call-out is on screen. Never scores |
| `web/src/core/minigames/engines/gesture.ts` | Swipe path to launch (aim, power), the path check, the button controls |
| `web/src/core/minigames/engines/projectile.ts` | Where a flight lands (`landing`, `DEFAULT_FLIGHT`), and how it looks in the air (`arcFor`, `arcAt`) |
| `web/src/core/minigames/engines/targets.ts` | Oval zones, `score`, `zoneDistance`, `miss` |
| `web/src/core/minigames/testgames/snowballs.ts` | A second game on the same gesture and flight engines (proves they are theme-free) |
| `web/src/player/RingTossCard.tsx` | The phone: the whole screen is a flick surface, plus rings in hand, score, set, last result, the buttons option |
| `web/src/host/RingTossStage.tsx` | The TV: the arena, scores and rings left |
| `web/src/host/ArenaFull.tsx`, `web/src/ui/arena.css` | A mini-game is full screen on the TV |
| `web/src/ui/ringtoss/scene.ts` | The picture's maths and timings: `DEER`, `TIP_H`, `toScreen`, ring size by distance, resting heights, `visMs`, `tumble`, `MISS_FADE_MS` |
| `web/src/ui/ringtoss/effects.tsx` | A ring lying where it landed, a ringer's words (SVG) |
| `web/src/ui/ringtoss/fx.ts`, `web/src/ui/ringtoss/FxCanvas.tsx` | Everything that moves every frame: the rings in the air (`flightAt`), the snow, a ringer's stars, a miss's dust and shards, a full set's confetti. Laid out as sums and drawn on two canvases (a slow screen's browser cannot restyle hundreds of animated SVG pieces a frame). The scene is five layers, back to front: the hill and what lies behind the reindeer (SVG); a canvas for the far snow and a ring once it is past the reindeer; the reindeer and what lies in front of it (SVG); a canvas for a ring on its way with its trail and shadow, the near snow and the effects; the words (SVG). Only the canvases change every frame. The scene draws from `arenaView.pausedAt` when it is set. |
| `web/src/ui/ringtoss/colors.ts`, `web/src/ui/ringtoss/SetPips.tsx` | Thrower colours and set pips (the phone uses both too) |
| `web/public/art/ringtoss/reindeer.webp`, `web/public/art/ringtoss/backdrop.webp` | The art |
| `tools/art/reindeer.py` | Makes the reindeer (the Blender version `tools/art/reindeer_blender.py` is kept for reference only) |
| `tools/shots/burst.mjs`, `tools/shots/sheet.py` | Frame bursts and contact sheets, for judging motion |

The view carries the rings of the last `RECENT_THROW_MS` only, as a map by number (`ringView` makes the list), each with its thrower's run of ringers (`run`), and everyone's run now (`runs`): a new throw then costs each screen one ring, not the whole list again. The room's state keeps every throw (the last tiebreak measures them). A phone says nothing of where a miss went (`phoneWord` in `flair.ts`): the shared screen shows it.

## State and view

State (`RingState`, server only): `cfg`, `stage`, `stageEndsAt`, `pool` (who throws in this stage), `left` (rings in hand), `reloadAt`, `got`, `sets`, `scores`, `throws` (each with angle, power, landing x, z, flight ms, `pegId`, points, `bonus`, `off`), `lastAt`, `tiebreakRound`, `n`.

Nothing in a ring toss is secret, so the public view (`RingView`) is the same for the TV, the console and phones:

- `stage`, `stageEndsAt`, `pool`, `scores`, `tiebreakRound`.
- `left` as of `now` (a reloaded batch already counts), and `reloadAt`, so a screen shows a batch coming back without a new view.
- `got`, `sets`, `batch`, `reloadMs`, `setBonus`, `practiceThrows`, `flight`, `pegs`.
- `throws`: the last 120, without `off`. Older rings stay as dots.
- A phone also gets `me`, `myLeft`, `myScore` and `nextAt`.

Gotcha: stored state and views drop empty maps and lists (the finished game has no rings left). Read state with `whole()` on the server and views with `ringView()` on a screen, and compare optional fields with `!= null`.

## Tuning

| Setting | Default | Why |
| --- | --- | --- |
| `practiceThrows` | 3 | A few rings to learn the flick |
| `practiceMs` | 20000 | The practice clock (30000 at a relaxed pace) |
| `batch` | 5 | Rings in hand at once, one for each target |
| `reloadMs` | 3000 | A short pause after a batch, so throwing is a rhythm |
| `roundMs` | 40000 | The scored clock (55000 at a relaxed pace) |
| `setBonus` | 5 | A full set is worth five more points, a prize for hitting every target |
| `tiebreakRounds` | 3 | Extra rings for the duelists when level, then the closest ring decides |
| `tiebreakMs` | 15000 | The clock for each tiebreak |
| `cooldownMs` | 600 | Between one player's throws |
| `spectatorRewards` | 3, 2, 1 | Party points for the table, best first |
| `flight` | version 4: `baseRange` 0.75, `rangePerPower` 0.85, `arc` 0.5, `flightMs` 1300 | A slower, higher arc that can be followed on a TV; a brisk flick reaches the reindeer; a harder throw is also quicker in the air |
| `AIM_GAIN` | 0.45 | A flick 10 degrees off straight up throws 4.5 degrees off, so a wobble costs a ringer, not the whole screen |
| `FLICK_SPEED` | 4.2 | Screen heights a second that make power 1; natural flicks run 4 or more, and at a lower value most throws hit the cap |
| `MAX_POWER`, `MAX_ANGLE` | 1.3, 0.5 | Limits on any launch |
| `RELEASE_WINDOW_MS` | 40 | The end of the swipe counts: how the flick leaves the finger |

Target zones (`PEGS`, all worth 1, at depth 1.65): the far prongs have the biggest zones (`rx` 0.07, `rz` 0.17), the tall prongs 0.05 and 0.14, and the hat the smallest (0.045 and 0.11), because the hat is the hard last piece of a set. The zones are forgiving (about 2 degrees of aim and 0.11 to 0.17 of distance). Where two zones overlap, the landing counts for the one it is nearer the centre of.

## Design rules

- The phone is only a controller: the whole screen is a flick surface, with no scene and no aim arrow, so eyes stay on the TV.
- Flick direction aims (the whole stroke, in screen heights, so a big phone or a fast screen is no advantage), and flick speed at release is the power.
- The phone sends the raw swipe, never where it lands. The server makes the launch and the landing, and ignores any score or hit a client claims.
- The flight is slow and high, so a TV audience can follow it; a harder flick is visibly faster.
- The ring is drawn flying off the phone and on to the reindeer, and it stays on the TV in its thrower's colour.
- The TV is full screen; the console shows the status card, not the game.
- The reindeer is big (the antlers more than half the screen) but not front and centre. The scene is grounded, with a snowdrift under it.
- Targets sit on the antler tips. The antlers are wide, and rings hang round the prongs.
- The look is professional and flat, with no sticker border. The reindeer is whimsical with a battle edge (furrowed brows, a smirk, a party hat), never a creepy grin. The art is flat 2D from the image pipeline, not a 3D render.
- Rings shrink with distance. A ringer bursts into stars. A miss disintegrates in grey smoke (white smoke is invisible on snow). The star floats, with no spring.
- The timer is in the top bar.
- Throw tests use a real flick on a real page: a probe that injects throws through the debug API does not test real landings or their effects.
- One call-out is on the TV at a time (`callOf`), because words drawn for every ringer at once pile up when a table throws fast.
- Rings in the air are moved per frame outside React and read the live view (`live.current`), never a stale closure.
- The phone keeps one layout all game (it must not flip to a small card with nothing to throw).
- `PEGS` and `scene.ts`'s `DEER` and `TIP_H` are measured from the same art: move them together.

## Scoring and rewards

- Each target is 1. A full set (all five targets since your last set) adds `setBonus`.
- `direct_duel` and `party_with_duelists`: the duelists' scores decide. A bystander topping the table changes nothing for the duel.
- Level: extra rings for the duelists only, up to `tiebreakRounds`; still level: the ring closest to the hat; still level (nobody threw): the host decides.
- `party_with_duelists`: everyone but the duelists earns Party points by their own score, `spectatorRewards` (3, 2, 1), via `placeRewards`. Level scores share, a score of 0 earns nothing, and the duelists get none.
- `free_for_all`: placements by score, ties share a place, no duel winner.
- Metrics on the result: scores, sets, the number of scored throws, the physics and gesture versions.

## Tests

| File | What it pins |
| --- | --- |
| `web/src/core/minigames/ringtoss/ringtoss.test.ts` | Practice scores nothing, the server decides the landing, every target is 1, full sets and their bonus, practice rings do not count toward a set, batches and reloads, resent throws count once, duelists are compared and the room is not, spectator rewards, the tiebreak and the closest ring, nobody threw, free-for-all placements, views, starting as a duel game, simulated hands, `snowballs` on the same engines |
| `web/src/core/minigames/ringtoss/flair.test.ts` | Runs, call-outs, the leader, the last five seconds, the one target still needed, which call-out holds the screen |
| `web/src/core/minigames/engines/engines.test.ts` | Gesture mapping, limits and path checks, the controls, deterministic landings, the arc (gravity, drag, a ringer dropping onto its tip), target zones |
| `web/src/ui/ringtoss/scene.test.ts` | The shadow under a flying ring, where rings rest on a peg and how deep a stack goes |
| `e2e/ringtoss.spec.js` | Real pages: practice, swipes and buttons, rings on the TV, the duel to the better duelist; batches and reload with a full set shown; the show (Go, runs, leader, one to go, the last seconds); one phone layout all game |
