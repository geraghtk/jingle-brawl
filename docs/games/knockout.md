# Nutcracker Knockout

The guardsman wears a tall black hat and the drum major wears a short plumed cap. At rest the rear glove sits low. A block brings both gloves up to the cheeks. The haymaker draws the elbow back, steps into contact and returns more slowly on a miss.

The two duelists each drive a wind-up robot on the TV from their phone: a quick jab, a slow haymaker, hold to block, tap to dodge. Blows knock parts off, the head goes last, and the first to win two rounds wins the duel. It supports `direct_duel` only (`supportedModes` in `web/src/core/minigames/robots/robots.ts`), so everyone else at the table watches the TV.

Game id: `nutcracker_knockout`. The room is the referee: a phone says what was pressed, `web/src/core/minigames/engines/fight.ts` decides what it did.

## How it plays

A match is up to three rounds (`roundsToWin` 2). A round has stages (`Stage` in `robots.ts`):

1. `intro`: "Round N", then "Fight!" in the last 900 ms. Nothing can be thrown before the bell.
2. `fighting`: both players act in real time until a head comes off or `roundMs` runs out.
3. `ko`: the head flies, the TV and phones show how the round ended (`last.how` is `knockout` or `time`), then the next round starts or the match ends.

Each round is a new fight whose events are numbered from 1 again. A screen that plays each event once keeps the newest number it has shown, and starts again when the numbers do (`takeNew` in `web/src/ui/useHeard.ts`, `shownMark` in `web/src/ui/robots/fx.ts`).
4. `done`: the match is over.

The four moves, all timed by the clock (`FightParams` in `fight.ts`):

- Jab: lands `jabMs` after it starts. A guard stops it and leaves the jabber open for `blockedMs`, which is longer than a jab, so the blocker can always hit back.
- Haymaker (`heavy`): lands `heavyMs` after it starts and takes a whole part. It smashes through a guard: the guard breaks, `smashDamage` still lands, and the blocker is open for `guardBreakMs`.
- Block: held. It stops jabs. Held for `guardMaxMs` it breaks by itself and the fighter is open. Dropping it is always free.
- Dodge: a tap. For `dodgeMs` every punch misses and the puncher is open for `whiffMs`. Then the dodger is exposed for `dodgeRestMs`, so it cannot be spammed.

A punch that lands on a fighter who is still winding up their own is a counter: extra damage (`counter`) and their punch never lands. So a jab beats a haymaker's long wind-up. Two punches landing in the same instant are a trade: both hit, neither is a counter. A fighter who is hit flinches for `flinchMs`. Nothing can be started while punching, guarding or busy (`canPunch`, `canGuard`, `canDodge`).

A robot's health is `hitsPerPart` blows for each of its six `PARTS` (`hat`, `left_shoulder`, `right_shoulder`, `chest_door`, `key`, `head`). Health goes down, parts come off in that order. The part that has been hit but is still on is `loose`. The head comes off last, and that ends the round.

The two robots change sides of the ring every round (`left`, `leftFor`). The deciding round (both one round from winning) is tossed for. Each phone's pads follow the side: the punches sit in the column facing the other robot, block and dodge behind them, and the phone buzzes when the pads swap.

## Files

| File | What it holds |
| --- | --- |
| `web/src/core/minigames/robots/robots.ts` | The game definition: config, state, stages, rounds, sides, ending, simulated hands (`offers`), the public view |
| `web/src/core/minigames/robots/view.ts` | `RobotView` as screens receive it, `robotView()` (puts dropped lists back), `healthPct` |
| `web/src/core/minigames/engines/fight.ts` | Theme-free two-fighter referee: `punch`, `guard`, `dodge`, `settle`, `nextAt`, `shiftFight` |
| `web/src/player/RobotCard.tsx` | The phone: four pads, keyboard keys (A jab, D haymaker, S dodge, Space block), buzz on a blow and on a side swap |
| `web/src/host/RobotStage.tsx` | The TV: corners with names, round pips, health bars, parts strip, clock, the big words, sounds |
| `web/src/ui/robots/scene3d.ts` | The 3D ring and the robots (three.js, loaded with a dynamic import when the game is on). The robots are built from shapes until the modelled nutcracker has loaded, then swapped in place; a failed load keeps the shapes |
| `web/src/ui/robots/nodes.ts` | The modelled nutcracker's node names, the pivots both robots share, and `inkless` (the face's details get no outline) |
| `web/public/art/knockout/nutcracker.glb`, `tools/art/knockout/nutcracker.py` | The guardsman, its drum major counterpart (`web/public/art/knockout/drum-major.glb`) and the Blender script that makes it from its ComfyUI reference (`tools/art/knockout/compare.py` sets the renders beside it) |
| `web/src/ui/robots/arena3d.ts` | The quiet arena round the ring: dim crowd, two trees, warm lights |
| `web/src/ui/robots/fx.ts` | Pure sums for the haymaker wind-up (`windUp`, `heavyPose`, `reachAt`, `keySpeed`) |
| `web/src/ui/robots/look.ts` | Robot colours, part names, the words for each busy state (no three.js) |
| `web/src/ui/toon3d.ts` | The flat toon look and ink outline shared with Mecha Santa |
| `web/src/ui/useScene3d.ts` | Mounts a three.js scene on a canvas and reports when WebGL is missing |
| `web/src/ui/robots.css` | Styles for the pads, bars, corners and stage |
| `web/src/ui/Briefing.tsx` | The how-to lines (`HOW_TO.nutcracker_knockout`) |
| `web/src/host/ArenaStage.tsx`, `web/src/player/GameScreen.tsx` | Map the game id to `RobotStage` and `RobotCard` |
| `web/src/core/minigames/registry.ts` | Registers the game |
| `web/src/core/minigames/robots/robots.test.ts`, `web/src/core/minigames/engines/fight.test.ts` | Rules and engine tests |
| `web/src/ui/robots/fx.test.ts`, `web/src/ui/robots/arena3d.test.ts`, `web/src/ui/robots/nodes.test.ts` | Wind-up maths, crowd placement and model node tests |
| `e2e/robots.spec.js` | The game on real pages from the Game Lab |
| `tools/shots/lab-shots.mjs`, `tools/shots/burst.mjs`, `tools/shots/sheet.py` | Photograph a bots-only game, burst-capture motion, build a contact sheet |

## State and view

`RobotState` (server only, in `game.arena`): `cfg`, `order` (the two duelists; fighter 0 and 1 keep their colour all match), `left` (which fighter is on the left of the TV this round), `stage`, `stageEndsAt` (when the stage moves on; while fighting, the bell), `round`, `wins`, `fight` (the engine's `Fight`), `sudden`, `last`, `landed` (punches landed over the match).

`RobotView` (what a screen receives): the above without the engine internals, plus `maxHealth`, `parts`, `guardMaxMs`, and per fighter `health`, `lost` (parts off, in order), `loose`, `busy`/`busyUntil`, `punch` (`kind`, `at`, `lands`), `guard`, `dodge`. `events` are the last few blows with a running number `n`; each screen plays each event once. A phone also gets `me` and `mySeat`.

Gotchas:

- The view is the fight as it stands at `now` (`settle` is run when projecting), so a punch due by now has already landed. A screen draws a punch in the air from `at` and `lands`; no message is sent per frame.
- Views drop nulls and empty lists and maps. Always read through `robotView()`. State in storage loses empty maps too, so `robots.ts` normalises with `whole()` and the engine with `wholeFight()`.
- Nothing in a fight is secret, so the TV, the console and the phones share one public view.
- The phone never loads three.js. Only `RobotStage` imports the scene, and only with a dynamic import. The scene reads the view each frame and decides nothing.
- The stage is keyed by `instanceId` in `ArenaStage`, so a replay or the real game after practice is a fresh stage.
- A refused press (a pad pressed between rounds, "Not yet") just does nothing on the phone: no message.
- A pause shifts every time in the fight (`shiftFight`): a punch in the air lands as long after the resume as it had left to go.

## Tuning

Config is `RobotConfig` in `robots.ts`; `validateConfig` clamps it. The fight numbers are `DEFAULT_FIGHT` in `fight.ts` (rules version `2`).

| Setting | Default | Why |
| --- | --- | --- |
| `roundsToWin` | 2 (1 to 5) | Best of three |
| `hitsPerPart` | 3 (1 to 4) | Fewer blows make a round over too quickly. A robot's health is `parts x hitsPerPart` = 18 (the engine's own default of 12 is overridden) |
| `introMs` | 3500 | "Round N", then "Fight!" |
| `roundMs` | 60000 | The bell |
| `suddenMs` | 20000 | One extra period if level at the bell |
| `koMs` | 4000 | The head flies before the next round |
| `jabMs` | 340 | What the other side has to read |
| `heavyMs` | 720 | Long enough to be read and dodged, and caught by a jab |
| `jabDamage` | 1 | Eighteen clean jabs empty a robot |
| `heavyDamage` | `hitsPerPart` (3) | A haymaker takes a whole part; six haymakers empty a robot |
| `smashDamage` | 1 | What a haymaker still does through a guard |
| `counter` | 1 | Extra damage for hitting a wind-up |
| `recoverMs` | 300 | The puncher's pause after a hit |
| `blockedMs` | 620 | Longer than a jab, so a blocker can always hit back |
| `whiffMs` | 1200 | A dodge timed well earns a haymaker, timed late a jab |
| `flinchMs` | 280 | Nothing can be done while hit |
| `dodgeMs` | 380 | How long punches miss |
| `dodgeRestMs` | 400 | Exposed afterwards: a dodge cannot be spammed |
| `guardMaxMs` | 1600 | Holding a block for ever loses to haymakers |
| `guardBreakMs` | 850 | Open after a broken guard |

Habits are tested against each other in `fight.test.ts`: mashing jabs loses to block then jab, mashing haymakers loses to jabs, a held block loses to haymakers, a well-timed dodge beats both punches, endless dodging loses to a jab timed for when it runs out. When a number changes, those tests say which habit lost its answer. The game has no analyze script and no relaxed-pace entry in `web/src/core/minigames/pace.ts` (a boxing match is no easier slowed down).

## Design rules

- Every move has an answer. A jab loses to a guard, a haymaker to a dodge or a jab, a guard to a haymaker, a dodge to a timed jab. Keep the habit tests passing.
- A phone never says what to press. It says what happened to the robot ("Blocked! You are open", "Your hat is loose"). The haymaker wind-up on the TV is the only warning, so it is a show (the shoulder turns and the elbow draws back, the glove swells, the key races).
- Nothing in the arena may compete with the robots: a dim, still crowd that moves only when a blow lands, plain trees, one warm light colour. A brighter, busier arena read as too busy.
- Eyes on the TV, thumbs on the phone: four large pads, no text to read mid-fight.
- The fighters swap sides every round so neither keeps the side their thumbs prefer; the pads follow the robot's side.
- A game never moves chips or gifts. It returns a result, and `handoff()` gives the duel its winner only for a `resolved` result.
- The room decides every blow. A phone's tap time is never trusted for damage.
- Health is shown two ways on every screen: parts that have come off, and a bar for how close the next one is.

## Scoring and rewards

A round goes to whoever knocks the head off. At the bell the robot with more health wins the round (`how: 'time'`). Level health goes to sudden death: both robots drop to 1 health and the next hit takes the head, for `suddenMs`. Still level after that, the match ends with `nobody could finish it`.

The match goes to the first to `roundsToWin` rounds. If rounds are level, the one who landed more punches over the whole match wins. If that is level too (two robots that never throw), the result is `requires_tiebreaker` and the host picks. There are no Party point rewards; the result names the winning duelist (`headToHead` in `web/src/core/minigames/scoring.ts`) and the duel resolves from it.

## Tests

| Test | Pins |
| --- | --- |
| `web/src/core/minigames/robots/robots.test.ts` | Bell and intro, duelists only, three blows a part and the head last, haymaker takes a whole part, block and dodge in the view without a new message, a round is not over in a handful of blows, sides swap and the decider is tossed, best of three, sudden death, no punches goes to the host, a late punch changes nothing, pause, settings limits, duel-game start with six at the table, simulated hands play a whole match |
| `web/src/core/minigames/engines/fight.test.ts` | Each rule of the engine and the habit matchups above |
| `web/src/ui/robots/fx.test.ts` | The wind-up runs 0 to 1, the loaded pose holds, the glove extends at impact and comes back more slowly after a miss |
| `web/src/ui/robots/arena3d.test.ts` | The crowd sits behind the ring, never on the camera side |
| `e2e/robots.spec.js` | Phones as controllers, the room lands the punches, parts come off, the head last |
