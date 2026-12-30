# Mecha Santa Mayhem

Two teams each drive a giant workshop loader with Santa in the cab along the same rooftop course. Every player has a job (a leg, the balance or the arms), nothing on the phone says when to press, and the team calls it out. The first robot over the line wins. It supports `captain_teams` only (`supportedModes` in `web/src/core/minigames/mecha/mecha.ts`): the two duelists captain the teams, which are dealt by `web/src/core/minigames/engines/teams.ts`, and they take a job like everyone else.

Game id: `mecha_santa`. The room settles everything by the clock; nothing is sent per frame.

## How it plays

The game has stages `running`, `overtime` and `done`. There is no lobby inside the game: after the Ready check (`web/src/ui/Briefing.tsx`) the race starts.

Four jobs (`JOBS` in `web/src/core/minigames/mecha/view.ts`), dealt by `crewFor` in `web/src/core/minigames/engines/roles.ts`: left leg, right leg, balance, arms. A small team doubles up (one player has two jobs, both pads on their screen). A big team shares (two players on a job). A job whose whole crew has dropped is open to anyone on the team.

Every part moves whenever its player presses. Nothing is refused for being the wrong moment, and every mistake costs time and mends itself (`web/src/core/minigames/engines/walker.ts`):

- Legs: step in turn. The same leg twice is a stumble. A step started just as the last foot lands is "in stride" and goes further. A step while a foot is still in the air trips it, except in the last `graceMs`.
- Balance: every step kicks the lean towards its own side, and the lean grows by itself (`lean * e^(kt)`), so the moment it topples is exact. A push sets it back. At full lean it topples and the robot is down for `toppleMs`.
- Arms: `smash` hits a wall (`wallHits` hits break it) and `grab` takes a rocket candle (carries the robot forward `boost`). Arms at nothing lurch the robot.
- Gap: both legs must jump within `jumpWindowMs`. A lone jump gives up after the window. A step into the gap falls in and climbs out. A jump with no gap is a slow hop.
- Climb (a chimney stack): arms `grab` it, then legs step up the rungs in turn. The same leg twice slips down a rung. A jump lets go. Over the top is a vault.
- Rope (over a wide gap): arms `grab` it. It swings by the clock (`swingAt`). Both legs jump to let go, judged at the first leg's press: forward enough in the swing and it lands across, else it drops into the gap. A push from the balance makes the good moment longer.
- Ice: a stretch where the lean grows `iceLean` times as fast.

Each team's view says what it is coming up to (`ahead`, `comingUp` within 12 course units) and the phones of the jobs it takes (`NEEDS` in `view.ts`) show its name and recipe (`OBSTACLE_RECIPE` in `web/src/ui/mecha/look.ts`). It says what and never when.

A new course is laid out for every race (`web/src/core/minigames/mecha/course.ts`, `makeCourse`). Both teams run the same course and get the same kicks (`chance(course.seed, i)`).

It holds 8 (`maxPlayers`): two crews of four. At a bigger table a duel is best of three (`bestOf`) with a new crew each round, the duelists captain every round, and the first to win two rounds wins the duel (see "A series" in `docs/MINIGAMES.md`).

## Files

| File | What it holds |
| --- | --- |
| `web/src/core/minigames/mecha/mecha.ts` | The game definition: config, state, validation, bell and overtime, simulated hands (`offers`), the public view, `CLASSIC_COURSE` for tests |
| `web/src/core/minigames/mecha/view.ts` | `MechaView`, `JOBS`, `JOB_NAMES`, `NEEDS`, `mechaView()` |
| `web/src/core/minigames/mecha/course.ts` | Course generation (`makeCourse`, `COURSE_RULES`, `TROUBLE`) and `courseFaults` |
| `web/src/core/minigames/engines/walker.ts` | Theme-free robot: step, jump, push, smash, grab, topple, climb, rope, ice, `comingUp` |
| `web/src/core/minigames/engines/roles.ts` | Jobs on a team: `crewFor`, `mayWork`, `onDuty` |
| `web/src/core/minigames/engines/teams.ts` | Dealing the two teams, the bell, `myTeamOf` |
| `web/src/core/minigames/pace.ts` | The relaxed-pace changes for `mecha_santa` |
| `web/src/player/MechaCard.tsx` | The phone: the pads for your jobs, what has just happened, the recipe for what is coming |
| `web/src/host/MechaStage.tsx` | The TV: crews, lean meters, course bar, clock, big words, sounds |
| `web/src/ui/mecha/scene3d.ts` | The 3D rooftops and both robots (three.js, dynamic import). The robots are built from shapes until the modelled Santa has loaded, then swapped in place; if both models fail, the shapes keep moving |
| `web/src/ui/mecha/nodes.ts` | The modelled Santa's node names (`santaNodes`), the pivots both robots share (`SANTA`), the materials by role, and `inkless` (the painted-on face and the flame get no outline) |
| `web/public/art/mecha/workshop-loader.glb`, `tools/art/mecha/loader.py` | Workshop Loader, the default for both teams. Santa rides in the open cab. The pompom and rear fan use the aerial and key pivots. The cab stands back from chimney rungs, the rear rack clears the far edge on landing and both claws share a swing bar. These offsets only affect drawing. |
| `web/public/art/mecha/mecha_santa.glb`, `tools/art/mecha/santa.py` | Clockwork V3 loads if Workshop Loader is unavailable or lacks required nodes. See [the model guide](../MODEL_REVIEW.md) for the comparison workflow. |
| `web/src/ui/toonModel.ts` | A Blender model in the house look: toon steps and an ink hull |
| `web/src/ui/mecha/fx.ts` | Pure scene sums: camera punch, touchdown, split picture (`splitFor`, `STRIPS`), rope hang (`hangAt`), vault (`vaultAt`), a fall (`fallLean`: flat on the roof where there is room; against a wall or a stack in the way it falls back off it, never through the bricks) |
| `web/src/ui/mecha/look.ts` | Colours, job signs, obstacle names and recipes, event and busy words |
| `web/src/ui/mecha/obstacles.ts` | Three.js course pieces. Brick chimneys have one brass hold per rung. The striped gantry stays fixed while the pulley, twisted rope and handle turn together. A frosted blue lip and icicles mark the slippery stretch. Each snow wall loses blocks from the top down using that team's hit count. |
| `web/src/ui/toon3d.ts` | The toon look shared with Nutcracker Knockout |
| `web/src/ui/mecha.css` | Styles, including the strip labels `.ms-strip` |
| `web/src/sim/mecha-sim.ts`, `web/src/sim/mecha-report.ts` | `npm run analyze:mecha`: races played by the shared simulator (`arena-sim.ts`), with Mecha's own slips and measures |
| `web/src/core/minigames/mecha/mecha.test.ts`, `web/src/core/minigames/mecha/course.test.ts`, `web/src/core/minigames/engines/walker.test.ts`, `web/src/ui/mecha/fx.test.ts`, `web/src/ui/mecha/nodes.test.ts` | Tests |
| `e2e/mecha.spec.js` | The game on real pages from the Game Lab |
| `tools/shots/burst.mjs`, `tools/shots/sheet.py` | Burst capture and contact sheet for motion checks |

## State and view

`MechaState` (server only): `cfg`, `stage`, `startedAt`, `endsAt`, `course` (`length`, `seed`, `obstacles`), `teams` (two `TeamState`), `winner`. A `TeamState` has `members`, `crew` (who does each job), `turn` (counts, used by simulated hands), `walk` (this robot's own numbers, with `lightFoot` applied to `stride`), `walker`, and `credit` (what each member did, for show: it is not paid).

`MechaView`: `stage`, `startedAt`, `endsAt`, `winner`, `course`, and per team `crew`, `walk`, `walker` and `ahead`. A phone also gets `myTeam` and `myJobs`. The walker is the robot as it stood at `now`, with the times of what it is in the middle of. A screen works out the present from them: `posAt`, `leanAt`, `swingAt`, `climbAt`.

Gotchas:

- Views drop empty lists and maps. Read through `mechaView()`, which puts `crew`, `members`, `hits` and `taken` back.
- A job is a number in `JOBS` order (0 left, 1 right, 2 balance, 3 arms). `NEEDS` lists the jobs each obstacle takes.
- The TV scene builds the course once from the first view (length and obstacles never change). The stage is keyed by `instanceId` in `web/src/host/ArenaStage.tsx`, so a replay or the real game after practice gets a fresh scene. Without the key the next race would be played on the last race's rooftops.
- The phone never loads three.js.
- Two who share a job may both press at any time. They must agree who does, or the leg goes twice and stumbles. Only simulated hands take turns (`onDuty`).
- When the robots are more than `SPLIT_AT` (15) apart the TV splits into a strip each, and joins again within `JOIN_AT` (12). The labels `.ms-strip` in `mecha.css` must match `STRIPS`.
- A dropped phone's seat is covered by a stand-in that presses what a practice bot would (`standIns` in `web/src/core/bots.ts`, only in a running `captain_teams` game).

## Tuning

Config is `MechaConfig` (`DEFAULTS` in `mecha.ts`), walk numbers are `DEFAULT_WALK` in `walker.ts` (rules version `2`).

| Setting | Default | Why |
| --- | --- | --- |
| `roundMs` | 180000 | An average team of four is over the line in about a minute, a slow one in about a minute and a half: the bell is for a team in real trouble |
| `overtimeMs` | 15000 | One extra period if dead level |
| `rewardBase` | 1 | Party points for each member of the winning team |
| `length` | 96 | Course length, the same for both teams |
| `lightFoot` | `{ 2: 1.13, 3: 1.02 }` | A team of two or three has fewer hands for four jobs, so its stride is longer; set from `npm run analyze:mecha` so team size does not decide a race |
| `generate` | true | A new course each race; giving `obstacles` switches it off |
| `walk.stride` | 2 | Course units a step goes |
| `walk.stepMs` | 520 | A step, start to landing |
| `walk.strideMs` / `strideBonus` | 320 / 1.3 | Window and factor for an in-stride step |
| `walk.stumbleMs` | 1100 | Same leg twice, or a trip |
| `walk.kick` | 0.11 | Lean added by a step, scaled 0.4 to 1.6 by the seeded chance |
| `walk.leanRate` | 0.55 | Lean grows by `e^(leanRate * s)` |
| `walk.push` / `pushMs` | 0.3 / 220 | A push of the balance and the gap between pushes |
| `walk.toppleMs` | 2500 | Getting up after a fall |
| `walk.wallHits` / `hitMs` | 4 / 260 | Hits to break a wall, and the gap between hits |
| `walk.reach` | 2.4 | How close the arms must be to a wall, candle, climb or rope |
| `walk.jumpWindowMs` / `jumpMs` / `misjumpMs` | 900 / 800 / 700 | Both legs within the window; in the air; a lone jump giving up |
| `walk.climbMs` | 2600 | Out of a gap after falling in |
| `walk.boost` / `boostMs` | 7 / 900 | How far and how long a candle carries |
| `walk.graceMs` | 130 | A step this close to the landing is only early, not a trip |
| `walk.hop` | 0.5 | A jump with no gap goes this many strides |
| `walk.rungs` / `rungMs` / `slipMs` | 4 / 380 / 700 | A climb |
| `walk.pullMs` / `vaultMs` / `vault` | 300 / 700 / 3.5 | Arms pulling in, over the top, how far past |
| `walk.swingMs` / `swingGood` / `swingPumped` | 1800 / 0.5 / 0.1 | Rope swing period, and how far forward to let go (less once pushed) |
| `walk.iceLean` | 2 | Lean grows this many times as fast on ice |

Course rules (`COURSE_RULES`): nothing before 10 or within 9 of the line, 6 obstacles with a trouble budget of 13, 3 rocket candles, 4 units of clear roof between things. Each course has one wall, gap, ice, climb and rope, the rest chosen to fit the budget, and never two hard ones (climb, rope) in a row. Trouble per kind (`TROUBLE`): wall 2, gap 2, ice 1, climb 3, rope 3. Widths: gap 4, rope 7, ice 9. The budget makes every race about as long, so no course is unfair; only the order changes.

Relaxed pace (`RELAXED.mecha_santa`): `roundMs` 240000, `walk.leanRate` 0.42, `graceMs` 220, `jumpWindowMs` 1300.

Re-check balance: `npm run analyze:mecha -- --races 300` (default 300). It plays races on the shared simulator with quick, average and slow hands (`QUICK`, `AVERAGE`, `SLOW` in `mecha-sim.ts`: a reaction time, and a slip rate for the wrong way on the balance, a step for a jump, or an eager leg going twice) and reports race length, how often the bell is reached, whether the better team wins, and what a weak player costs in each job. `npm run analyze:game -- mecha_santa` and `npm run test:balance` cover the shared checks. Change `lightFoot` or `walk` only with a fresh report.

## Design rules

- A phone never tells a player when to press. The fun is the team calling it out. A pad never lights up, changes or counts down; the phone says only what has just happened to the robot, and what is coming up and what it needs, never when.
- Every job has a colour of its own (`JOB_COLORS` in `web/src/ui/mecha/look.ts`), the same on the shared screen and the phones. The shared screen says whose move it is: the job's chip lights and its part of the robot glows in its colour while that job is wanted (`dueJobs` in `web/src/core/minigames/mecha/view.ts`; the glow is sprites placed over the legs, arms and body in `web/src/ui/mecha/scene3d.ts`). A job is lit for what is ahead only once it is in reach: until then the legs are lit, to walk up to it. A phone's buttons are its job's colour, always, and still never light, change or count down.
- Nothing is refused for being the wrong moment. A press at the wrong time costs time (a trip, a bonk, a lurch), so there is a reason to talk and no dead end.
- Both teams get the same course and the same kicks, so a race is decided by the teams, not the dice.
- Every course has the same trouble budget, so races are about the same length. Never place two hard obstacles in a row: they need three jobs to talk at once.
- Time is exact. The topple moment, a landing and a swing are computed from times, so settling in one go or in steps gives the same race (tested).
- A small team strides further (`lightFoot`) so team size does not decide a race. Adjust it from the simulation, not by feel.
- Shared jobs are free for both to press, not in turns. The two must agree.
- A game never moves chips or gifts: the result recommends rewards and `handoff()` applies them.
- The phone shows only the pads of your own jobs. A pad you may not use is not on your screen.

## Scoring and rewards

First over the line wins (`finishedAt`). If both cross in the same moment, the team with fewer tumbles (`slips`) wins. At the bell the robot further along wins. If dead level, overtime runs once for `overtimeMs`. If still level, fewer tumbles wins. If that is level too, the result is `requires_tiebreaker` and the host picks, with nobody paid.

The winning team's captain wins the duel, and each member of the winning team gets `rewardBase` Party points (`captainTeams` in `web/src/core/minigames/scoring.ts`). The losing team gets none. `credit` per player is recorded in the result's `performance` for show only.

## Tests

| Test | Pins |
| --- | --- |
| `web/src/core/minigames/mecha/mecha.test.ts` | Teams and jobs for any team size, only your own job, a step moves only your own robot, the view is public with the phone's team and jobs, first over the line wins and rewards, a team can walk the whole course, bell and overtime and the host tiebreak, a dropped phone's job opens to its team, shared jobs both press, `lightFoot`, pause, settling in one go equals in steps, the duel game starts with four at the table, a generated course keeps the rules and a team can beat it, `ahead` appears only when close, config checks |
| `web/src/core/minigames/mecha/course.test.ts` | Same numbers give the same course, 500 courses keep the rules with one of each and equal trouble, `courseFaults` names the faults |
| `web/src/core/minigames/engines/walker.test.ts` | Legs, stride, lean and exact topple time, walls, gaps, boosts, climbs, ropes, ice, `comingUp`, pause, determinism |
| `web/src/ui/mecha/fx.test.ts` | Camera punch, touchdown fires once, the split picture and its strips, the rope hang, the vault goes over a stack and never through it |
| `web/src/ui/mecha/obstacles.test.ts` | Rung positions, vault clearance, swing contacts, ice width, wall damage and late arrival |
| `e2e/mecha.spec.js` | Your job is your pad, legs in turn move the robot on the TV, the same leg twice stumbles, first over the line wins |
