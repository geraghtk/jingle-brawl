# Elf Tower Wars

Two teams each own a workshop on the TV, with three lanes between them. In each round the team plans (spends energy on towers and on toys lined up at the door), then both armies march out and everyone watches the TV with a snowball, a shield and a two-person avalanche in hand. Every toy that reaches the other workshop hurts it. It supports `captain_teams` only (`supportedModes` in `web/src/core/minigames/towers/towers.ts`): the two duelists captain the teams, dealt by `web/src/core/minigames/engines/teams.ts`, and play like everyone else.

Game id: `elf_tower_wars`. There are no jobs: every player has every move and their own energy.

## How it plays

The game is played in rounds of two halves (`phase` in `TowerState`), until a workshop falls. `rounds` (8) is the most it may take.

1. `plan`: the field stands still. At the start each team gets its share of the round's energy (`paid`, `incomeOf`). Each player has six cards: three toys (soldier, mice, teddy tank) and three towers (snow, cannon, frost). A player picks a card, then taps where it goes. A toy lines up at the door of a lane (`queue`, shown on every screen, at most `maxQueue` a lane). A tower goes on one of the team's spots at once. The same tower again on its spot goes up a level (to `maxLevel` 3). A dearer kind replaces a cheaper one. Each player pays from their own energy. A player presses Done (`done`) when ready. When every player who is here has said Done, the march starts after `doneMs`. Otherwise it starts when `planMs` runs out.
2. `march` (`toMarch`): the queued toys of both teams walk out one behind the other, in the order they were played, and the battle runs. The phone is quiet: "Watch the TV!" and three reactions (below). Plan moves are refused in a march, and reactions are refused in a plan.

A march ends when the last toy is home or down, never while one is walking. It is not allowed to end before `minMarchMs`. `marchMs` is only a backstop. Then the next round's plan begins.

What happens on the field (`web/src/core/minigames/engines/lanes.ts`, a fixed-step simulation, `stepMs` 100, advanced lazily by `advance`):

- Toys walk a lane towards the other workshop. The armies pass; only towers, a thrown snowball and a shield stop toys.
- A tower hits the toy nearest its base within reach (`targetOf`). A cannon has `splash`: a pack of mice dies to it, a teddy tank shrugs it off, and a pack swamps a one-at-a-time snow tower. A frost lamp does no damage and slows toys in reach.
- A workshop throws at what gets close (`guard`, within `guardReach`), in every lane. A lone toy limps in; a tower in front of the workshop stops it. Attacks have to be massed or timed.
- Toys are sturdier each round: a toy sent in round `r` has `hp * (1 + toughen * (r - 1))`. Its health bar is measured against what it set out with (`healthOf`, `max`).
- Snowball (`zap`): hits the biggest toy in reach on the path, by health it set out with, and of those the one nearest your workshop (`zapTarget`). Nobody picks a toy on a phone. Only the path is sent.
- Shield: closes a lane for `shieldMs`; whatever arrives is stopped.
- Avalanche (`combo`): the first player arms a lane, a second different player on the same lane within `comboMs` sets it off, and everything of theirs on your half takes the damage. Alone it fizzles; with one player on the team a single press is enough.

## Files

| File | What it holds |
| --- | --- |
| `web/src/core/minigames/towers/towers.ts` | The game definition: config, state, plan and march, energy, the ending, simulated hands (`handOffers`, `thoughtful`, `watchful`), the public view |
| `web/src/core/minigames/towers/view.ts` | `TowerView`, `Queued`, `energyOf`, `fieldClock`, `towerView()` |
| `web/src/core/minigames/engines/lanes.ts` | Theme-free lane battle: `send`, `build`, `zap`, `shield`, `arm`, `advance`, `unitAt`, `healthOf`, `zapTarget`, `DEFAULT_LANES` |
| `web/src/core/minigames/engines/teams.ts` | Dealing the two teams |
| `web/src/player/TowerCard.tsx` | The phone: a map of the lanes, six plan cards, three reaction cards, Done |
| `web/src/host/TowerStage.tsx` | The TV: the field, workshops, gates, toys, towers, energy per player, plan clock |
| `web/src/ui/towers/art.tsx` | Pictures and names (`UnitArt`, `TowerArt`, `WorkshopArt`, `towerPiece`, card hints) |
| `web/src/ui/towers/motion.ts` | Tower kick and toy stagger timings |
| `web/src/ui/towers.css` | Styles; `.tw-hud` has a fixed height |
| `web/public/art/towers/` | The pictures: each team piece saved twice, `-a` for team A and `-b` for team B (reds turned green) |
| `tools/art/towers.py` | Generates that art |
| `web/src/sim/towers-sim.ts`, `web/src/sim/towers-report.ts` | `npm run analyze:towers`: battles played by the shared simulator (`arena-sim.ts`), with hands that lean (`handOffers`) |
| `web/src/sim/towers-toys.ts`, `web/src/sim/towers-toys-report.ts` | The toy study: the same battles, with a watcher that follows every toy to its end |
| `web/src/core/minigames/towers/towers.test.ts` | Engine, rules and simulated-hand tests |
| `web/src/ui/towers/art.test.ts`, `web/src/ui/towers/motion.test.ts` | Pictures exist and motion timings |
| `e2e/towers.spec.js` | The game on real pages from the Game Lab |
| `tools/shots/tv-audit.mjs`, `tools/shots/burst.mjs`, `tools/shots/sheet.py` | TV audit at several window sizes, burst capture, contact sheet |

## State and view

`TowerState` (server only): `cfg`, `stage` (`running`, `overtime`, `done`), `phase`, `round`, `phaseAt`, `phaseEndsAt`, `field` (units, both sides' `hp`, towers, cooldowns), `queue`, `teams` (two `TeamState`: `purses`, `active`, `done`, `credit`), `winner`.

`TowerView`: the same without secrets (there are none): `stage`, `phase`, `round`, `rounds`, `phaseAt`, `phaseEndsAt`, `winner`, `rules` (the `LaneParams`, so a screen needs no copy of the numbers), `field`, `queue`, per team `purses`, `active`, `done`. A phone also gets `myTeam`. Side 0 is team A, with its workshop on the left.

Gotchas:

- Views drop empty lists and maps. Read through `towerView()`.
- In `plan`, the field stands still. A screen draws the field at `fieldClock(v, now)`, which is `field.asOf` during a plan and `now` during a march. In a march, a screen glides each toy from its position at `field.asOf` with `unitAt`.
- Energy comes only at the start of a round and goes down only when spent (`energyOf`). There is no clock in it. Unspent energy is kept, up to `purse.max`.
- A dropped phone gets no share of the next round's energy: it goes to teammates who are here (`active`, `present`).
- The room wakes every `tickMs` while toys are on the field, and early to end an empty march (`deadlines`).
- The top and bottom lanes have a gate at each end, and toys come out of it. The middle lane's toys step out of the workshop's side (`gateAt`, `MID_GATE_AT`, `shownAt` in `web/src/host/TowerStage.tsx`). A toy still behind its gate is not drawn.
- The phone sends only the path. Anything else in a `zap` action is dropped by `parse`.
- The phone never loads three.js (this game has none); the TV is HTML and CSS in `cqh` units.
- The engine has a `patch` (mend the workshop) that the game does not expose.

## Tuning

Config is `TowerConfig` (`DEFAULTS` in `towers.ts`); the lane numbers are `rules`, laid over `DEFAULT_LANES` in `lanes.ts` (rules version `1`, game version `2`).

| Setting | Default | Why |
| --- | --- | --- |
| `rounds` | 8 | The most a battle may take; after that the healthier workshop wins |
| `planMs` | 12000 | At most, for the plan half |
| `marchMs` | 45000 | A backstop only; a march lasts until the last toy is home or down |
| `minMarchMs` | 4000 | So a quiet round still reads as a march |
| `doneMs` | 1200 | The march starts this long after everyone says Done |
| `tickMs` | 400 | How often the room wakes while toys are out |
| `rewardBase` | 1 | Party points for each member of the winning team |
| `toughen` | 0.5 | Toys get this much sturdier each round, so it cannot end in a stand-off |
| `income` / `incomeStep` | 16 / 6 | A team's energy in round 1, and more each round; the same for both teams whatever their sizes |
| `minShare` | 4 | A big table gets more so nobody's share falls under this |
| `crowd` | 1 | The bigger team gets this much more for each player it has over the smaller (a share split more ways buys less) |
| `maxQueue` | 5 | Toys one team may line up in one lane in one round |
| `rules.baseHp` | 16 | A workshop's health; set so nearly every battle ends with a workshop down in about two and a half minutes |
| `rules.guard` / `guardReach` | 4 / 0.15 | The workshop's own defence, so attacks must be massed or timed |
| `rules.purse.max` | 24 | The most energy a player can hold |
| `rules.slots` | `[0.2, 0.38]` | Where towers may stand, from the workshop |
| `rules.units.soldier` | cost 2, hp 12, speed 0.1, damage 1 | The steady toy |
| `rules.units.mouse` | cost 3, hp 5, speed 0.13, damage 1, pack of 3 | At 3 it is worth buying next to the soldier and tank |
| `rules.units.tank` | cost 6, hp 32, speed 0.055, damage 3 | Heavier made it the only toy worth buying, lighter made it arrive too often against a defending team |
| `rules.towers.snow` | cost 4, dps 6, range 0.09 | At dps 8 only the tank arrives; at 6 the small toys live |
| `rules.towers.cannon` | cost 7, dps 6, range 0.08, splash 0.06 | The answer to a pack |
| `rules.towers.frost` | cost 5, dps 0, range 0.14, slow 0.5 | Slows what is in reach |
| `rules.levelUp` / `maxLevel` | 0.6 / 3 | A tower built again does 60% more per level |
| `rules.zap`, `zapCost`, `zapMs`, `zapReach`, `zapShare` | 4, 2, 500, 0.55, 0.2 | A snowball takes at least a fifth of what a toy set out with, so it counts against a late tank |
| `rules.combo`, `comboCost`, `comboMs`, `comboEveryMs`, `comboReach`, `comboShare` | 30, 3, 2500, 20000, 0.6, 0.5 | The avalanche takes at least half of what a toy set out with |
| `rules.shieldCost`, `shieldMs`, `shieldEveryMs` | 5, 4000, 12000 | One lane closed for a moment, once every 12 s |

Why the reactions scale with a toy's starting health (`zapShare`, `comboShare`, `zapHurt`, `comboHurt`): toys get sturdier every round (`toughen`), and a flat snowball did nothing to a late tank. Without the per-round toughening nobody's workshop falls, so the reactions scale instead.

Re-check balance:

- `npm run analyze:towers -- --battles 200` (default 200): battles played by the shared simulator, each seat pressing what `handOffers` gives for its leaning. Reports length, how often a workshop falls before the bell, whether the quicker team wins, and whether attack or defence is the better buy. Even teams should be about 50/50 and about 80 s to two and a half minutes; uneven team sizes can swing either way.
- Toy study: `npx vite-node web/src/sim/towers-toys-report.ts -- --battles 300 --match mixed` follows every toy to its end. `--match` is one of `mixed`, `send`, `bdd`, `r2`, `r2v3`, `rounders` (comma lists work). `--tweak '{"tank":{"hp":30}}'` tries a change; `--mode controlled` runs the controlled tables, `--mode check` a self-check, `--mode sweep --tag x` a JSON line per match, `--out dir` saves the tables. Judge a change to a toy or tower on its tables: arrival rate by kind and round, workshop damage per energy, what stopped each kind, what the hands buy per round, and tank arrival by the defence on its lane. All three toys should arrive at similar rates (within about 2 of each other), tanks sent in rounds 2 to 5 should arrive well under half the time, and the match-level numbers must hold. Do not judge by who wins alone.

## Design rules

- Plan, then watch. During a march a phone has only its three reactions, so eyes are on the TV. With everything live at once players stared at their phones.
- A march has no clock on the screens. It ends when the last toy is home or down, never while one is walking (a bell would stop toys dead mid-lane).
- Nobody aims on a phone. A snowball goes at the biggest toy in reach on the path, so stopping a tank is a team shout of a path. Aiming buttons pulled eyes back to the phone.
- The reactions scale with a toy's starting health (`zapShare`, `comboShare`) so they still matter against a late tank.
- Toys get sturdier each round (`toughen`) so the battle cannot end in a stand-off.
- A team gets the same energy whatever its size, plus `crowd` for each extra player. Energy comes in lumps at the start of a round, never by the clock.
- A toy's health bar is measured against what it set out with. Measured against its kind, a sturdy toy's bar stays full while it is hit and towers look as if they do nothing.
- The TV's top bar has a fixed height (`.tw-hud`). Laying the field out again whenever the bar's contents changed size made the whole battle jump.
- Towers stand on the verge beside the path, clear of the toys (`.tw-spot`), so they do not look like they hover on the soldiers.
- Each counter has an answer: a snow tower stops one toy at a time, a cannon stops a pack, a tower built up stops a tank. Judge any change with the toy study tables.
- Simulated hands play as people do (`thoughtful`: read the queue, keep snowballs back, build where the threat is, raise the shield), because balance is judged by them: hands that never look at the queue give false numbers.
- A game never moves chips or gifts: the result recommends rewards and `handoff()` applies them.

## Scoring and rewards

A workshop at 0 health loses (checked in `settle`). If both fall in the same step, the one hit harder fell first and loses; if equal, whoever stopped more toys wins (`stopped`); if equal, the result is `requires_tiebreaker` and the host picks.

If a march ends after the last round (`rounds`), the healthier workshop wins. If level, there is one extra round (`stage` becomes `overtime`, `rounds` goes up by one), once. Still level: whoever stopped more toys, then the host picks, with nobody paid.

The winning team's captain wins the duel, and each member of the winning team gets `rewardBase` Party points (`captainTeams` in `web/src/core/minigames/scoring.ts`). The losing team gets none. `credit` (energy spent) is in the result's `performance` for show only.

## Tests

| Test | Pins |
| --- | --- |
| `web/src/core/minigames/towers/towers.test.ts` (the lane battle) | Walking and gliding, arriving and shields, towers target the toy nearest the base, the guard, counters (pack, cannon, levels), the avalanche takes two, frost and snowball, the same battle in one step or many |
| `web/src/core/minigames/towers/towers.test.ts` (plan, then watch) | A plan opens with the field still and a fair share of energy, planning and queueing rules, the march sends both queues together, a march ends only when the field is empty, sturdier toys and health bars, a battle goes to a fall or eight rounds, nobody waits for nothing, a fallen workshop loses and rewards, last-round and overtime rules, sturdier later toys, reactions in a march, a dropped phone's share, pause, simulated hands play to an end, the duel game starts with four at the table |
| `web/src/core/minigames/towers/towers.test.ts` (tank and hands) | A snowball takes a share of a tank's starting health, snowballs go at the biggest toy, a phone sends only the path, a tank can be stopped by built-up towers, the all-rounder reads the queue, keeps snowballs back and shields |
| `web/src/ui/towers/art.test.ts` | Every picture the game draws exists, team colours, a picture for each tower level |
| `web/src/ui/towers/motion.test.ts` | A tower kicks in time with its shot, toys are out of step with each other |
| `e2e/towers.spec.js` | A plan (a tower goes up, toys line up), then the march on the TV with quiet phones, a fallen workshop loses |
