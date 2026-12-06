# The Great Gift Conveyor

The two duelists captain opposing teams, and everyone else at the table is dealt onto one. Each team has a conveyor belt on the TV. Unfinished toys roll past four stations. Each player works a station from their phone and fits the piece each toy asks for before it has gone by.

It supports one mode, `captain_teams` (read from `supportedModes`): it needs two captains and refuses anything else.

## How it plays

The stages are `running`, `overtime` and `done` (`ConveyorState.stage`).

1. Deal. `dealTeams` makes two balanced teams, split away from last game's teammates where it can (`teamPairs`). Teams are `A` and `B`; the captains are the duelists.
2. Stations. A belt passes four stations in order (`PARTS`: wheels, lights, paint, bow). Each station is a stretch of the belt (`evenZones`, `zone` wide). `crewFor` hands out the stations to the members in turn: a small team doubles up (one phone works two stations, one under the other), a big team shares a station. If a station's whole crew has dropped out, anyone on the team may work it (`mayWork`).
3. Orders. A toy's order says which of `VARIANTS` (3) pieces each station should fit. Both teams get the same orders in the same order. A toy enters at the start of the belt, and the next one a fixed distance (`gap`) behind it.
4. Fitting. When a toy is inside your station, tap the piece it asks for (`fit`). The phone only says which piece and which toy. The room decides, on its own clock, whether the toy was still there. A piece goes on once, and a station cannot be fitted while the toy is between stations.
5. The end of the belt. A toy with every piece right goes on the sleigh (`delivered`). Anything else (a wrong piece, a missing piece) falls in the reject bin (`rejected`).
6. Raccoons. Some orders are a stowaway raccoon instead of a toy (never the first two). Any station's crew can `shoo` it off. One that rides to the end takes a toy off the sleigh (`stolen`), if the team has delivered one.
7. Speed. A belt's level is its own team's deliveries divided by `perLevel`, plus one for each `timeLevelMs` of the round's age, up to `maxLevel`. Its speed is `baseSpeed * (1 + speedStep * level)`.
8. The end. See scoring: first to `quota`, else the bell (`roundMs`), then overtime (`overtimeMs`).

It holds 8 (`maxPlayers`): two crews of four. At a bigger table a duel is best of three (`bestOf`) with a new crew each round, the duelists captain every round, and the first to win two rounds wins the duel (see "A series" in `docs/MINIGAMES.md`).

## Files

| File | What it holds |
| --- | --- |
| `web/src/core/minigames/conveyor/conveyor.ts` | The `GameDefinition`: config, orders, belts per team, fit and shoo, levels, the end, views |
| `web/src/core/minigames/conveyor/view.ts` | `ConveyorView` and `conveyorView()` (normalises a view as it arrives) |
| `web/src/core/minigames/engines/belt.ts` | The theme-free belt: position as of a time plus speed, entry by distance, `next`, `zoneOf`, `evenZones`, `posAt` |
| `web/src/core/minigames/engines/roles.ts` | Jobs on a team: `crewFor`, `mayWork`, `onDuty`, `mayTakeTurn` (the Conveyor uses the first two) |
| `web/src/core/minigames/engines/teams.ts` | `dealTeams`, `assignTeams`, `myTeamOf`, `teamIndexOf`, the bell and tick deadlines (`bellAndTick`, `ringBell`) |
| `web/src/core/minigames/scoring.ts` | `captainTeams`: the result and the winning team's rewards |
| `web/src/core/minigames/pace.ts` | The relaxed pace for this game (`RELAXED`) |
| `web/src/player/ConveyorCard.tsx` | The phone: your station close up, the piece buttons, a race counter, the clock; a player not on a team gets `ArenaWatch` |
| `web/src/host/ConveyorStage.tsx` | The TV: two factory lines, sounds on the TV only |
| `web/src/ui/conveyorBelt.tsx` | The belt as both screens draw it: the TV shows the whole belt, a phone a close-up of one station |
| `web/src/ui/conveyorFactory.tsx`, `web/src/ui/conveyorFactory.css` | The TV's factory line (workshop, a machine for each station, belt, sleigh, bin, effects read off view changes). Sized in `cqh`, so it is one picture at any size |
| `web/src/ui/conveyor.ts`, `web/src/ui/conveyor.css` | Names, colours and marks shared by the card and the stage (`PART_NAMES`, `VARIANT_NAMES`, `VARIANT_COLORS`, `VARIANT_MARKS`, `TEAM_COLORS`) |

The game has no image files: it is drawn in markup and CSS. It has no `npm run analyze:*` script.

## State and view

State (`ConveyorState`, server only): `cfg`, `stage`, `startedAt`, `endsAt`, `orders` (drawn once, at least 24 and four times the quota, used round and round), `teams` (two `TeamState`), `winner`.

Each `TeamState` has `teamId`, `captainId`, `members`, `crew` (who works each station), a `belt`, and `delivered`, `rejected`, `stolen`, `credit` (a share of each delivered toy to those who fitted it, and a quarter for each raccoon shooed).

A toy on a belt is `{ n, want, fitted, by, stowaway }`. Nothing fitted is stored as `-1`, not null, because a stored null would vanish.

The view (`ConveyorView`) is the same for the TV, the console and phones, plus `myTeam` and `myStations` on a phone:

- `stage`, `endsAt`, `quota`, `winner`, `parts`, `variants`, `zones`.
- For each team: `teamId`, `captainId`, `members`, `crew`, `delivered`, `rejected`, `stolen`, `level`, `speed`, `asOf`, and `toys` (`id`, `pos`, `want`, `fitted`, `stowaway`).

A toy's `pos` is as of the belt's `asOf`. A screen draws it where it is now with `posAt(belt, pos, now)`. No message is sent for each frame.

Gotcha: views drop nulls and empty lists and maps. A finished game has no toys, and `winner` can be null or absent. Normalise with `conveyorView()` and compare with `!= null`. On the server, stored state is read through `whole()` and `wholeBelt()`.

## Tuning

| Setting | Default | Why |
| --- | --- | --- |
| `quota` | 8 | Toys needed to win outright |
| `roundMs` | 90000 | The bell (110000 at a relaxed pace) |
| `overtimeMs` | 20000 | Sudden overtime when level at the bell |
| `baseSpeed` | 0.1 | Belt lengths a second at level 0 (0.08 at a relaxed pace) |
| `speedStep` | 0.14 | Each level is this much faster, as a share of the base (0.1 at a relaxed pace) |
| `maxLevel` | 7 | The top speed |
| `perLevel` | 2 | A belt goes up a level for every two toys its own team delivers |
| `timeLevelMs` | 25000 | Both belts go up a level this often, so a stalled round still speeds up |
| `gap` | 0.36 | How far apart toys enter, in belt lengths |
| `zone` | 0.17 | How wide a station's reach is (it must be under `1 / (stations + 1)` and under `gap`) |
| `stowawayChance` | 0.14 | A raccoon is about one order in seven |
| `rewardBase` | 1 | Party points for each member of the winning team |
| `teams` | none | The deal from the experience; otherwise the game deals |

## Design rules

- Each belt runs faster with its own team's deliveries, so the team in front has the harder belt. That keeps a race close.
- Both teams get the same orders in the same order and the same stations, so the race is fair.
- The room settles the belts by its own clock. A late press changes nothing, and settling in one go or in many steps gives the same game.
- Nothing is sent for each frame. A screen works out a toy's place from its position as of a time and the belt's speed.
- A raccoon is never one of the first two orders, because the table is still finding its stations.
- A raccoon that reaches the end takes a toy only if the team has delivered one, so it can never push a score below zero.
- A pause stands the belts still on every screen and picks them up where they were (`shiftTime`).
- Every player works a station. A small team doubles up, a dropped phone's station is open to its team, and a stand-in presses for a dropped teammate.
- The phone is a close-up of one station and shows a toy coming (a lead before and a tail after the station), so there is time to react.
- A piece's variant is told apart by a name, a colour and a mark, so colour is never the only clue.
- The TV's factory line is sized in `cqh`, so it is the same picture at any size, and its effects are read off changes in the view, not decided by the stage.
- The game never moves chips or gifts. It gives the platform a result and a recommended reward, and `handoff()` applies them.

## Scoring and rewards

- First team to `quota` delivered wins at once, whichever got there first by the clock.
- A dead heat (both reach `quota` in the same instant): fewer rejects wins. Level on rejects too: overtime (`overtimeMs`) from that instant, and the first team ahead wins.
- At the bell (`roundMs`), more toys on the sleigh wins.
- Level at the bell: overtime (`overtimeMs`), and the first team ahead wins.
- Still level after overtime: fewer rejects wins.
- Still level: the result needs a tiebreaker (`requires_tiebreaker`), and the host decides.
- The winning team's captain wins the duel. Each member of the winning team earns `rewardBase` Party points, a flat reward.
- Each player's contribution (their share of delivered toys and raccoons shooed) is recorded as `performance`. Metrics: delivered, rejected and stolen for each team, the teams, the belt version.

## Tests

| File | What it pins |
| --- | --- |
| `web/src/core/minigames/conveyor/conveyor.test.ts` | Captains on opposite teams and a crew at every station, small teams doubling up, equal orders, a toy drawn from its position and speed, a piece fits only at your station, sleigh against bin, a belt speeds up with its own team's deliveries and with the round's age, the quota, the bell, overtime, rejects, raccoons, a dropped phone's station, late presses, pause, the bell as a deadline, settling in steps, running as a duel game, bad settings refused |
| `web/src/core/minigames/engines/belt.test.ts` | Entry by distance, riding to the end, position needs no message, speed changes, stepwise settling, rounding never repeats an entry, a stopped belt, stations |
| `web/src/core/minigames/engines/teams.test.ts` | Finding a team, dealing, the bell and tick |
| `web/src/core/minigames/engines/teamwork.test.ts` | Balanced teams, splitting up old teammates, a handed deal is checked, jobs in turn, an open job when its crew drops out |
| `web/src/ui/conveyorFactory.test.ts` | Reading effects off view changes: a piece going on, a raccoon arriving, shooed or taking a toy, the toy that goes in the bin |
| `e2e/conveyor.spec.js` | Real pages: toys roll past, a piece is fitted in time, the working team fills its sleigh and its belt speeds up |
