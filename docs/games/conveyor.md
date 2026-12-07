# The Great Gift Conveyor

The two duelists captain opposing teams, and everyone else at the table is dealt onto one. Each team has a conveyor belt on the TV. Unfinished toys of four kinds roll past four stations. Each player works a station from their phone and fits the piece that matches the toy before it has gone by. A wrong piece makes a creature, and once the game is decided the creatures are paraded.

It supports one mode, `captain_teams` (read from `supportedModes`): it needs two captains and refuses anything else.

## How it plays

The stages are `running`, `overtime`, `parade` and `done` (`ConveyorState.stage`).

1. Deal. `dealTeams` makes two balanced teams, split away from last game's teammates where it can (`teamPairs`). Teams are `A` and `B`; the captains are the duelists.
2. Stations. A belt passes four stations in order (`PARTS`: base, body, sides, top). Each station is a stretch of the belt (`evenZones`, `zone` wide). `crewFor` hands out the stations to the members in turn: a small team doubles up (one phone works two stations, one under the other), a big team shares a station. If a station's whole crew has dropped out, anyone on the team may work it (`mayWork`). Crews and stations never change during a game.
3. Kinds. A toy is one of four kinds (`KINDS`: bear, robot, train, car). What fits at a station depends only on the kind of the piece: bear legs, tummy, arms, head; robot tracks, chest, arms, head; train plough, boiler, pistons, funnel; car wheels, body, doors, roof (`PIECE_NAMES` in `words.ts`).
4. Orders. Each order is a toy of one kind (`kind`), what each station should get (`want`), and the three pieces each station offers (`choices`: the right one and two other kinds, shuffled). All of it is drawn from the game's seeded rng when the orders are made (`makeOrders`), so both teams get the same orders, the same pieces on the same buttons. A toy enters at the start of the belt, and the next one a fixed distance (`gap`) behind it.
5. Mixed orders. The faster the belt, the stranger the orders: each ordinary order is also drawn as a mix (`mixed`: one station wants another kind's piece, with that piece among its choices) and given a number (`mixAt`). A belt uses the mix when the share for its own level (`mixShare`: `mixStep` a level, up to `mixCap`; none at level 0) is above that number (`orderAt`, when the toy enters). So both teams at the same level get the same toy, a mix at one level stays a mix higher up, and the team in front gets more of them. A mix is worth one and drawn at the usual size; its tag names the other kind's piece and shows it.
6. Bosses. Every `bossEvery`th order (never one of the first three, never a raccoon) is a boss: a mix on purpose, where one station wants another kind's piece ("a bear with train pistons"). It is drawn bigger, and it is worth two on the sleigh.
7. Fitting. When a toy is inside your station, tap one of its three pieces (`fit`, whose `variant` is the kind fitted; it must be one of that station's `choices`). The phone only says which piece and which toy. The room decides, on its own clock, whether the toy was still there. A piece goes on once, and a station cannot be fitted while the toy is between stations.
8. The end of the belt. Every piece right: the toy goes on the sleigh (`delivered`, two for a boss). Every piece on but one or more wrong: a creature. It leaves by its own chute, it counts as a reject (`rejected`) for every rule, and the team keeps it (`creatures`, the newest `KEEP_CREATURES`; `made` counts them all) with what it was meant to be, what went on it, who fitted each piece, how many are wrong and its name. A piece missing: the toy is unfinished and falls in the bin (a reject too).
9. Names. `creatureName(meant, fitted, want)` builds a name from the parts with the word tables in `words.ts`: every piece wrong, "A Bear, Allegedly"; pieces of two or more other kinds, "The Train Wreck"; one other kind with the top, a title ("Sir Beep the Bear"); one other kind below the top, an adjective ("The Huggable Express"). It is pure, the same parts give the same name, and a name is never empty and never over 24 characters.
10. Raccoons. Some orders are a stowaway raccoon instead of a toy (never the first two). Any station's crew can `shoo` it off. One that rides to the end takes a toy off the sleigh (`stolen`), if the team has delivered one.
11. Speed. A team's `ease` goes up one for each toy it loses (the bin, or a creature) and down one for each it delivers, between 0 and `(maxLevel - minLevel) * easeEvery`. A belt's level is its own team's deliveries divided by `perLevel`, less `ease` divided by `easeEvery` (both rounded down), kept between `minLevel` (-4) and `maxLevel` (`levelAt`). A level below 0 is a belt slower than the opening one, so a team that is losing toys gets a belt it can keep up with. The clock never speeds a belt up. Its speed is `baseSpeed * (1 + speedStep * level)`.
12. The decision. See scoring: first to `quota`. There is no round clock; a long stop (`roundMs`) ends a game nobody is finishing, then overtime (`overtimeMs`). The shared screen's banner reads "First to 8 toys wins"; seconds show only in overtime or in the last 20 s before the long stop (`LAST_SECS`: "Last toys! 12s · most toys wins"), the same on the phone.
13. The parade. When the game is decided and either team made a creature, the belts stop and the stage is `parade`. The line-up (`paradeOf`) is up to `PARADE` (4) creatures from both teams, the most wrong pieces first, then the newest. Each has the floor for `paradeMs` in line-up order (`paradeTurn` in `view.ts` says whose turn it is). The winner is settled already (`winner`) and every screen shows it. On the shared screen the cards turn over one at a time with the creature's name, its team and "Built by ..." (`buildersOf`); a phone shows the one that has the floor. Nobody presses anything. When the last has had its turn the game ends. No creatures: it ends at once.

It holds 8 (`maxPlayers`): two crews of four. At a bigger table a duel is best of three (`bestOf`) with a new crew each round, the duelists captain every round, and the first to win two rounds wins the duel (see "A series" in `docs/MINIGAMES.md`).

## Files

| File | What it holds |
| --- | --- |
| `web/src/core/minigames/conveyor/conveyor.ts` | The `GameDefinition`: config, kinds, orders and bosses, belts per team, fit and shoo, creatures and their names, levels, the decision, the parade, views |
| `web/src/core/minigames/conveyor/words.ts` | Every word players read: kind names, piece names, station signs, and the tables a creature's name is made from |
| `web/src/core/minigames/conveyor/view.ts` | `ConveyorView` and `conveyorView()` (normalises a view as it arrives) |
| `web/src/core/minigames/engines/belt.ts` | The theme-free belt: position as of a time plus speed, entry by distance, `next`, `zoneOf`, `evenZones`, `posAt` |
| `web/src/core/minigames/engines/roles.ts` | Jobs on a team: `crewFor`, `mayWork`, `onDuty`, `mayTakeTurn` (the Conveyor uses the first two) |
| `web/src/core/minigames/engines/teams.ts` | `dealTeams`, `assignTeams`, `myTeamOf`, `teamIndexOf`, the bell and tick deadlines (`bellAndTick`, `ringBell`) |
| `web/src/core/minigames/scoring.ts` | `captainTeams`: the result and the winning team's rewards |
| `web/src/core/minigames/pace.ts` | The relaxed pace for this game (`RELAXED`) |
| `web/src/player/ConveyorCard.tsx` | The phone: your station close up, the three pieces (a small drawing and a name each), a race counter, the clock; in the parade the creature that has the floor, with who built it. A player not on a team gets `ArenaWatch` |
| `web/src/host/ConveyorStage.tsx` | The TV: two factory lines, each with a sleigh, a creature chute and a bin; a creature's name as it tumbles out; the parade panel; sounds on the TV only |
| `web/src/ui/conveyorBelt.tsx` | The toys and the belt as both screens draw them: `ToyPiece` (a piece's picture in place on the skeleton), `PieceIcon`'s crop from `conveyorArt.ts`, `ToyFigure`, `Toy`, `CreatureFigure`, `PieceIcon`, `KindIcon`, `ToyTag`, `Belt` |
| `web/src/ui/conveyorFactory.tsx`, `web/src/ui/conveyorFactory.css` | The TV's factory line (workshop, a machine for each station, belt, sleigh, chute, bin, effects read off view changes) and `ParadePanel`. Sized in `cqh`, so it is one picture at any size |
| `web/src/ui/conveyor.ts`, `web/src/ui/conveyor.css` | Colours and words shared by the card and the stage (`TEAM_COLORS`, `KIND_COLORS`, `kindName`, `pieceName`, `stationName`, `orderName`) |

The toys' pieces and the raccoon are pictures (`web/public/art/conveyor/`, made by `tools/art/conveyor.py` and cut and placed by `tools/art/conveyor_place.py`, which also writes `web/src/ui/conveyorArt.ts`); so are the factory's props (the wall, the four tools, the hopper, the checker, the sleigh in each team's colour, the bin). The belt, the signs and the effects are drawn in markup. Run it in the simulator with `npm run analyze:game -- gift_conveyor`. Simulated 3 v 3 tables with the long stop set far away: every game ended with a team first to 8; the median game is 59 s for a friends table, 56 s steady, 46 s gamers, 108 s family and 260 s (172 to 353) for a table of children only.

## State and view

State (`ConveyorState`, server only; its one deadline is `parade`): `cfg`, `stage`, `startedAt`, `endsAt`, `orders` (drawn once, at least 24 and four times the quota, used round and round), `teams` (two `TeamState`), `winner`, `parade`.

Each `TeamState` has `teamId`, `captainId`, `members`, `crew` (who works each station), a `belt`, and `delivered`, `rejected`, `stolen`, `made`, `creatures`, `ease`, `credit` (a share of each delivered toy to those who fitted it, and a quarter for each raccoon shooed).

A toy on a belt is `{ n, kind, want, choices, boss, fitted, by, stowaway }`. Kinds are stored as indexes into `KINDS`. Nothing fitted is stored as `-1`, not null, because a stored null would vanish. A creature is `{ id, teamId, kind, boss, want, fitted, by, wrong, name, at }`.

`parade` is `{ endsAt, stepMs, candidates, reason }`: when the parade ends, how long each creature has the floor, the line-up (creature ids) and why the game was won.

The view (`ConveyorView`) is the same for the TV, the console and phones, plus `myTeam` and `myStations` on a phone:

- `stage`, `endsAt`, `quota`, `winner`, `kinds`, `parts`, `variants`, `zones`, `parade` (`endsAt`, `stepMs`, `candidates`).
- For each team: `teamId`, `captainId`, `members`, `crew`, `delivered`, `rejected`, `stolen`, `made`, `creatures`, `level`, `speed`, `asOf`, and `toys` (`id`, `pos`, `kind`, `boss`, `want`, `choices`, `fitted`, `stowaway`).

A toy's `pos` is as of the belt's `asOf`. A screen draws it where it is now with `posAt(belt, pos, now)`. No message is sent for each frame.

Gotcha: views drop nulls and empty lists and maps. A finished game has no toys, `winner` can be null or absent, and Normalise with `conveyorView()` and compare with `!= null`. On the server, stored state is read through `whole()` and `wholeBelt()`.

## Tuning

| Setting | Default | Why |
| --- | --- | --- |
| `quota` | 8 | Toys needed to win outright |
| `roundMs` | 240000 | A long stop for a game nobody is finishing: more toys wins, level goes to overtime |
| `overtimeMs` | 20000 | Sudden overtime when level at the long stop |
| `baseSpeed` | 0.1 | Belt lengths a second at level 0 (0.08 at a relaxed pace) |
| `speedStep` | 0.14 | Each level is this much faster, as a share of the base (0.1 at a relaxed pace) |
| `maxLevel` | 7 | The top speed |
| `minLevel` | -4 | The slowest belt: a team that keeps losing toys is eased down to it |
| `perLevel` | 2 | A belt goes up a level for every two toys its own team delivers |
| `easeEvery` | 2 | A belt comes down a level for every two toys its team has lost and not made up for |
| `gap` | 0.36 | How far apart toys enter, in belt lengths |
| `zone` | 0.17 | How wide a station's reach is (it must be under `1 / (stations + 1)` and under `gap`) |
| `stowawayChance` | 0.14 | A raccoon is about one order in seven |
| `bossEvery` | 6 | Every sixth order is a boss (never one of the first three); 0: none |
| `paradeMs` | 3200 | How long each creature has the floor in the parade (at least 1000) |
| `slipChance` | 0.06 | How often a simulated hand at the top skill fits a wrong piece |
| `slipSpread` | 0.3 | How much more often a beginner does, times `(1 - skill)` squared |
| `mixStep` | 0.12 | The share of ordinary orders that ask for a mix grows this much with each level of the belt (none at level 0) |
| `mixCap` | 0.6 | The most that share can be |
| `rewardBase` | 1 | Party points for each member of the winning team |
| `teams` | none | The deal from the experience; otherwise the game deals |

## Design rules

- Any kind's piece lines up with any other kind's in every slot: every piece is a picture on the one skeleton (the top meets the body at one line, the body the base at another, a side tucks behind the body's edge, and every body is about as wide). That is what makes a creature.
- A kind is told apart by its silhouette and its name, and has a colour family; colour is never the only clue. A piece not fitted yet is the one the order asks for, pale and grey.
- A creature never decides the duel. It counts as a reject for every existing rule (the long stop, overtime, the dead heat's "fewer rejects"), and the winner is settled before the parade, which is only a show.
- A mix depends only on the order and the belt's level, drawn when the orders are made, so it is never a coin tossed for one team and not the other.
- Both teams get the same orders in the same order: the same kinds, the same pieces on the same buttons, the same bosses and raccoons, and the same stations.
- Each belt runs faster with its own team's deliveries, so the team in front has the harder belt. That keeps a race close. A belt eases down with the toys its team loses, so every table reaches the quota without a round clock.
- The room settles the belts by its own clock. A late press changes nothing, and settling in one go or in many steps gives the same game.
- Nothing is sent for each frame. A screen works out a toy's place from its position as of a time and the belt's speed.
- A raccoon is never one of the first two orders, and a boss never one of the first three: the table is still finding its stations.
- A raccoon that reaches the end takes a toy only if the team has delivered one, so it can never push a score below zero.
- A pause stands the belts still on every screen and picks them up where they were, and moves the parade's deadline with it (`shiftTime`).
- Every player works a station. A small team doubles up, a dropped phone's station is open to its team, and a stand-in presses for a dropped teammate.
- Nothing in the game is open to a watcher: the parade is a show with nothing to press.
- A simulated hand fits a wrong piece now and then, more often the less skilled it is (`ctx.skill`); one of the wrong pieces on offer. Given no skill it never does.
- The phone never shows the toy or says which piece it wants: that is on the shared screen only (the toy's tag and the pale picture of the missing piece), so every player keeps their eyes there and looks down only to find the piece. The phone says when a toy is coming and when one is at the station, and its three pieces show early.
- The toys are the biggest thing on a line: the signs are slim and hang from a rail, the wall is a pale picture, the belt sits low. A station whose toy is in reach is lit (its lamp, a light falling on the belt, a ring under the toy); the others stand back.
- A toy's tag is drawn in its own layer over the machines and held inside the line at either end, so it is never hidden as the toy comes out of the hopper or goes into the checker.
- A phone's stations share the whole screen, and each piece's picture fills its button.
- The TV's factory line and the parade panel are sized in `cqh`, so they are the same picture at any size, and the line's effects are read off changes in the view, not decided by the stage.
- The game never moves chips or gifts. It gives the platform a result and a recommended reward, and `handoff()` applies them.

## Scoring and rewards

- First team to `quota` delivered wins at once, whichever got there first by the clock.
- A dead heat (both reach `quota` in the same instant): fewer rejects wins. Level on rejects too: overtime (`overtimeMs`) from that instant, and the first team ahead wins.
- At the long stop (`roundMs`), more toys on the sleigh wins.
- Level at the long stop: overtime (`overtimeMs`), and the first team ahead wins.
- Still level after overtime: fewer rejects wins.
- Still level: the result needs a tiebreaker (`requires_tiebreaker`), and the host decides.
- The winning team's captain wins the duel. Each member of the winning team earns `rewardBase` Party points, a flat reward.
- The parade changes no reward: the result is the flat team reward only.
- Each player's contribution (their share of delivered toys and raccoons shooed) is recorded as `performance`. Metrics: delivered, rejected, stolen and creatures for each team, the teams and the belt version.

## Tests

| File | What it pins |
| --- | --- |
| `web/src/core/minigames/conveyor/conveyor.test.ts` | The rules of the belts, orders, fitting, creatures and names, levels and easing, the decision (quota, dead heat, the long stop, overtime), raccoons, a dropped phone, pause, settling in steps, the simulated hand, bad settings, and the parade as a show (who has the floor, that it changes nothing, the reward flat) |
| `web/src/core/minigames/engines/belt.test.ts` | Entry by distance, riding to the end, position needs no message, speed changes, stepwise settling, rounding never repeats an entry, a stopped belt, stations |
| `web/src/core/minigames/engines/teams.test.ts` | Finding a team, dealing, the bell and tick |
| `web/src/core/minigames/engines/teamwork.test.ts` | Balanced teams, splitting up old teammates, a handed deal is checked, jobs in turn, an open job when its crew drops out |
| `web/src/ui/conveyorFactory.test.ts` | Reading effects off view changes: a piece going on, a raccoon arriving, shooed or taking a toy, the toy that goes in the bin, a creature down its chute and not in the bin |
| | `e2e/conveyor.spec.js` | Real pages: toys roll past, a piece is fitted in time, the working team fills its sleigh, a wrong piece, the parade as a show, the ending |
