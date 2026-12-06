# The Great Gift Conveyor

The two duelists captain opposing teams, and everyone else at the table is dealt onto one. Each team has a conveyor belt on the TV. Unfinished toys of four kinds roll past four stations. Each player works a station from their phone and fits the piece that matches the toy before it has gone by. A wrong piece makes a creature, and once the game is decided the room votes for the funniest.

It supports one mode, `captain_teams` (read from `supportedModes`): it needs two captains and refuses anything else.

## How it plays

The stages are `running`, `overtime`, `parade` and `done` (`ConveyorState.stage`).

1. Deal. `dealTeams` makes two balanced teams, split away from last game's teammates where it can (`teamPairs`). Teams are `A` and `B`; the captains are the duelists.
2. Stations. A belt passes four stations in order (`PARTS`: base, body, sides, top). Each station is a stretch of the belt (`evenZones`, `zone` wide). `crewFor` hands out the stations to the members in turn: a small team doubles up (one phone works two stations, one under the other), a big team shares a station. If a station's whole crew has dropped out, anyone on the team may work it (`mayWork`). Crews and stations never change during a game.
3. Kinds. A toy is one of four kinds (`KINDS`: bear, robot, train, car). What fits at a station depends only on the kind of the piece: bear legs, tummy, arms, head; robot tracks, chassis, claws, head; train wheels, boiler, pistons, funnel; car wheels, body, doors, roof (`PIECE_NAMES` in `words.ts`).
4. Orders. Each order is a toy of one kind (`kind`), what each station should get (`want`), and the three pieces each station offers (`choices`: the right one and two other kinds, shuffled). All of it is drawn from the game's seeded rng when the orders are made (`makeOrders`), so both teams get the same orders, the same pieces on the same buttons. A toy enters at the start of the belt, and the next one a fixed distance (`gap`) behind it.
5. Mixed orders. The faster the belt, the stranger the orders: each ordinary order is also drawn as a mix (`mixed`: one station wants another kind's piece, with that piece among its choices) and given a number (`mixAt`). A belt uses the mix when the share for its own level (`mixShare`: `mixStep` a level, up to `mixCap`; none at level 0) is above that number (`orderAt`, when the toy enters). So both teams at the same level get the same toy, a mix at one level stays a mix higher up, and the team in front gets more of them. A mix is worth one and drawn at the usual size; its tag names the other kind's piece and shows it.
6. Bosses. Every `bossEvery`th order (never one of the first three, never a raccoon) is a boss: a mix on purpose, where one station wants another kind's piece ("a bear with train wheels"). It is drawn bigger, and it is worth two on the sleigh.
7. Fitting. When a toy is inside your station, tap one of its three pieces (`fit`, whose `variant` is the kind fitted; it must be one of that station's `choices`). The phone only says which piece and which toy. The room decides, on its own clock, whether the toy was still there. A piece goes on once, and a station cannot be fitted while the toy is between stations.
8. The end of the belt. Every piece right: the toy goes on the sleigh (`delivered`, two for a boss). Every piece on but one or more wrong: a creature. It leaves by its own chute, it counts as a reject (`rejected`) for every rule, and the team keeps it (`creatures`, the newest `KEEP_CREATURES`; `made` counts them all) with what it was meant to be, what went on it, who fitted each piece, how many are wrong and its name. A piece missing: the toy is unfinished and falls in the bin (a reject too).
9. Names. `creatureName(meant, fitted, want)` builds a name from the parts with the word tables in `words.ts`: every piece wrong, "A Bear, Allegedly"; pieces of two or more other kinds, "The Train Wreck"; one other kind with the top, a title ("Sir Beep the Bear"); one other kind below the top, an adjective ("The Huggable Express"). It is pure, the same parts give the same name, and a name is never empty and never over 24 characters.
10. Raccoons. Some orders are a stowaway raccoon instead of a toy (never the first two). Any station's crew can `shoo` it off. One that rides to the end takes a toy off the sleigh (`stolen`), if the team has delivered one.
11. Speed. A belt's level is its own team's deliveries divided by `perLevel`, plus one for each `timeLevelMs` of the round's age, up to `maxLevel`. Its speed is `baseSpeed * (1 + speedStep * level)`.
12. The decision. See scoring: first to `quota`, else the bell (`roundMs`), then overtime (`overtimeMs`).
13. The parade. When the game is decided and either team made a creature, the belts stop and the stage is `parade` for `voteMs`. The line-up (`paradeOf`) is up to `PARADE` (4) creatures from both teams, the most wrong pieces first, then the newest. The winner is settled already (`winner`) and every screen shows it. Everyone at the table votes for one from their phone (`{ kind: 'vote', creature }`), playing or watching (`openTo`); a vote can be changed until time is up. When time is up, or everyone playing who is still connected has voted, the game ends. No creatures: it ends at once.

It holds 8 (`maxPlayers`): two crews of four. At a bigger table a duel is best of three (`bestOf`) with a new crew each round, the duelists captain every round, and the first to win two rounds wins the duel (see "A series" in `docs/MINIGAMES.md`).

## Files

| File | What it holds |
| --- | --- |
| `web/src/core/minigames/conveyor/conveyor.ts` | The `GameDefinition`: config, kinds, orders and bosses, belts per team, fit and shoo, creatures and their names, levels, the decision, the parade and its vote, views |
| `web/src/core/minigames/conveyor/words.ts` | Every word players read: kind names, piece names, station signs, and the tables a creature's name is made from |
| `web/src/core/minigames/conveyor/view.ts` | `ConveyorView` and `conveyorView()` (normalises a view as it arrives) |
| `web/src/core/minigames/engines/belt.ts` | The theme-free belt: position as of a time plus speed, entry by distance, `next`, `zoneOf`, `evenZones`, `posAt` |
| `web/src/core/minigames/engines/roles.ts` | Jobs on a team: `crewFor`, `mayWork`, `onDuty`, `mayTakeTurn` (the Conveyor uses the first two) |
| `web/src/core/minigames/engines/teams.ts` | `dealTeams`, `assignTeams`, `myTeamOf`, `teamIndexOf`, the bell and tick deadlines (`bellAndTick`, `ringBell`) |
| `web/src/core/minigames/scoring.ts` | `captainTeams`: the result and the winning team's rewards |
| `web/src/core/minigames/pace.ts` | The relaxed pace for this game (`RELAXED`) |
| `web/src/player/ConveyorCard.tsx` | The phone: your station close up, the three pieces (a small drawing and a name each), a race counter, the clock; in the parade the line-up as big buttons, yours marked. A player not on a team gets `ArenaWatch`, and the parade's vote |
| `web/src/host/ConveyorStage.tsx` | The TV: two factory lines, each with a sleigh, a creature chute and a bin; a creature's name as it tumbles out; the parade panel; sounds on the TV only |
| `web/src/ui/conveyorBelt.tsx` | The toys and the belt as both screens draw them: `PIECE_ART` (one small component per kind and piece), `ToyPiece`, `ToyFigure`, `Toy`, `CreatureFigure`, `PieceIcon`, `KindIcon`, `ToyTag`, `Belt` |
| `web/src/ui/conveyorFactory.tsx`, `web/src/ui/conveyorFactory.css` | The TV's factory line (workshop, a machine for each station, belt, sleigh, chute, bin, effects read off view changes) and `ParadePanel`. Sized in `cqh`, so it is one picture at any size |
| `web/src/ui/conveyor.ts`, `web/src/ui/conveyor.css` | Colours and words shared by the card and the stage (`TEAM_COLORS`, `KIND_COLORS`, `kindName`, `pieceName`, `stationName`, `orderName`) |

The game has no image files: it is drawn in markup and SVG. Run it in the simulator with `npm run analyze:game -- gift_conveyor`.

## State and view

State (`ConveyorState`, server only): `cfg`, `stage`, `startedAt`, `endsAt`, `orders` (drawn once, at least 24 and four times the quota, used round and round), `teams` (two `TeamState`), `winner`, `parade`.

Each `TeamState` has `teamId`, `captainId`, `members`, `crew` (who works each station), a `belt`, and `delivered`, `rejected`, `stolen`, `made`, `creatures`, `credit` (a share of each delivered toy to those who fitted it, and a quarter for each raccoon shooed).

A toy on a belt is `{ n, kind, want, choices, boss, fitted, by, stowaway }`. Kinds are stored as indexes into `KINDS`. Nothing fitted is stored as `-1`, not null, because a stored null would vanish. A creature is `{ id, teamId, kind, boss, want, fitted, by, wrong, name, at }`.

`parade` is `{ endsAt, candidates, votes, reason, top? }`: when the vote closes, the line-up (creature ids), each voter's pick, why the game was won, and once it is over the room's funniest.

The view (`ConveyorView`) is the same for the TV, the console and phones, plus `myTeam`, `myStations` and `parade.myVote` on a phone:

- `stage`, `endsAt`, `quota`, `winner`, `kinds`, `parts`, `variants`, `zones`, `parade` (`endsAt`, `candidates`, `votes` as counts, `voters`, `top`).
- For each team: `teamId`, `captainId`, `members`, `crew`, `delivered`, `rejected`, `stolen`, `made`, `creatures`, `level`, `speed`, `asOf`, and `toys` (`id`, `pos`, `kind`, `boss`, `want`, `choices`, `fitted`, `stowaway`).

A toy's `pos` is as of the belt's `asOf`. A screen draws it where it is now with `posAt(belt, pos, now)`. No message is sent for each frame.

Gotcha: views drop nulls and empty lists and maps. A finished game has no toys, `winner` can be null or absent, and a parade with no votes yet has no `votes`. Normalise with `conveyorView()` and compare with `!= null`. On the server, stored state is read through `whole()` and `wholeBelt()`.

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
| `bossEvery` | 6 | Every sixth order is a boss (never one of the first three); 0: none |
| `voteMs` | 10000 | How long the parade's vote lasts (at least 1000) |
| `slipChance` | 0.06 | How often a simulated hand at the top skill fits a wrong piece |
| `slipSpread` | 0.3 | How much more often a beginner does, times `(1 - skill)` squared |
| `mixStep` | 0.12 | The share of ordinary orders that ask for a mix grows this much with each level of the belt (none at level 0) |
| `mixCap` | 0.6 | The most that share can be |
| `rewardBase` | 1 | Party points for each member of the winning team |
| `teams` | none | The deal from the experience; otherwise the game deals |

## Design rules

- Any kind's piece lines up with any other kind's in every slot: every toy is drawn on one skeleton (the top meets the body at one line, the body the base at another, the sides at the body's edges). That is what makes a creature.
- A kind is told apart by its silhouette and its name, and has a colour family; colour is never the only clue. A piece not fitted yet is a dashed outline of the one the order asks for.
- Each piece is one small component (`PIECE_ART`), so pictures can replace the drawings one at a time.
- A creature never decides the duel. It counts as a reject for every existing rule (the bell, overtime, the dead heat's "fewer rejects"), the winner is settled before the parade, and the vote only gives its builders a Party point.
- A mix depends only on the order and the belt's level, drawn when the orders are made, so it is never a coin tossed for one team and not the other.
- Both teams get the same orders in the same order: the same kinds, the same pieces on the same buttons, the same bosses and raccoons, and the same stations.
- Each belt runs faster with its own team's deliveries, so the team in front has the harder belt. That keeps a race close.
- The room settles the belts by its own clock. A late press changes nothing, and settling in one go or in many steps gives the same game.
- Nothing is sent for each frame. A screen works out a toy's place from its position as of a time and the belt's speed.
- A raccoon is never one of the first two orders, and a boss never one of the first three: the table is still finding its stations.
- A raccoon that reaches the end takes a toy only if the team has delivered one, so it can never push a score below zero.
- A pause stands the belts still on every screen and picks them up where they were, and moves the parade's deadline with it (`shiftTime`).
- Every player works a station. A small team doubles up, a dropped phone's station is open to its team, and a stand-in presses for a dropped teammate.
- Everyone at the table may vote in the parade, playing or not (`openTo`), and nothing else is open to a watcher. A watcher's vote counts, but the parade does not wait for watchers.
- A simulated hand fits a wrong piece now and then, more often the less skilled it is (`ctx.skill`); one of the wrong pieces on offer. Given no skill it never does. In the parade it votes once, for any of the line-up.
- The phone never shows the toy or says which piece it wants: that is on the shared screen only (the toy's tag and the dashed outline of the missing piece), so every player keeps their eyes there and looks down only to find the piece. The phone says when a toy is coming and when one is at the station, and its three pieces show early.
- The TV's factory line and the parade panel are sized in `cqh`, so they are the same picture at any size, and the line's effects are read off changes in the view, not decided by the stage.
- The game never moves chips or gifts. It gives the platform a result and a recommended reward, and `handoff()` applies them.

## Scoring and rewards

- First team to `quota` delivered wins at once, whichever got there first by the clock.
- A dead heat (both reach `quota` in the same instant): fewer rejects wins. Level on rejects too: overtime (`overtimeMs`) from that instant, and the first team ahead wins.
- At the bell (`roundMs`), more toys on the sleigh wins.
- Level at the bell: overtime (`overtimeMs`), and the first team ahead wins.
- Still level after overtime: fewer rejects wins.
- Still level: the result needs a tiebreaker (`requires_tiebreaker`), and the host decides.
- The winning team's captain wins the duel. Each member of the winning team earns `rewardBase` Party points, a flat reward.
- The parade's funniest build (`funniest`): the most votes; level, more wrong pieces, then the earlier creature; with no votes, none. Each distinct player who fitted a piece on it earns 1 Party point, merged with any team reward they already get (a fill-in bot earns nothing: the runtime drops it). The shared ending says "Funniest build: ..." (`metrics.line`).
- Each player's contribution (their share of delivered toys and raccoons shooed) is recorded as `performance`. Metrics: delivered, rejected, stolen and creatures for each team, the teams, the belt version, and after a parade the vote counts and the winning creature (`id`, `name`, `teamId`, `builders`).

## Tests

| File | What it pins |
| --- | --- |
| `web/src/core/minigames/conveyor/conveyor.test.ts` | Captains on opposite teams and a crew at every station, small teams doubling up, kinds and three choices per station, mixed orders by level (none at level 0, the share near the setting, the same for both teams at the same level, the team in front gets them), equal orders (kinds, choices, bosses) for both teams, a toy drawn from its position and speed, a piece fits only at your station and only from its choices, sleigh, creature (kept, named, builders, a reject) and bin, the newest creatures kept, bosses (mixed, worth two), speed, the quota, the bell, overtime, rejects, raccoons, a dropped phone's station, late presses, pause, settling in steps, running as a duel game, the simulated hand erring by skill, bad settings; the parade (only with creatures, line-up, votes and a changed vote, the tie rule, ending early, the winner unchanged, a point per builder merged with the team point, a losing team's builders, a level game, a pause, a watcher's vote and nothing else, the fill-in bot earning nothing); the name function over every build |
| `web/src/core/minigames/engines/belt.test.ts` | Entry by distance, riding to the end, position needs no message, speed changes, stepwise settling, rounding never repeats an entry, a stopped belt, stations |
| `web/src/core/minigames/engines/teams.test.ts` | Finding a team, dealing, the bell and tick |
| `web/src/core/minigames/engines/teamwork.test.ts` | Balanced teams, splitting up old teammates, a handed deal is checked, jobs in turn, an open job when its crew drops out |
| `web/src/ui/conveyorFactory.test.ts` | Reading effects off view changes: a piece going on, a raccoon arriving, shooed or taking a toy, the toy that goes in the bin, a creature down its chute and not in the bin |
| `web/src/core/minigames/ceremony.test.ts` | A game's own line on the shared ending (`metrics.line`) |
| `e2e/conveyor.spec.js` | Real pages: toys roll past, a piece is fitted in time, the working team fills its sleigh and its belt speeds up, a wrong piece, the bell, the parade and a vote, the ending's funniest build |
