# Elf Tower Wars

"You are the tower." One street winds through Santa's village between the two teams' Christmas trees. Wind-up toys of both teams march at the other tree to take the presents from under it; where two meet they bump, then get past each other. Every player is an elf with a launcher on a post beside the street, on their own team's half, and throws by themselves at toys in range. There is no plan phase, no round and no turn: waves never stop and each is sturdier. The phone is a pad of nine buttons that never move, in five labelled groups, and never says when to press.

Game id: `elf_tower_wars`. It supports `captain_teams` only: the two duelists captain, `web/src/core/minigames/engines/teams.ts` deals everyone else, and a short team's fill-in bot is one more elf. The teams read "Red elves" (side 0, team A) and "Green elves" (side 1, team B) on every screen (`TEAM_NAMES` in `view.ts`). It holds 8 (`maxPlayers`, four a side) with `bestOf` 3: at a bigger table it is a best of three with a new crew each round, as Mecha Santa Mayhem and the Conveyor are.

## How it plays

- **Presents.** Each team has 10 (`lives`). A toy that reaches a tree takes one; a brute takes 3 (`leak`). A team with none left loses at once.
- **The end.** A game ends when a tree has no presents left. There is no round clock: waves get sturdier until a tree is empty. A long stop (`bellMs`, 300 s) is one no game should reach: the team with more presents wins. Level then is sudden death (`stage` becomes `sudden`): play goes on and the next present taken decides. 30 s later (`suddenMs`) it is called off: whoever stopped more toys wins; as many stopped, the team whose elves hit the toys harder (their throws, not the toys' bumps); dead level is `requires_tiebreaker` (the host decides). Two trees emptied in the same moment are settled the same way: the team that lost more loses, then toys stopped, then the harder hitters. The clock on the shared screen and the phone shows seconds only in the last 20 s before the long stop; sudden death is labelled.
- **Waves.** One every 9 s (`waveMs`), the first 8 s in (`firstWaveMs`), so a new player has time to find their elf and look at the pad. Each wave both teams' toys set out from their own tree at the other. What a wave is made of follows from the game's seed (`waveOf`), the same for both teams: soldiers (one in each of the first two waves, a gentle opening; then three, and one more every third wave), from wave 3 sometimes four mice, every fourth wave a brute. Every wave is 25% sturdier than the first (`toughen`). A bigger table meets sturdier toys, not more of them (`crowd`: the bigger team's size over two).
- **Elves.** Every player stands on one of their team's 8 posts (`posts`), along the team's own half of the street; the first reaches the middle, where two waves meet. Two never share one. An elf throws at the toy furthest along within its range (`range`, 0.1 of the street) without anyone pressing anything.
- **A team one short always has its bot** (`alwaysFill` on the definition): its captain is not offered playing one short, because the game is not level between teams of different sizes. The engine still makes a smaller team throw harder, by the bigger team's size over its own (`power`, `smallPower`; `evenUp` 1 is all of that), but no game is dealt uneven teams.
- **Coins.** Each player has a purse of their own (`purse`, 4 to start). A stopped toy pays its bounty, shared evenly between the members of the team who are here (`active`); a dropped phone's share goes to its teammates. Every member also earns 2 a wave (`trickle`). A toy that a player paid for pays no bounty, and neither does a toy no elf ever hit (one that fell in a bump with another toy).

The nine buttons, in the pad's five groups, top to bottom: Move, Launcher, Big hit, Send toys, Upgrade (an action is checked by the room; a phone only says what was pressed):

| Button | Action | What it does |
| --- | --- | --- |
| Hop back, Hop forward | `{ kind: 'hop', dir }` | The elf runs to the next free post that way, past an occupied one: back toward the team's own tree, or forward toward the middle. It does not throw for 1 s (`hopMs`). |
| Snowball, Cannon, Frost | `{ kind: 'switch', to }` | Straight to that launcher. The one in hand is marked and cannot be pressed. Free; no throwing for 1.5 s (`switchMs`). (`{ kind: 'switch' }` with no `to` is the next launcher round; no button sends it.) |
| Big One | `{ kind: 'big' }` | A charged shot at the toy furthest along within 1.5 ranges: 12 for each level. Ready again after 6 s (`bigMs`). With nothing in reach it is thrown away and charges again all the same. |
| Send swarm, Send brute | `{ kind: 'send', unit }` | Pays from the presser's own purse for toys that set out with the team's own next wave: four mice for 8, a brute for 11. At most 6 groups a team wait for one wave (`maxQueue`). |
| Level up | `{ kind: 'level' }` | Pays 10, then 18, from the presser's own purse. Each level is half as hard again; three is the top. A frost launcher reaches further instead. |

The launchers: the snowball hurts one toy (5 a second). The cannon hurts less (2.8 a second) and everything within 0.05 of its target too, so it is for a pack of mice. The frost hurts nothing and halves the pace of toys in range, so it is for a brute someone else is hurting.

Two toys of opposite teams that meet bump, one against one (`pairs`): they stand and knock each other about for 0.9 s (`bumpMs`), then step round each other and walk on. A toy bumps once (`done`): after its bump it keeps to its own side of the street and walks past every toy it meets, so a wave gets through a wave in a couple of seconds instead of every toy stopping for every toy. A sturdier toy hits as much harder, so two of a kind come out of a bump the same and a brute barges through a mouse. Presents are taken at the trees and nowhere else. (The engine has a rule for fighting over the street itself: as a wave ends, the team whose toys got further along it takes a present, `street`, `streetWinner`, `STREET_RULE`. The game does not play it.)

The street may fork (`forks`): for a stretch in each half it runs two ways round a block. Each toy takes one branch or the other by chance (`unitLane`: from the game's seed and the toy, so every screen agrees). Toys on different branches do not meet. A post beside a branch (`postLanes`) reaches only that branch, a cannon's blast and a frost launcher's cold stay on it, and a post where the street is one reaches both branches near a fork's ends (`branchOf`, `postBranch`, `together`). So a team has to see which way the toys went and hop to the towers that matter.

At a relaxed pace (`RELAXED` in `web/src/core/minigames/pace.ts`) every toy walks a fifth slower.

## Numbers

`ProtoConfig` in `web/src/core/minigames/towerproto/towerproto.ts` (game version `5`); the street's numbers are `rules`, a `PathParams` (`CLASH_PATHS` in `web/src/core/minigames/engines/paths.ts`, rules version `4`).

| Setting | Value | |
| --- | --- | --- |
| `bellMs` / `suddenMs` | 300000 / 30000 | The long stop, and how long sudden death may last |
| `tickMs` | 400 | How often the room wakes while toys are walking |
| `rewardBase` | 1 | Party points for each member of the winning team |
| `rules.lives` | 10 | Presents a team |
| `rules.range` | 0.1 | An elf's reach along the street, either way |
| `rules.posts` | 8 a team | Along the team's own half, from 0.57 to 0.92 of the line its foes walk |
| `rules.weapons` | snowball 5, cannon 2.8 with splash 0.05, frost slows to half | Hurt a second |
| `rules.units.soldier` | health 12, pace 0.05, takes 1, bounty 2 | The street takes it 20 s |
| `rules.units.mouse` | health 5, pace 0.065, takes 1, bounty 1 | Close together, so a cannon catches several |
| `rules.units.brute` | health 40, pace 0.03, takes 3, bounty 5 | |
| `rules.sends` | swarm: 4 mice for 8; brute: 1 for 11 | |
| `rules.toughen` | 0.25 | More health each wave |
| `rules.levelUp` / `levelCosts` | 0.5 / 10, 18 | |
| `rules.big` / `bigReach` / `bigMs` | 12 / 1.5 / 6000 | |
| `rules.purse` / `trickle` | 4 / 2 | |
| `rules.meleeReach` | 0.03 | How near two toys are when they have met |
| `rules.bumpMs` | 900 | How long two toys that have met knock each other about before they step round each other |
| `rules.street` | absent | The street is not fought over. `STREET_RULE` (0.02) is how much further a team's toys would have to get than the other's to take a present as a wave ends |
| `rules.evenUp` | 1 | How much of the bigger team's size over its own a smaller team's throws make up |
| `rules.sturdy` | 1 | Every toy's health, times this (a knob for trying a tougher field) |
| `rules.map` | from the seed | Which village map (see "The maps") |

## Files

| File | What it holds |
| --- | --- |
| `web/src/core/minigames/engines/paths.ts` | The theme-free engine: a fixed-step simulation (`stepMs` 100) advanced lazily by `advance`, waves from a seed, bumps, forks, `hop`, `switchWeapon`, `bigShot`, `sendUnits`, `levelUp`, `unitAt`, `alongOf`, `shiftPaths` |
| `web/src/core/minigames/towerproto/towerproto.ts` | The definition (`towers`) and its rules text (`TOWER_RULES`): the long stop, sudden death, the result, simulated hands (`handOffers`) |
| `web/src/core/minigames/towerproto/view.ts` | `ProtoView`, `protoView()`, `TEAM_NAMES`, and the picture: the street and where posts stand (`streetLine`, `unitPoint`, `postPoint`, `postNumber`, `padDir`, `hopLabel`), and how a toy steps round another (`sidestep`, `knocked`, `unitPointBeside`, `LANE`) |
| `web/src/core/minigames/towerproto/maps.ts` | The maps with forking streets (`VILLAGE_MAPS`): each street's line, its forks' other branches, its tower spots and which branch each post is beside. Written by `tools/art/village/streets.py --ts`, not by hand |
| `web/src/host/TowerProtoStage.tsx` | The shared screen: the top bar (each team's presents, what waits to walk at it, every purse, the clock) over the field |
| `web/src/host/VillageField.tsx`, `web/src/ui/villageArt.ts`, `web/public/art/village/map.webp` | The field as Santa's village: the painted map, towers, toys, what is thrown; the names and sizes of its pictures |
| `web/src/player/TowerProtoCard.tsx` | The phone's pad |
| `web/src/ui/towerproto.css` | Styles |
| `web/src/ui/Briefing.tsx` | `HOW_TO.elf_tower_wars`: the three lines of the briefing (the rule pages carry them word for word) |
| `web/src/sim/towerproto-sim.ts`, `web/src/sim/towerproto-report.ts`, `web/src/sim/towerproto-matchups.ts` | `npm run analyze:towers`: games played by the shared simulator (`arena-sim.ts`) with the game's own measures; `-- --matchups`: the table of what stops what, a toy past one tower |
| `web/src/sim/towerproto-balance.ts`, `web/src/sim/towerproto-fillin.balance.ts` (a short team with its bot against a full team of people), `web/src/sim/towerproto-sizes.balance.ts`, `web/src/sim/towerproto-maps.balance.ts`, `web/src/sim/towerproto-choices.balance.ts` | The bands its balance must stay within (`npm run test:balance`) |
| `web/src/core/minigames/engines/paths.test.ts`, `web/src/core/minigames/towerproto/towerproto.test.ts`, `web/src/sim/towerproto-sim.test.ts`, `web/src/sim/towerproto-matchups.test.ts`, `web/src/ui/villageArt.test.ts` | Tests |
| `e2e/towerproto.spec.js` | The game on real pages from the Game Lab |

## The maps

A game is played on one of nine maps, picked from the game's seed in `createInitialState` (`seed % MAP_COUNT`; a config may name one with `rules.map`). The rules carry the map's number, its forks and its posts' branches (`mapRules`).

- **Map 0** is the first map: `CLASH` and `CLASH_POSTS` in `view.ts`, painted as `map.webp`, no fork.
- **Maps 1 to 8** (`maps.ts`, painted as `map-1.webp` to `map-8.webp`) each have a fork in either half: four layouts (`LAYOUTS` in `tools/art/village/streets.py`), and each again upside down. A fork is a block the street goes two ways round, both as long: the main line turns at one corner, the other branch goes straight on and turns at the opposite corner.
- Every street is the same walk from either end (its second half is its first turned half a turn about (96, 60)), and the rules are in shares of the street, not units of the map, so a longer street plays the same and only looks faster.
- The village round a street is laid out by the composer: parks in the roomiest open spots (a pond in the biggest), houses, pines and odds and ends where there is room on the red half, each with its twin in green on the other, and each tower on the side of its post that is clear of every stretch of street, the edges and the other towers.
- `streetOf`, `unitPoint(p, foe, pos, lane)`, `unitPointBeside`, `stretch` and `reachLines` in `view.ts` draw from the map the rules name.

To add or change a map: edit `LAYOUTS`, run `python tools/art/village/streets.py --sheet out.png` (it says if two stretches are too close), bake with `compose.py --street N`, then `streets.py --ts`. `tools/art/village/README.md` has the steps.

## On the shared screen: Santa's village

The field is drawn as a village (`VillageField.tsx`).

- **The map** (the first is `web/public/art/village/map.webp`, 2688 x 1512; the others are described under "The maps"): snow, the cobbled street winding from the red elves'
  Christmas tree (bottom left) to the green elves' (top right), parks, a pond, workshops. Red roofs are on the left
  half, green on the right. Its middle 1920 x 1080 is the play area, which is always whole on the screen; the
  village is painted a fifth further on every side, so a screen that is not 16:9 shows more village, never a bar.
  The top bar floats over the top of the play area, and the map keeps that strip and every tower's spot clear.
- **Units.** Everything is placed in the play area's units, 192 x 108 (`FIELD`): ten of the map's pixels to
  one. The first map's street is `CLASH` in `view.ts`: six corners, mirrored by a half turn about (96, 60), rounded three
  times. These are the corners the map was painted from, so a change to either needs the other. The cobbles are
  11.6 units wide (`STREET_WIDTH`; `ROAD` in the composer): room for two toys to pass.
- **Towers** stand at the map's tower spots (`postPoint`), by turns either side of the street. A post nobody stands on is a
  bare tower with its number; where an elf stands the tower carries that elf's launcher (a catapult, a brass
  cannon, an ice crystal: `towerArt`) and the player's face is on its wall, with a gold star on the tower's foot for each level (one to three). Every tower
  flies its team's pennant. A hop slides the face to the next tower. A face is layered with its tower.
- **Toys** are wind-up soldiers, clockwork mice (the swarm) and teddy bears (the brute), each in red or green
  (`toyArt`), on a disc of the team's colour, facing the way they march, with a health bar once hurt. Toys,
  towers and faces are layered by how far down the picture their feet are: a toy higher up the picture passes
  behind a tower and its elf's face, one lower down passes in front of both.
- **Toys that meet** walk down the middle of the street until they bump. For the first part of the bump both
  rattle on the spot with a bonk star between them; then each edges to its own right (`LANE`, 2.7 units) and they
  pass shoulder to shoulder. A toy that has had its bump keeps right whenever one comes the other way, as does the
  one coming, and each is back in the middle once clear (`sidestep`).
- **A present stolen.** A toy that reaches a tree holds a present up over its head with a hop (a box in the colour
  of the team it was taken from, gold ribbon), then scampers back down the street and fades, while the number
  taken floats up from the tree (`STEAL_MS`, 1.9 s; a swarm's thieves stand a little apart).
- **What flies.** A snowball and a cannonball arc from the top of the tower to the toy with a tail behind them: the
  snowball bursts into a splat of snow, the cannonball leaves a puff of smoke at the tower and lands in an orange
  blast. A frost launcher blows a stream of snowflakes at each toy it is slowing (up to three), and a slowed toy
  turns blue and steps slowly. The Big One is a gold bolt that lands with a star and a ring. A stopped toy is a puff
  of snow. Each elf's reach is a faint band of its team's colour on the cobbles.
- The field is its own layer (`isolation`), so nothing on it can show over the ending's card.

The map and sprites are made by `tools/art/village/compose.py` (how: `tools/art/village/README.md`). The rule page's picture and the wheel's slice are the village's snowball tower (`web/public/art/village/tower-snowball.webp`).

Not built: sound cues, the phone in the village's look, an end-of-game picture of its own.

## State and view

`ProtoState` (server only): `cfg`, `stage` (`running`, `sudden`, `done`), `startedAt`, `endsAt` (the long stop; in sudden death, when it is called off), `field`, `teams`, `winner`. The `field` (`PathField`) has `asOf`, `seed`, `wave`, `nextWaveAt`, `units`, `shooters` (one a player: `post`, `weapon`, `level`, `idleUntil`, `bigAt`), `queue` (what was paid for and waits for the next wave), two `sides` (`lives`, `power`, `members`, `active`, `purses`, and counts) and the last 16 `events`.

`ProtoView` is the same without `cfg`: `stage`, `sudden`, `startedAt`, `endsAt`, `winner`, `rules`, `field`, `teams`. A phone also gets `myTeam` and `myPurse`. Side 0 is team A.

A toy is described from the side it walks at: `foe` is that side and `pos` how far it has got (0 where it set out, 1 that side's tree). `alongOf` turns that into a place on the street, from team A's tree (0) to team B's (1).

The result's `performance` carries the presents left, toys stopped, sends, levels, the hurt by what did it, the waves, the length, the engine's version and the map.

Gotchas:

- Views drop empty lists and maps. Read through `protoView()`.
- A screen glides each toy on from `field.asOf` with `unitAt`; in a bump its pace is 0.
- An elf's reach is a stretch of the street, not a circle: on a winding street a circle would cover a stretch it does not reach. The shared screen draws the stretch.
- The street winds through the village from team A's tree (bottom left) to team B's (top right), the second half the first turned half a turn. Left and right mean nothing on it, so the pad's hop buttons say Hop back (toward the team's own tree) and Hop forward (toward the middle) (`hopLabel`, `padDir`), and post 1 is each team's front post.
- Nothing in the engine draws a random number: the same state and the same presses give the same game however often the room wakes.

## Simulated games

`npm run analyze:towers -- --games 200` plays it with hands that press what `offers()` says (2 v 2, 3 v 3, 4 v 4, 3 v 4, and a team that only buys toys against one that only levels up). It reports who wins by side, the median length, how games end, the presents left, the sends and levels bought, and which launcher did the hurting. `npm run analyze:towers -- --matchups` prints the table of what stops what (a toy past one tower; pinned in `towerproto-matchups.test.ts`).

Games land on all nine maps, by seed; each game's result says which (`map`). Over 150 games a size, every game ends with a tree emptied, the median game is about 112 to 115 s at two, three and four a side, and even teams come out level (47 to 51 in 100). The lengths at a family table, the shares by map, and what hurt most beyond the launchers' shares have not been measured again. A team that only buys toys loses to one that only levels up three times in four (not measured again). What the simulator finds wrong is a `WANTED` test in the balance files (and in `ROADMAP.md`).

## Design rules

- Eyes on the shared screen: the phone is the same nine buttons all game and never says when to press; the elf throws by itself.
- No plan phase and no rounds: the waves never stop, so the street is always moving.
- A bigger table meets sturdier toys, not more of them: a crowd of toys was easy for four and hopeless for two.
- A short team always plays with its bot: simulated teams playing one short won anywhere from 3 to 7 games in 10 depending on the sizes, and no one setting of the smaller team's boost levelled them all.
- The opening is gentle (a late first wave, one soldier twice): a new player needs a few seconds and an easy target to learn the pad.
- A toy bumps once and then walks past: when every toy stopped for every toy, the middle of the street jammed.
- A toy that a player paid for pays no bounty: with a bounty every purchase funded the next.
- A game never moves chips or gifts: the result recommends rewards and `handoff()` applies them.
