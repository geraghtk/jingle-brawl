# Elf Tower Wars: the two prototypes

Two grey-box prototypes of a different Elf Tower Wars ("you are the tower"), built to be played and compared. They are not games players get: Elf Tower Wars (`docs/games/towers.md`) is. Each is a `GameDefinition` marked `preview`, and only the Game Lab of a room whose server allows it can start one (see "The switch").

Wind-up toys march to take presents from under a team's tree. Every player is an elf with a launcher on a post beside the path, and throws by themselves at toys in range. There is no plan phase, no round and no turn: waves never stop and each is sturdier. The phone is a pad of seven buttons that never move, and never says when to press.

| Game | Id | The battlefield |
| --- | --- | --- |
| Elf Tower Wars: two paths | `tower_race` | Each team has its own winding path, the same shape mirrored, side by side. Both get the same wave at the same moment. It reads as a race: who is leaking. |
| Elf Tower Wars: one field | `tower_clash` | One path between the two trees. Each wave both teams' toys set out from their own tree at the other, and where they meet they bump, then step round each other. It reads as a tug of war. |

Both support `captain_teams` only: the two duelists captain, `web/src/core/minigames/engines/teams.ts` deals everyone else, and a short team's fill-in bot is one more elf. They hold 8 (`maxPlayers`, four a side) with `bestOf` 3, as Mecha Santa Mayhem does.

## How to try one

Run `npm run dev` (its room server runs with the debug API, which turns the switch on), or a built server with `JB_PREVIEW_GAMES=1`. In the lobby open the Game Lab (Controls), add bots if you are alone, and pick one of the two games marked "(Prototype)". `npm run analyze:towerproto` plays both with simulated hands.

## How it plays

- **Presents.** Each team has 10 (`lives`). A toy that reaches a tree takes one; a brute takes 3 (`leak`). A team with none left loses at once.
- **The bell.** At 90 s (`bellMs`) the team with more presents wins. Level at the bell is sudden death (`stage` becomes `sudden`): play goes on and the next present taken decides. 30 s later (`suddenMs`) it is called off: whoever stopped more toys wins, and dead level is `requires_tiebreaker` (the host decides).
- **Waves.** One every 9 s (`waveMs`), the first 2 s in (`firstWaveMs`). What a wave is made of follows from the game's seed (`waveOf`): soldiers (two, and one more every third wave), from wave 3 sometimes four mice, every fourth wave a brute. Every wave is 25% sturdier than the first (`toughen`). A bigger table meets sturdier toys, not more of them (`crowd`: the bigger team's size over two).
- **Elves.** Every player stands on one of their team's 8 posts (`posts`); two never share one. An elf throws at the toy furthest along within its range (`range`, 0.1 of a path) without anyone pressing anything.
- **A smaller team throws harder**: by the bigger team's size over its own (`power`, `smallPower`; `evenUp` 1 is all of that).
- **Coins.** Each player has a purse of their own (`purse`, 4 to start). A stopped toy pays its bounty, shared evenly between the members of the team who are here (`active`); a dropped phone's share goes to its teammates. Every member also earns 2 a wave (`trickle`). A toy that a player paid for pays no bounty, and neither does a toy no elf ever hit (on the one field, one that fell in a bump with another toy).

The seven buttons (an action is checked by the room; a phone only says what was pressed):

| Button | Action | What it does |
| --- | --- | --- |
| Hop left, Hop right | `{ kind: 'hop', dir }` | The elf runs to the next free post that way, past an occupied one. It does not throw for 1 s (`hopMs`). |
| Switch | `{ kind: 'switch' }` | Snowball, cannon, frost, and round again. Free; no throwing for 1.5 s (`switchMs`). |
| Big One | `{ kind: 'big' }` | A charged shot at the toy furthest along within 1.5 ranges: 12 for each level. Ready again after 6 s (`bigMs`). With nothing in reach it is thrown away and charges again all the same. |
| Send swarm, Send brute | `{ kind: 'send', unit }` | Pays from the presser's own purse for toys that walk at the other team with the next wave: four mice for 6 (8 on the one field), a brute for 9 (11 on the one field). On two paths they go down the other team's path; on the one field they set out with the sender's own wave. At most 6 groups a team wait for one wave (`maxQueue`). |
| Level up | `{ kind: 'level' }` | Pays 10, then 18, from the presser's own purse. Each level is half as hard again; three is the top. A frost launcher reaches further instead. |

The launchers: the snowball hurts one toy (5 a second). The cannon hurts less (3 a second) and everything within 0.05 of its target too, so it is for a pack of mice. The frost hurts nothing and halves the pace of toys in range, so it is for a brute someone else is hurting.

On the one field, two toys of opposite teams that meet bump, one against one (`pairs`): they stand and knock each other about for 0.9 s (`bumpMs`), then step round each other and walk on. A toy bumps once (`done`): after its bump it keeps to its own side of the street and walks past every toy it meets, so a wave gets through a wave in a couple of seconds instead of every toy stopping for every toy. A sturdier toy hits as much harder, so two of a kind come out of a bump the same and a brute barges through a mouse. A team's posts are along its own half, and the first reaches the middle, where two waves meet. Presents are taken at the trees and nowhere else. (The engine has a rule for fighting over the street itself: as a wave ends, the team whose toys got further along it takes a present, `street`, `streetWinner`, `STREET_RULE`. The one field does not play it; it was for when toys stopped each other dead in the middle.)

On the one field the street may fork (`forks`): for a stretch in each half it runs two ways round a block. Each toy takes one branch or the other by chance (`unitLane`: from the game's seed and the toy, so every screen agrees). Toys on different branches do not meet. A post beside a branch (`postLanes`) reaches only that branch, a cannon's blast and a frost launcher's cold stay on it, and a post where the street is one reaches both branches near a fork's ends (`branchOf`, `postBranch`, `together`). So a team has to see which way the toys went and hop to the towers that matter. The street itself is fought over too: when a wave ends, the team whose toys got further along it than the other's (by `street` at least, `streetWinner`) takes a present from the other team. The shared screen plants a flag in each team's colour where its toys have got to in the wave that is on.

## Numbers

`ProtoConfig` in `web/src/core/minigames/towerproto/towerproto.ts`; the path's numbers are `rules`, a `PathParams` (`RACE_PATHS` and `CLASH_PATHS` in `web/src/core/minigames/engines/paths.ts`, rules version `3`).

| Setting | Value | |
| --- | --- | --- |
| `bellMs` / `suddenMs` | 90000 / 30000 | The bell, and how long sudden death may last |
| `tickMs` | 400 | How often the room wakes while toys are walking |
| `rules.lives` | 10 | Presents a team |
| `rules.range` | 0.1 | An elf's reach along the path, either way |
| `rules.posts` | 8 a team | Two paths: spread along the team's own path. One field: along its own half |
| `rules.weapons` | snowball 5, cannon 3 with splash 0.05, frost slows to half | Hurt a second |
| `rules.units.soldier` | health 12, pace 0.05, takes 1, bounty 2 | A path takes it 20 s |
| `rules.units.mouse` | health 5, pace 0.065, takes 1, bounty 1 | Close together, so a cannon catches several |
| `rules.units.brute` | health 40, pace 0.03, takes 3, bounty 5 | |
| `rules.sends` | swarm: 4 mice for 6; brute: 1 for 9 | |
| `rules.toughen` | 0.25 | More health each wave |
| `rules.levelUp` / `levelCosts` | 0.5 / 10, 18 | |
| `rules.big` / `bigReach` / `bigMs` | 12 / 1.5 / 6000 | |
| `rules.purse` / `trickle` | 4 / 2 | |
| `rules.meleeReach` | 0.03 | How near two toys are when they have met (one field) |
| `rules.bumpMs` | 900 | How long two toys that have met knock each other about before they step round each other (one field) |
| `rules.street` | absent | The street is not fought over. `STREET_RULE` (0.02) is how much further a team's toys would have to get than the other's to take a present as a wave ends |
| `rules.evenUp` | 1 (both battlefields) | How much of the bigger team's size over its own a smaller team's throws make up |
| `rules.sturdy` | 1 | Every toy's health, times this (a knob for trying a tougher field) |

## Files

| File | What it holds |
| --- | --- |
| `web/src/core/minigames/engines/paths.ts` | The theme-free engine both share: a fixed-step simulation (`stepMs` 100) advanced lazily by `advance`, waves from a seed, `hop`, `switchWeapon`, `bigShot`, `sendUnits`, `levelUp`, `unitAt`, `shiftPaths` |
| `web/src/core/minigames/towerproto/towerproto.ts` | `makeTowerProto` and the two definitions (`towerRace`, `towerClash`): the bell, sudden death, the result, simulated hands (`handOffers`) |
| `web/src/core/minigames/towerproto/view.ts` | `ProtoView`, `protoView()`, and the picture: the shape of the paths and where posts stand (`trackLine`, `unitPoint`, `postPoint`, `postNumber`, `padDir`), and how a toy steps round another (`sidestep`, `knocked`, `unitPointBeside`, `LANE`) |
| `web/src/core/minigames/registry.ts` | `registered()` leaves previews out; `previewGames()`, `isPreview()` |
| `web/src/core/minigames/lab.ts` | `previewsOn`, `labGames(previews)`, and the Lab's refusal without the switch |
| `web/src/host/TowerProtoStage.tsx` | The shared screen: the top bar for both battlefields, the grey-box field of the two paths |
| `web/src/host/VillageField.tsx`, `web/src/ui/villageArt.ts`, `web/public/art/village/map.webp` | The one field as Santa's village: the painted map, towers, toys, what is thrown; the names and sizes of its pictures |
| `web/src/core/minigames/towerproto/maps.ts` | The maps with forking streets (`VILLAGE_MAPS`): each street's line, its forks' other branches, its tower spots and which branch each post is beside. Written by `tools/art/village/streets.py --ts`, not by hand |
| `web/src/player/TowerProtoCard.tsx` | The phone's pad |
| `web/src/ui/towerproto.css` | Styles |
| `web/src/ui/Briefing.tsx` | `PREVIEW_HOW_TO`: the three lines of each prototype's briefing |
| `web/src/sim/towerproto-sim.ts`, `web/src/sim/towerproto-report.ts` | `npm run analyze:towerproto`: games played by the shared simulator (`arena-sim.ts`), with the prototypes' own measures |
| `web/src/core/minigames/engines/paths.test.ts`, `web/src/core/minigames/towerproto/towerproto.test.ts`, `web/src/core/minigames/preview.test.ts`, `web/src/sim/towerproto-sim.test.ts`, `web/src/ui/previewHowTo.test.ts`, `server/src/room/preview-room.test.ts` | Tests |
| `e2e/towerproto.spec.js` | Both prototypes on real pages from the Game Lab |

## The maps

A game on the one field is played on one of nine maps, picked from the game's seed in `createInitialState` (`seed % MAP_COUNT`; a config may name one with `rules.map`). The rules carry the map's number, its forks and its posts' branches (`mapRules`).

- **Map 0** is the first map: `CLASH` and `CLASH_POSTS` in `view.ts`, painted as `map.webp`, no fork.
- **Maps 1 to 8** (`maps.ts`, painted as `map-1.webp` to `map-8.webp`) each have a fork in either half: four layouts (`LAYOUTS` in `tools/art/village/streets.py`), and each again upside down. A fork is a block the street goes two ways round, both as long: the main line turns at one corner, the other branch goes straight on and turns at the opposite corner.
- Every street is the same walk from either end (its second half is its first turned half a turn about (96, 60)), and the rules are in shares of the street, not units of the map, so a longer street plays the same and only looks faster.
- The village round a street is laid out by the composer: parks in the roomiest open spots (a pond in the biggest), houses, pines and odds and ends where there is room on the red half, each with its twin in green on the other, and each tower on the side of its post that is clear of every stretch of street, the edges and the other towers.
- `streetOf`, `unitPoint(p, foe, pos, lane)`, `unitPointBeside`, `stretch` and `reachLines` in `view.ts` draw from the map the rules name.

To add or change a map: edit `LAYOUTS`, run `python tools/art/village/streets.py --sheet out.png` (it says if two stretches are too close), bake with `compose.py --street N`, then `streets.py --ts`. `tools/art/village/README.md` has the steps.

## The one field on the shared screen: Santa's village

The one field is drawn as a village, not grey boxes (`VillageField.tsx`).

- **The map** (the first is `web/public/art/village/map.webp`, 2688 x 1512; the others are described under "The maps"): snow, the cobbled street winding from the red elves'
  Christmas tree (bottom left) to the green elves' (top right), parks, a pond, workshops. Red roofs are on the left
  half, green on the right. Its middle 1920 x 1080 is the play area, which is always whole on the screen; the
  village is painted a fifth further on every side, so a screen that is not 16:9 shows more village, never a bar.
  The top bar floats over the top of the play area, and the map keeps that strip and every tower's spot clear.
- **Units.** Everything is placed in the play area's units, 192 x 108 (`fieldOf('clash')`): ten of the map's pixels to
  one. The street is `CLASH` in `view.ts`: six corners, mirrored by a half turn about (96, 60), rounded three
  times. These are the corners the map was painted from, so a change to either needs the other. The cobbles are
  11.6 units wide (`STREET_WIDTH`; `ROAD` in the composer): room for two toys to pass.
- **Towers** stand at `CLASH_POSTS` (`postPoint`), by turns either side of the street. A post nobody stands on is a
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
- Teams read "Red elves" and "Green elves" on this screen.

The map and sprites are made by `tools/art/village/compose.py` (how: `tools/art/village/README.md`).

Not built for the village: sound, the phone in the village's look, an end-of-game picture of its own.


## The switch

- `preview: true` on a `GameDefinition` keeps it out of `registered()`, which every list of games is made from: Setup, the wheel, the default duel games, the rule pages, the remote-play ratings. `getDef(id)` still finds it, so the runtime and the screens draw one that is running.
- A room's setting `previewGames` (read through `config()`) is the server's own: `sanitizeSettings` drops it from a request, and `Rooms.create` adds it when the server was started with `JB_PREVIEW_GAMES=1` or with the debug API (dev and tests), as it does `fullBots`.
- The Game Lab lists the prototypes, marked "(Prototype)", only in such a room (`labGames(previewsOn(game))`). `startLab` refuses one anywhere else as if there were no such game.
- A prototype is never a duel's game or a tie's: `duelApps` drops it whatever the room's settings list, and `startDuelApp` refuses one.

## State and view

`ProtoState` (server only): `cfg`, `stage` (`running`, `sudden`, `done`), `startedAt`, `endsAt` (the bell; in sudden death, when it is called off), `field`, `teams`, `winner`. The `field` (`PathField`) has `asOf`, `seed`, `wave`, `nextWaveAt`, `units`, `shooters` (one a player: `post`, `weapon`, `level`, `idleUntil`, `bigAt`), `queue` (what was paid for and waits for the next wave), two `sides` (`lives`, `power`, `members`, `active`, `purses`, and counts) and the last 16 `events`.

`ProtoView` is the same without `cfg`: `layout`, `stage`, `sudden`, `startedAt`, `endsAt`, `winner`, `rules`, `field`, `teams`. A phone also gets `myTeam` and `myPurse`. Side 0 is team A.

A toy is described the same way on both battlefields: `foe` is the side it walks at and `pos` how far it has got (0 where it set out, 1 that side's tree). `placeOf` turns that into a place on a path: on two paths, that side's own path; on the one field, the one path from team A's tree to team B's.

Gotchas:

- Views drop empty lists and maps. Read through `protoView()`.
- A screen glides each toy on from `field.asOf` with `unitAt`; in a fight its pace is 0.
- An elf's reach is a stretch of the path, not a circle: on a winding path a circle would cover a stretch it does not reach. The shared screen draws the stretch.
- The one field's street winds through the village from team A's tree (bottom left) to team B's (top right), the second half the first turned half a turn (`CLASH` in `view.ts`). Left and right mean nothing on it, so the pad's hop buttons say Hop back (toward the team's own tree) and Hop forward (toward the middle) (`hopLabel`, `padDir`), and post 1 is each team's front post.
- Nothing in the engine draws a random number: the same state and the same presses give the same game however often the room wakes.

## Simulated games

`npm run analyze:towerproto -- --games 200` plays both with hands that press what `offers()` says (2 v 2, 3 v 3, 4 v 4, 3 v 4). It reports who wins by side, the median length, how games end, the presents left, the sends and levels bought, and which launcher did the hurting. Between even teams it shows:

- **Two paths**: even teams are about level at every size, a game lasts about 75 to 85 s, and nearly every game ends with a tree emptied before the bell, so the bell seldom rings. Three against four goes to the three about 7 times in 10 (two against three is level): the smaller team's harder throws make up more than a missing elf. A team that never levels up loses to one that never buys toys. The cannon and the Big One do most of the hurting; the snowball about a sixth.
- **One field** (games land on all nine maps, by seed; each game's result says which, `map`): every game ends with a winner. About seven in ten go to the bell, one or two in ten end with a tree emptied, the rest in sudden death; a team has five or six presents left. Even teams come out level (45 to 52 in 100 over 240 games a size) and no map leans to a side. Three against four is 56 to 44 for the three; two against three 44 to 56. A team that only buys toys loses to one that only levels up three times in four. Bumps do about a tenth of the hurt, the cannon a third, the Big One nearly four tenths, the snowball a sixth.

## Open questions

Not built, and for the owner to decide:

- Which battlefield, if either, replaces Elf Tower Wars. Until then both stay previews and Elf Tower Wars stays as it is.
- Whether the bump should cost a toy anything (it knocks a little health off both; a tenth of all hurt).
- Three against four on two paths: `evenUp` at 1 favours the three, at 0.5 the four.
- Whether a Big One with nothing in reach should be thrown away or refused.
- Whether a paid-for toy should pay a bounty (it pays none: with a bounty every purchase funded the next).
- A setting for how many play at once (it holds four a side).
- Art, sound, music, a place in the rule pages, a remote-play rating, a relaxed pace.
