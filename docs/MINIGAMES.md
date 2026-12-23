# The mini-game platform

A mini-game is a short game inside a duel or a tiebreak. This page explains how games plug into the room, what every game shares, and how to add one. The code is in `web/src/core/minigames/`.

**Try a Duel** opens a dedicated practice room from the homepage. A laptop or TV shows the game and its six-character pairing code. One phone scans or types the code, then chooses a game, starts it and requests rematches. The phone keeps a separate seat for each practice code. Practice uses Game Lab rules and bots. AI Art Critic requires a critic configured for a hosted exchange.

**Mini-game Cup** uses the same pairing and Game Lab engines. The first phone hosts, chooses how many rounds (`CUP_ROUNDS`: one to eight, three to begin with) and the game for each and starts each round. Two to eight people enter before the first round: a cup is for a group and seats no bot (one person alone is pointed to Try a Duel). The room fixes the roster and lineup at the start, saves Cup standings after each round and shows a shared podium after the last.

There are three kinds of game, built differently:

- Runtime games (six, below): a pure `GameDefinition` run by one runtime. This is the platform, and most of this page.
- The two party games, Sketch-Off and Whack-an-Elf: an older, simpler shape that the whole table plays. See "The party games".
- AI Art Critic: a duel game with its own small state machine and a server-side AI call. See `docs/games/ai-draw-off.md`.

| Game | Id | Page |
|---|---|---|
| Pass the Gremlin | `pass_the_gremlin` | `docs/games/gremlin.md` |
| Reindeer Ring Toss | `reindeer_ring_toss` | `docs/games/ringtoss.md` |
| Great Gift Conveyor | `gift_conveyor` | `docs/games/conveyor.md` |
| Nutcracker Knockout | `nutcracker_knockout` | `docs/games/knockout.md` |
| Mecha Santa Mayhem | `mecha_santa` | `docs/games/mecha.md` |
| Elf Tower Wars | `elf_tower_wars` | `docs/games/towers.md` |
| Sketch-Off (party) | `sketch_off` | `docs/games/sketch-off.md` |
| Whack-an-Elf (party) | `whack_elf` | `docs/games/whack-an-elf.md` |
| AI Art Critic (duel game) | `draw_off` | `docs/games/ai-draw-off.md` |

### Prototypes: the switch

A game can be tried before players get it. No game is a prototype today; the switch is held by a test-only one (`web/src/core/minigames/testgames/previewGame.ts`).

- `preview: true` on a `GameDefinition` keeps it out of `registered()` (`web/src/core/minigames/registry.ts`), which every list of games is made from: Setup, the wheel, the default duel games, the rule pages, the remote-play ratings. `getDef(id)` still finds it, so the runtime and the screens draw one that is running. `previewGames()` lists them, `isPreview(id)` asks.
- A room's setting `previewGames` (read through `config()`) is the server's own: `sanitizeSettings` drops it from a request, and `Rooms.create` adds it when the server was started with `JB_PREVIEW_GAMES=1` or with the debug API (dev and tests), as it does `fullBots`.
- The Game Lab lists the prototypes, marked "(Prototype)", only in such a room (`labGames(previewsOn(game))` in `web/src/core/minigames/lab.ts`). `startLab` refuses one anywhere else as if there were no such game.
- A prototype is never a duel's game or a tie's: `duelApps` drops it whatever the room's settings list, and `startDuelApp` refuses one.
- Its briefing lines go in `PREVIEW_HOW_TO` (`web/src/ui/Briefing.tsx`), not `HOW_TO`, whose every line must be on the rules page.
- The tests (`web/src/core/minigames/preview.test.ts`, `server/src/room/preview-room.test.ts`, `web/src/ui/previewHowTo.test.ts`) prove the switch with a test-only prototype, `web/src/core/minigames/testgames/previewGame.ts`.

## What a GameDefinition is

A definition (`web/src/core/minigames/contracts.ts`) is data plus pure functions. It never touches the room, the clock or the network. It never moves chips or gifts. Nothing in it is about Christmas.

| Hook | What it does |
|---|---|
| `id`, `version`, `label`, `emoji`, `rules` | Identity and a one-paragraph rules text (the fallback for the briefing). |
| `categories` | Tags (`real_time_action`, `team_based`, and so on). |
| `supportedModes` | Which `MatchMode`s it can be played in: `direct_duel`, `free_for_all`, `party_with_duelists`, `captain_teams`, `cooperative`. |
| (remote play) | Not on the definition: how a game plays on a video call is rated in `web/src/core/minigames/remote.ts` (`remoteFitness`: `fine` through one shared call, `own-screen` when each home needs its own shared screen, `room` for the same room only), beside the party games, AI Art Critic and the room duels (`ON_CAMERA_ROOM_GAMES`; the room duels Setup offers are `ROOM_GAMES`, `MORE_ROOM_GAMES` and `ROOM_IDEAS` there, and each needs a how-to card in `roomHowTo.ts`), because `compatibility.environments` lists `remote` for every game and cannot say whether the shared screen is watched for timing. Setup's remote preset (`remotePreset` in `web/src/core/settings.ts`) and the guide `web/public/play-anywhere.html` read it. |
| `compatibility` | A manifest (`CompatibilityManifest` in `web/src/core/minigames/stubs.ts`): environments, display role, topology, devices, player range, modes. `preflight()` turns it into reasons a game cannot run here. |
| `validateConfig(raw)` | Turns untrusted config into a typed one, with defaults. |
| `canAlwaysResolve(mode, config, players)` | With gift stakes, can this mode always end with one winning duelist (directly or by its own tiebreak)? |
| `createInitialState(ctx, config)` | The first `Transition`: state, events, deadlines. |
| `validateAction(ctx, state, who, action)` | Shape, actor and timing checks. Never trust a client's score, hit or result. Returns `{ ok, action }` or `{ ok: false, error }`. |
| `reduce(ctx, state, who, action)` | One action in, a `Transition` out. |
| `onDeadline(ctx, state, id)` | A server deadline came due. |
| `shiftTime?(state, ms)` | Optional. For a game settled by the clock: move every time the state holds on by `ms`. The runtime calls it after a pause or a briefing, so a belt does not jump ahead. |
| `openTo?(state, action?)` | Optional. May someone at the table who is not playing send this action now (for example a vote; no game defines it today)? Without `action`: is anything open to them now. `arenaAct` asks it only of a player at the table (never a stranger, and a fill-in bot is a participant anyway); `canAct` and the table's `offers()` then let them press what `offers` gives them; their press is not counted in `pressed`. While it says yes, `arenaView.open` is set, and a phone sitting the game out shows the game's own card instead of the watcher's. |
| `offers(ctx, state, who)` | Example actions `who` could press now. The simulator, the bots and the table's `offers()` use them, so every game gets a bot without writing one. |
| `projectForPlayer`, `projectForTv`, `projectForHost` | The view each kind of screen gets. |

A `Transition` is `{ state, events?, deadlines?, result? }`. `deadlines` replaces the pending ones (leave it out to keep them). `result` is set once, when the game is over. `MatchCtx` carries the instance id, mode, participants, the two duelists (when there are some), `connected(pid)`, `now` and a seeded `rng`.

## The lifecycle

The running game is `game.arena` (an `ArenaInstance`, `web/src/core/minigames/runtime.ts`). It lives on the server and is never sent. Every change is one plan, one commit: an action from a participant, a deadline, or a host override (logged in `overrides`).

```
startArena
  briefing  (ready check on)  ->  active  ->  completed | cancelled  ->  result hold  ->  handoff
  paused    (host)            <-> active
practice (first time a game comes up in a night):  active (practice)  ->  "Now for real" briefing  ->  active
```

Briefing (`lifecycle: 'briefing'`):

- With `settings.readyCheck` on, `startArena` makes the game but holds it still, like a pause (`paused.left` keeps each deadline's remaining time).
- Every screen shows `web/src/ui/Briefing.tsx`: how to play (`HOW_TO`, a few short lines per game; without an entry the game's `rules` are split into sentences) and who is ready.
- Each participant sends `arena_ready` (`arenaReady`). `awaited()` lists who is left: a bot is always ready and a dropped phone is not waited for.
- The last one sets `briefing.goAt` (3 s, `READY_COUNT_MS`). The room's `hostAuto` step then runs `arenaBegin`, which calls `shiftTime` and restores the deadlines. The host's `arena_start_now` (`arenaCountdown`) starts the count without waiting.
- With the ready check off, the game starts at once.
- **A team one short.** (A game with `alwaysFill` on its definition, Elf Tower Wars today, always plays a short team with its bot: `fill.fixed`, no offer to play short.) When a duel's (or a tie's) team game is dealt uneven teams, `startTeams` in `web/src/core/duelgame.ts` names the smaller team's captain and `startArena` puts a bot on that team from the start (`withBot`; `arena.fill` is `{ captainId, choice: 'bot', bot }`, with the bot's id, `fill_...`, and name). Not in the Game Lab. While the instructions are up and the count has not started (`fillOpen`), that captain's phone has one more button (`arena_fill`, `arenaFill`): "Play one short instead" sets the game up afresh without the bot (`choice: 'short'`), and "Bring the bot helper back" with one again (a new `instanceId` each time). Nobody waits on it: the captain says Ready like anyone.

Active: `arenaAct` checks the actor, the lifecycle, a recent action id (a resent action is answered, not replayed, `RECENT` is 64) and an optional state version `v`, then asks the game to validate and reduce. `arenaDeadline` runs a due deadline. Both end in `commit`, which stores the new state, bumps `stateVersion`, replaces the deadlines and, if there is a result, sets `lifecycle` and `endedAt`.

Paused: `arenaPause` stores what was left on each deadline. `arenaResume` restores them and calls `shiftTime`. A paused view carries `pausedAt`, and screens that draw from the time use it as "now".

Result hold: when the game ends by itself, its ending stays on the screens for `RESULT_HOLD_MS` (8 s) before `handoff()` runs (a `hostAuto` step). The shared ceremony comes up `CEREMONY_DELAY_MS` (1.8 s) after the game's own ending. The host's `arena_continue` moves on at once. A game the host stopped (`arenaStop`: `arena_cancel` or `arena_no_contest`) has no `endedAt` and hands off straight away.

Practice round (`settings.practiceRound`, on by default):

- The first time a runtime game comes up in a night (`game.triedGames`) it starts with `practice`, marked on every screen by `PracticeRibbon`.
- After `PRACTICE_MS` (25 s), or `PRACTICE_END_MS` (1.5 s) after it ends by itself, `arenaForReal` sets up the same game again (same people, teams and config) in a briefing with a `REAL_COUNT_MS` (4 s) count and `briefing.real`.
- A practice result is never handed off: `handoff` refuses it. The host can cut it short (`arena_skip_practice`).
- Ring Toss is left out (`OWN_PRACTICE` in `web/src/core/duelgame.ts`: it has practice throws of its own). The Game Lab never has a practice round.

## Results and the hand-off

A `GameResult` has a `status`:

| Status | Meaning |
|---|---|
| `resolved` | The game decided. May nominate `duel.winningDuelistId`. |
| `requires_tiebreaker` | Level. The host decides the duel. |
| `no_contest` | Nothing to decide (the host called it, or the game could not). |
| `cancelled` | The host cancelled. Lifecycle becomes `cancelled`. |

A result also has `winners`, `losers`, optional `placements`, `performance` (scores, contributions), `rewards` and `metrics`, and a human `reason`. `rewards` is a recommendation of Party points. The game never applies it.

`handoff()` is the only way a game affects the duel:

1. It claims `currentTurn/arenaHandedOff`, so a second call does nothing.
2. It pays each reward as Party points (and logs who got what). A player named more than once (a team's point and a medal) is paid the sum.
3. If the turn is in `minigame_arena`, it returns to `duel`. Only a `resolved` result with a nominated winner who is one of the duelists sets `duelGameWinner`. Anything else sets `duelGameOutcome` to `no_contest`, and the host picks.
4. If the ceremony has had its moment, it marks `duelAnnounced`, so the duel is not announced a second time.
5. A game never moves chips or gifts. The normal duel resolution does, after the hand-off.

Scoring policies (`web/src/core/minigames/scoring.ts`) turn raw outcomes into results and carry a version: `singleLoser`, `headToHead`, `captainTeams` (two teams under two captains; the winning team's members earn Party points), and `placeRewards` (a ladder of Party points by place for players who are not duelling).

## Modes and canAlwaysResolve

A mode says who plays and who the duel is between:

| Mode | Who plays | Duelists |
|---|---|---|
| `direct_duel` | The two duelists only. | Two. |
| `party_with_duelists` | Everyone, for themselves; the better-placed duelist wins the duel. | Two. |
| `captain_teams` | Everyone, in two teams under the duelists as captains. | Two. |
| `free_for_all`, `cooperative` | Everyone. Not used for a duel. | None. |

**A table bigger than the game holds.** A game the table plays says how many it holds: `maxPlayers` on its `GameDefinition` (the two party games: `GAMES` in `web/src/core/party.ts`). `web/src/core/roster.ts` picks who plays: the duelists (or the tied bidders) always, then whoever has sat out the most games (`game.satOut`), people before bots, ties split by a steady hash so a pick replays the same. For a duel the roster is fixed when the game is picked or spun (`currentTurn.duelRoster`), so the people sitting out know before they call the winner, and `betsOpen(game, voter)` lets only them stake a chip. A phone that is not on the roster shows the watcher's card (`sitout-card` in `web/src/player/GameScreen.tsx`). The Game Lab is always everyone. A game where nobody waits on anybody (Whack-an-Elf, Reindeer Ring Toss) has no `maxPlayers`.

**A series.** A team game with a fixed number of places a team also says `bestOf` (3: Mecha Santa Mayhem, The Great Gift Conveyor, Elf Tower Wars). At a table bigger than it holds the duel is a series (`currentTurn.duelSeries`, set with the roster): when a round's ending has been on the screens, `afterArena` in `web/src/core/duelgame.ts` either hands the duel its winner (`handoff`) or pays the round's Party points and starts the next round with a new roster, the duelists still captains. Every screen reads the round and the score from `arenaView.series` (`web/src/core/series.ts`): the opening names the round, the ending says whose round it was (`withSeries` in `web/src/core/minigames/ceremony.ts`), and the gift is only announced when the series is won. No chips are staked on a series.

**A tied bid.** A tie's game comes from the same ticked list as a duel's (`web/src/core/tiegame.ts`). `settlesTie` says which fit: a party game or a runtime game with `ranksAll` (its free-for-all scores everyone) for any number tied; a team game, a two-player game or Pass the Gremlin for a tie of two, started with the tied pair as its `duelists`; never AI Art Critic. `startTieGame` starts it (`currentTurn.tieGame`, and `tieArena` for a runtime game). When its ending has been on the screens, `arenaOver` pays its Party points and takes the same step a party game's tie takes (`tieSettled` in `web/src/core/partyflow.ts`); a game that could not decide starts Whack-an-Elf. Screens read `arenaView.tie` and say "wins the tie" (`withTie`). `duelOptions` leaves the tie's game out of the duel that follows.

`startArena` refuses a mode the game does not support. When there are duelists, it also asks `canAlwaysResolve`. A mode that can tie (two duelists can tie on taps) is refused at start with the game's reason, rather than ending with no winner. The duel picker (`web/src/core/duelgame.ts`, `whoPlays`) chooses the mode: `captain_teams` if the game supports it (a game that also supports `direct_duel` only from four at the table), `party_with_duelists` with three or more at the table if supported, else `direct_duel`.

## Views

What a screen receives is `game.arenaView` (`ArenaView`): instance id, game id, mode, lifecycle, `stateVersion`, `pausedAt`, `endedAt`, participants, duelists, `result`, `briefing`, `practice`, `stakes` and `view`. `view` is the game's own projection for that viewer: `projectForPlayer` for a phone (with its player id), `projectForTv`, `projectForHost`. The game's secrets stay on the server. Projection and the room's changes-only protocol are in `web/src/core/projection.ts` and `web/src/core/diff.ts`.

Read views defensively:

- Stored and sent state drops nulls and empty objects and arrays. A finished game has no rings left, so `throws` is missing, not `[]`.
- Compare fields with `!= null`, never by truthiness (0 is a value).
- Normalise a view when it arrives. Each game types its view beside its definition in `web/src/core/minigames/<game>/view.ts` (DOM-free), with a normaliser such as `ringView`. Screens use that.
- `host/` and `player/` never import each other. What both draw lives in `web/src/ui/` (`web/src/core/boundary.test.ts` enforces it).

A game's TV stage is keyed by its `instanceId` (`web/src/host/ArenaStage.tsx`). A replay, or the real game after practice, is a new stage. A 3D scene builds its course once, so reusing the old stage would play on the old course. The phone's card is not keyed, so its own choices last the night.

## What every game shares

- **Briefing and Go.** `web/src/ui/Briefing.tsx`: the title lands, lines come up, "GO!" flashes as the count ends (`useGo`, `GoFlash`). Games with an opening of their own (`OWN_OPENING`) get no GO. `OWN_START` in `web/src/host/ArenaStage.tsx` lists games with their own start sound.
- **Team and job, before Ready.** In a team game the phone's instructions open with the player's team (in its colour), their teammates and their job with what it does, and the roster is a column a team with each member's job under their name (`web/src/core/minigames/places.ts`: `teamsIn`, `placeOf`). Teams and jobs are dealt before the instructions go up.
- **Practice is unmistakable.** While a practice round is on, a gold band runs across the top of the shared screen and a gold frame round every screen (`PracticeRibbon`, `web/src/ui/arena.css`); a phone has the frame and a pill, since nothing may move its controls.
- **A demonstration.** On the shared screen, beside the instructions, a short scripted match of the game plays round and round until everyone is ready (`web/src/host/Demo.tsx`): the game's own engine playing a script on a clock of its own that runs slow and stands still under a caption (`web/src/core/minigames/demo/runner.ts`: `DemoRun`, `demoAt`; the scripts are `demo/scripts.ts`, `demoFor`). A script is either written out press by press (Knockout) or written by playing: a pilot reads the game's view and presses what the story needs, a `cue` names each moment as it happens, and the presses and captions are kept (`bake`: the other six). Every script stages the thing to learn and holds on it: a ring thrown short, wide, then on the hat and a full set; a toy done right and a creature made by one wrong piece; a defender running to meet an automatic wave and switching to Cannon; the Gremlin passed on and the one caught holding it; a turn, a jump taken at the lip and one missed. All seven runtime games have one (`runner.test.ts` checks each story); the older party games (Whack-an-Elf, Sketch-Off, AI Art Critic) are not on the runtime and have none. The real stage is not mounted until the count, so a slow screen draws one game at a time. Every stage draws from `arenaView.pausedAt` when it is set, which is how a demo holds a moment still. A game with no script has no demonstration.
- **A phone's controls never move.** While a game is on, nothing above the buttons changes height: the word line is two lines tall whatever it says (`.ap-word`), and a message that comes and goes has a place of its own that is always there (`.ms-phone-slot`).
- **Ceremony.** `web/src/ui/Ceremony.tsx` is the one ending, on the TV and every phone. What it says is worked out from the result alone by `ceremonyFor` in `web/src/core/minigames/ceremony.ts` (headline, winners, Party points counting up, scores). A game may add one line of its own: a short string in its result's `metrics.line` (`noteOf`, drawn as `ceremony-note`; no game adds one today). A game's stage still draws its own ending and plays its own end sound. Do not draw a second winner card. The party games end on the same card (`PartyCeremony`, `web/src/ui/CeremonyCard.tsx`).
- **Motion kit.** `web/src/ui/motion.css` and `web/src/ui/motion.tsx`: use them rather than a new keyframe, so the games move alike. See `docs/DESIGN.md`.
- **Pace.** `settings.pace` of `relaxed` (`web/src/core/minigames/pace.ts`). `RELAXED` says what more time means per game (a slower belt, a slower topple, slower toys, a longer clock). `pacedConfig` lays it under the game's config. `pacedMs` stretches Sketch-Off's drawing and voting clocks by half. A game not listed plays the same at either pace.
- **Stand-ins.** In a running `captain_teams` game, a player whose phone dropped is played by the room until they are back (`standIns` in `web/src/core/bots.ts`). Their job stays theirs. The room presses what a simulated hand would.
- **Wake lock.** `web/src/ui/wakeLock.ts` keeps phones awake during a mini-game (`useWakeLock` in `web/src/player/GameScreen.tsx`) and the TV always. Browsers offer the Screen Wake Lock API on https or localhost only.
- **Music.** `web/src/ui/music.ts` has four tracks (`lobby`, `game`, `tense`, `results`). `trackFor(game, now)` picks one from the screen's state: results when a result is in, tense for overtime, sudden death or the last seconds, else game. It plays on the TV and the console only (the TV defaults on, the console off).
- **Watching.** Someone watching a game they are not in gets `web/src/ui/ArenaWatch.tsx`, in the same full-screen frame as the players' phones (`web/src/ui/arenaPhone.css`).
- **Full screen.** A mini-game fills the TV (`web/src/host/ArenaFull.tsx`, `web/src/ui/arena.css`).
- **The console shows no game.** It is for the host's duties: while a game is on, the turn panel has one status card (`web/src/host/NowPlaying.tsx`: what is on, who is in it, where it has got to, the clock) and the host's buttons (start without waiting, pause, skip the practice, no contest, cancel). A new game needs nothing there.
- **Error boundary.** Every page is wrapped in `web/src/ui/ErrorBoundary.tsx`: a crash shows "reload", not a blank page.
- **Unknown game.** A page that does not know a game id says it needs a newer app (never another game's screen).
- **Countdowns.** Use `useServerNow` and `useSecondsLeft` (`web/src/net/hooks.tsx`) and `secsLeft` (`web/src/ui/clock.ts`), so clocks follow the room's.

## The party games

Sketch-Off and Whack-an-Elf are older than the platform and are not `GameDefinition`s. They differ from runtime games:

| | Runtime game | Party game |
|---|---|---|
| Where it lives | `game.arena` (server only) plus `game.arenaView` | `game.minigame` (a `PartyGame`), projected by `web/src/core/projection.ts` |
| Turn phase | `minigame_arena` | `minigame_party` |
| Start | `startArena` | `startPartyGame` (`web/src/core/partyflow.ts`) |
| Who plays | Set by mode | Everyone |
| Ends with | A `GameResult`, then `handoff()` | `PartyResults`, then `completeTx` |
| Rewards | A recommendation, paid by `handoff` | Paid directly: Party points 3, 2, 1, and the Elf Bonus chip |
| Briefing | `arena_ready` | `party_ready` (`mg.awaiting`, `mg.ready`) |
| Practice round, stand-ins, pace | Yes (pace per game) | No (Sketch-Off's clocks follow pace) |
| Timers | Deadlines stored in the arena | One `hostAuto` step per phase |

A party game settles a tie (the best-placed tied bidder wins) or a duel (the better-placed duelist wins). Both fill the screen (`PartyFull` in `web/src/host/WhackStage.tsx`). The Game Lab can start them too (`isPartyGame`).

## The Game Lab

`web/src/core/minigames/lab.ts` and `web/src/host/LabModal.tsx`. In the lobby the host starts any registered game, or a party game, with chosen players, mode and duelists (`lab_start`, `lab_end`). The turn gets `currentTurn.lab` and the room stays in `lobby`.

- Practice only: no hand-off, no rewards, no `teamPairs`, no practice round.
- The result stays on every screen until the host plays again or goes back to the lobby (`hostAuto` skips the hand-off for a lab game).
- `labModes(def, n)` says which modes a game can be tried in with `n` players (a duel needs exactly 2, `party_with_duelists` needs 3 or more, teams need 2 or more). `defaultLabMode` picks teams first, except that two players at a game that is both a duel and a team game get the duel.
- The real game cannot start while a lab game is on, and a lab game cannot start while something else is going on.
- `lab_*` are not in `offers()`, so the simulated host never wanders in.

## Bots

`web/src/core/bots.ts` and `web/src/core/botplay.ts`. A bot is a stand-in player (`isBot`) that the host adds in the lobby (`lab_add_bot`, `lab_remove_bots`, up to `MAX_BOTS`). The room server plays them, not a screen.

- **In a mini-game.** `botMove` presses what the game's own `offers()` says a simulated hand would, at a person's pace (`PACE`: the chance of acting per tick, per game), and sometimes wrongly (a game's `offers()` decides how often from the skill it is told: the Conveyor's simulated hand fits one of the wrong pieces on offer). How well (`playsAt`, 0 to 1): a bot in a game with people in it plays as they do. The room counts every press it takes (`arena.pressed`), and `matched` sets the bot by its own count against the people's average: behind them it plays quicker, ahead of them slower, a middling guest until they have pressed `MATCH_FROM` times each. That sets its pace only, and only so far (`BOT_MATCH.paceCap`); how well it chooses is a middling adult's whatever the pace (`BOT_MATCH.choice`, `botPlay`), so a bot slowed down for a table does not also play like a beginner. A game for two can say who is ahead (`standing` on its definition; Nutcracker Knockout does): the bot then also keeps it close, slower and more fumbling the further it leads and quicker the further it trails, and gives the person a little to begin with (`BOT_MATCH.close`, `give`). In Mecha Santa Mayhem, The Great Gift Conveyor and Nutcracker Knockout, where a quick hand wins, such a bot also has a person's hands (`BOT_PERSON`, `BotMind`): it notices a thing and its press lands a reaction later, it fumbles some presses and now and then looks away, more so the slower the table. The room server keeps each bot's memory between looks (`botMind` in `server/src/room/actor.ts`). In Whack-an-Elf a bot scores about the average of the people who have scored (it waits `WHACK_WAIT_MS` for a first score, then plays its own game; someone scoring nothing is nobody to go by). It is a rough measure: where presses are limited by what comes along (a toy at a station) it moves how well a bot presses more than how often. The host can choose a level for the practice bots instead: `game.botSkill`, 1 (a beginner) to 5 (an expert), set with the `bot_skill` intent from the Game Lab's slider; once set they keep to it, and it is also the level of a game with no people in it (3 when unset). The level scales the pace, how often a bot dithers, its share in Whack-an-Elf, and reaches a game's `offers()` as `ctx.skill` (0 to 1): Ring Toss widens its aim by `AIM_SPRAY` times `1 - skill`. Every registered game gets a bot with no extra code. A bot is always ready in a briefing.
- **In the party games.** A Whack-an-Elf bot reports a steady share of `whackBounds`. A Sketch-Off bot hands in a generated scribble (`web/src/core/doodle.ts`) and votes for a random other drawing.
- **In the main game.** `startGame` sends the bots home, so a night needs two real people. On a server whose operator sets `JB_FULL_BOTS=1` (and in dev and tests, which run with the debug API) a room's settings carry `fullBots`, and `startGame` keeps the bots (a table then needs one real person and two seats); a room's creator cannot set it (`sanitizeSettings` drops it). A bot is a phone that presses its own offers: `botChoices` is `offers()` less the mini-games' ones, `choose` picks like a so-so guest, `botTurnMove` performs after a few seconds' thought. A bot can never do what a player could not. A duel with a bot in it is never a room duel: it is an in-app game, or a coin toss the room does itself.
- **The loop.** `RoomActor.scheduleBots` (`server/src/room/actor.ts`) runs while `botsBusy` is true, every `BOT_TICK_MS` (150 ms). Each tick it first runs any due deadline, then calls `botMove` for every id in `roomPlayed` (bots and stand-ins) and commits what they do.
- **Stand-ins** are the same machinery for a human whose phone dropped, in team games only.
- **A short team's bot** (`fillInId`) is the same machinery again, for the one game it was taken for. It is never in `game.players`, so the table's rules cannot see it: `payRewards` skips it and `commit` drops its reward. The projection adds it to `players` (`fillIn: true`) for the shared screen and the phones while the game is on, so stages draw it like anyone; the console's lists do not get it. It always plays as the people in the game do (`matched`), whatever level the host chose for the practice bots; a player whose phone has dropped is played the same way.

## Engines

Engines are theme-free building blocks in `web/src/core/minigames/engines/`. They are pure, versioned (a result says which rules made it) and know nothing about the game's theme. Most are settled by the clock: the room stores a few numbers and times, and every screen draws the same thing from them, so nothing is sent per frame. The stepped one is `paths`.

| File | What it models | Settled how | Used by |
|---|---|---|---|
| `web/src/core/minigames/engines/belt.ts` | A moving line: things enter a fixed distance apart, ride past stations at the belt's speed, fall off the end. | Closed form (a position as of a time, plus a speed). | Conveyor |
| `web/src/core/minigames/engines/fight.ts` | Two fighters trading jabs and heavy punches, with guard and dodge, counters and guard breaks. | Closed form (punches land at a time). | Knockout |
| `web/src/core/minigames/engines/walker.ts` | One big clumsy robot walked by several people: legs in turn, a growing lean, walls, gaps, boosts, climbs, ropes, ice. | Closed form (the topple moment is exact). | Mecha Santa |
| `web/src/core/minigames/engines/paths.ts` | A path defence: one path between two bases, each side's units walk it at the other's base and bump the other side's as they pass, every player runs along it and throws at what is in reach, stopping units charges a big shot or a unit of one's own, waves come from a seed, and the path may fork. | Fixed-step simulation (`stepMs`), advanced lazily by `advance`. Not closed form. | Elf Tower Wars |
| `web/src/core/minigames/engines/gesture.ts` | A swipe path (screen heights and ms) turned into a launch (aim and power). The phone never says where it lands. | Pure mapping. | Ring Toss |
| `web/src/core/minigames/engines/projectile.ts` | A thrown object's deterministic 2.5D flight, where it lands, and its arc for drawing. | Closed form. | Ring Toss |
| `web/src/core/minigames/engines/targets.ts` | Pegs with oval scoring zones; a landing scores the best peg it falls on. | Pure. | Ring Toss |
| `web/src/core/minigames/engines/teams.ts` | Two captains and a fair deal of everyone else (sizes within one, past teammates split up), plus the shared clock helpers `bellAndTick` and `ringBell`. | Pure. | Conveyor, Mecha Santa, Elf Tower Wars, the Game Lab, the duel picker |
| `web/src/core/minigames/engines/roles.ts` | Jobs on a team: everyone gets a job in turn, a small team doubles up, a job whose crew dropped is open to the team. | Pure. | Conveyor, Mecha Santa |

Pass the Gremlin uses no engine: its logic is in `web/src/core/minigames/gremlin/`. The two test-only games (`web/src/core/minigames/testgames/tapRace.ts`, `snowballs.ts`) prove a game registers and runs without changing the runtime. `snowballs` is built from `gesture`, `projectile` and `targets`.

The engines' own tests are `engines.test.ts` (throw engines), `belt.test.ts`, `fight.test.ts`, `walker.test.ts`, `paths.test.ts`, `teams.test.ts` and `teamwork.test.ts` in the same folder.

## Adding a game

1. **Definition.** A folder `web/src/core/minigames/<game>/` with `<game>.ts` exporting a `GameDefinition` (all the hooks above). Reuse an engine if one fits; a new engine goes in `engines/`, theme-free and versioned. Chips and gifts are never touched: return a `GameResult`, and recommend `rewards` if Party points apply (the `captainTeams` and `placeRewards` helpers in `scoring.ts` do that). Set `shiftTime` if the state holds times.
2. **Modes.** Pick `supportedModes`, and make `canAlwaysResolve` honest: a mode that can tie must say so.
3. **Registry.** `register(...)` in `web/src/core/minigames/registry.ts`. The runtime needs no change.
4. **View types.** `web/src/core/minigames/<game>/view.ts`: the shapes screens receive, DOM-free, with a normaliser that handles dropped nulls and empty maps.
5. **Phone card.** The card in `web/src/player/<Game>Card.tsx`, added to `ARENA_CARDS` in `web/src/player/GameScreen.tsx`. Use the `.ap` frame (`web/src/ui/arenaPhone.css`, `web/src/ui/arenaPhone.tsx`). A phone not in the game gets `ArenaWatch`.
6. **TV stage.** `web/src/host/<Game>Stage.tsx`, added to `STAGES` in `web/src/host/ArenaStage.tsx`. Add it to `OWN_START` if it has its own start sound.
7. **Briefing text.** An entry in `HOW_TO` in `web/src/ui/Briefing.tsx` (a few short lines). Add it to `OWN_OPENING` if it has its own opening.
8. **Setup card.** An entry in `ABOUT_SECS` in `web/src/core/lengths.ts` (the middle game of `npm run analyze:game -- <id> --table family`) gives its card a length. Optional: an entry in `GAME_LINE` in `web/src/host/Setup.tsx` gives the card its own one-line description; without one it shows the first sentence of the game's `rules`.
9. **Music.** Check `trackFor` in `web/src/ui/music.ts` picks a fitting track from your view's `stage`, `round`, `sudden` and `endsAt` fields (the fields games share). Name each moment that makes a sound in `MOMENTS` in `web/src/ui/sfx.ts` (`<game>.<moment>`, with a synth cue to play until a recording is picked) and call `hear` from the stage or card.
10. **Bots and pace.** Add a bot reaction rate to `PACE` in `web/src/core/bots.ts`. Add what "more time" means to `RELAXED` in `web/src/core/minigames/pace.ts` if it helps.
11. **Tests.** A definition test next to the game (rules, each result status, deadlines, `shiftTime`, hidden information in the projections). Run it through the runtime like `web/src/core/minigames/runtime.test.ts` does. A room test in `server/src/room/` if the server does anything special. An e2e spec in `e2e/` that starts the game as a duel on real pages. A registered game joins the default duel list for the table sizes its modes allow, so these lists of game ids need the new one: `web/src/core/duelgame.test.ts`, `e2e/console-dialogs.spec.js` (the `duel-app-<id>` boxes), `e2e/duel-game.spec.js` and `e2e/lab.spec.js`.
12. **Remote play.** Rate it in `REMOTE_GAMES` in `web/src/core/minigames/remote.ts` (`fine` if everything a player reacts to is on their phone; `own-screen` if they time presses to the shared screen) and add its row to the table in `web/public/play-anywhere.html` (`remote.test.ts` and `web/src/ui/guide.test.ts` fail until both are done).
13. **Docs.** A page `docs/games/<game>.md` in the same shape as the others, and a row in the table at the top of this page. If a rule changes, update the rule docs too (see `docs/RULES.md`).
14. **Balance.** `npm run test:balance`: the game is covered by `web/src/sim/arena.balance.ts` the moment it is registered (it ends, it names a winner, neither seat is better, quicker hands do better), so its `offers()` has to press sensibly. Numbers of its own go in a `web/src/sim/<game>-*.balance.ts` file (`TESTING.md`, "Balance").
15. **Look at it.** Run it with bots in the Game Lab and check the TV and a phone (see `docs/DESIGN.md`, "How to check a screen").
