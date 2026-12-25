# Multi-Device Testing Guide

YuleDuel is a party game where a host and multiple players interact in real time from their own devices. This guide explains how to test that interaction on a single machine.

## Quick Start

1. `npm run dev` (the room server and the app on :5173)
2. Open `http://localhost:5173/host.html` → create a game → note the room code
3. Open player tabs: `http://localhost:5173/player.html?room=ABCD&testId=1&name=Alice` (`testId=2`, `3`, … for more)
4. Start the game from the host when everyone is in

Each player tab uses `?testId=N` so it has **isolated localStorage**: tabs from the same browser act as different players.
To watch a whole party on the real app instead: `npx vite-node web/src/sim/play-table.ts -- --live --headed --players 4`.

## Manual Testing

Other ways to simulate multiple devices:

| Method | How | Notes |
|-------|-----|------|
| **Different browsers** | Host in Chrome, Player 1 in Firefox, Player 2 in Edge | Each browser has separate storage |
| **Incognito + normal** | Host in normal Chrome, Player 1 in Incognito | Incognito has isolated storage |
| **Multiple Incognito windows** | Each in its own Incognito window | May share storage depending on browser |
| **URL with testId** | `player.html?room=ABCD&testId=1&name=Alice` | Same browser, isolated storage per testId |

## URL Parameters for player.html

| Param | Example | Purpose |
|-------|---------|---------|
| `room` | `?room=ABCD` | Pre-fills room code |
| `testId` | `?testId=1` | Isolated localStorage (for multi-tab testing) |
| `name` | `?name=Alice` | Pre-fills player name |

## What to Test

- **Lobby**: Host sees players join; players see each other
- **Bidding**: All non-opener players can submit bids
- **Duels**: Challenger vs defender; votes from other players
- **Sketch-Off**: Everyone draws the prompt, votes (not for themselves); tie + party points
- **Whack-an-Elf**: Everyone taps for 20 s; live TV leaderboard; Elf Bonus chip
- **AI Art Critic**: Each player draws; AI critiques; witty verdict; duel
- **Reprisals**: Loser can target another gift
- **Endgame**: Misfit lottery, steals

## Automated E2E (Playwright)

Automated multi-user flows run with Playwright. Each "user" gets an isolated browser
context, so one run drives a host + several phones. Playwright builds the app and the
room server serves it (`--db :memory: --debug-api`), so every run starts clean.

### Setup

```bash
npm install
npx playwright install chromium
```

### Run Tests

```bash
npm run test:e2e          # everything, headless: builds, then the room server serves it (--db :memory: --debug-api)
npm run test:flows        # just the game-flow permutations, list output
npm run test:e2e:ui       # visual debugging
npm run test:e2e:headed   # watch the browsers
npx playwright test -g "AI Art Critic"   # one test by name
```


### What's Covered

| Spec | Covers |
|------|--------|
| `lobby-and-join.spec.js` | create, three join, start |
| `bidding-and-duel.spec.js` | draw, bid, reveal, duel (smoke) |
| `game-flows.spec.js` | every main-phase fork: no bids, single bidder win/loss, two bids fight/yield, ties fight/yield, reprisal offered, full game to the final tally |
| `regressions.spec.js` | one test per bug fixed (the 2026-10 review and later): settings, duel voting, Gambit and Misfit targets, reprisals, verdicts, endgame auction, party-game ties and points, AI Art Critic, help text, rejoin |
| `auto-host.spec.js` | the room moves the turn on: bids reveal themselves, a duel starts when both duellists press Ready; the console's buttons stay as overrides |
| `avatars.spec.js` | picking an avatar on join, a free one when none is picked, taken ones greyed out, the TV shows them |
| `console-dialogs.spec.js` | the console's own dialogs (never a native prompt, confirm or alert); Setup's closed groups and the Create button always in reach |
| `phones.spec.js` | the phone's revealed bids (nothing before the reveal), a reload that lands back in the game, the Leave sheet, long names that fit |
| `reconnect.spec.js` | a cut or silent WebSocket: the phone says it is reconnecting and returns to its seat; the host's "A phone died?" link |
| `server-authority.spec.js` | the room server is the referee: a phone cannot do what is not on its screen, sealed bids are never sent, a restart is survived, a token rejoins |
| `security.spec.js` | the pages work under the Content-Security-Policy (no violations); the quick reference still prints |
| `tv-view.spec.js` | the TV page: no controls, no secrets, a scene per phase, never scrolls, nothing leaves the picture (also at 1366x650) |
| `duel-game.spec.js` | which duel is played: the defender's pick or the wheel; an in-app game settles the duel |
| `tie-game.spec.js` | a tied bid settled by a ticked phone game in the arena: the tied pair play, the winner goes on to the duel |
| `bigtable.spec.js` | a table bigger than a game holds: who sits out, and best of three with a new crew each round |
| `critic-key.spec.js` | Setup checks the AI critic's key where it is typed |
| `gifts-ahead.spec.js` | a video-call night: gifts entered in the lobby and kept from other screens, a gift filled in from a shop's link, the unwrap, "send it to" at the end |
| `ready.spec.js` | the Ready check before a mini-game (instructions, every phone's Ready, then 3, 2, 1; host can start without waiting) |
| `polish.spec.js` | what every mini-game shares: the practice round, the results ceremony, Play again with the same people |
| `lab.spec.js` | the Game Lab: a mini-game with no gift or chips at stake, the result stays up, back to the lobby and the real game |
| `bots.spec.js` | practice bots and bots in the real game; the party games in the Game Lab |
| `gremlin.spec.js` | Pass the Gremlin as the duel game: keypad, TV follows, the doom settles the duel |
| `ringtoss.spec.js` | Reindeer Ring Toss: swipes and charge buttons, the TV draws each ring, the room scores from the swipe |
| `conveyor.spec.js` | Some Assembly Required: two teams' belts, stations, sleigh and bin, the team with more toys wins |
| `robots.spec.js` | Nutcracker Knockout: four pads, blows decided by the room, a robot's parts, the head last |
| `mecha.spec.js` | Mecha Santa Mayhem: jobs' pads, steps, stumbles, a team crossing the line |
| `towerproto.spec.js` | Elf Snowball Chaos from the Game Lab: the village on the shared screen, the phone picks a defender, taps a destination, switches projectile, and reconnects to the same character, a tree emptied ends it |
| `whack.spec.js` | Whack-an-Elf's show: full-screen board, live race, 3, 2, 1, the roll |
| `table-live.spec.js` | the live table: simulated guests (`web/src/sim/live-check.ts`) play a whole game on the real pages |
| `agents-join.spec.js` | the persona harness's join mode: agents play only their own seats and leave the host and the person alone |

`e2e/helpers.js` holds the shared journeys: `createGame` / `joinPlayers`, `setupTable` (host, TV and phones), `bidIntoDuel`, `toDuel`, `toArena` (the whole way to a running in-app duel game), `labStart` (a Game Lab game), `openTv`, `dueNow` (the room's pending deadlines fall due now), `arenaState`, `shotter`, and `dbGet` / `dbPut` / `dbPatch`. Its `createGame` switches off the settings that would move the turn without the test: `autoDraw` (the room drawing the next name), `readyCheck` (the briefing before a mini-game) and `practiceRound` (the first-time practice), plus the vote window, the duel pick and the table games. The simulated table (`web/src/sim/table.ts`) switches off only `autoDraw` (its scripted host draws); its guests go through the briefing and the practice round like a real room.

Tests assert **invariants** (`invariantErrors()` in `e2e/helpers.js`: chips never
negative, gift ↔ owner consistent both ways, no player holds 2 gifts, zero page errors)
rather than encoding expected chip totals. `dbGet` / `dbPut` / `dbPatch` read and inject
state through the server's debug API (this machine only) for setups that clicking can't
reach quickly (e.g. an endgame with a Misfit pile).

**Rule:** every bug fix or new code path ships with a test that fails without it.

### Other test suites

```bash
npm run test:unit                             # vitest: the rules engine, the room server, the mini-games, economics (web/src, server/src)
python -m unittest discover -s tests          # ai_art_critic.py parsing (needs its requirements)
```

Guard tests inside `npm run test:unit` that fail on a whole class of mistakes:

| Test | What it stops |
|------|---------------|
| `web/src/core/boundary.test.ts` | a screen importing a rules action (screens send intents only); `host/` and `player/` importing each other |
| `web/src/ui/hookOrder.test.ts` | a React hook called after an early return |
| `web/src/ui/serverClock.test.ts` | a countdown on the device's clock instead of the room's |
| `web/src/ui/cssBraces.test.ts` | an unbalanced brace in a stylesheet (the CSS is one bundle: one lost brace blanks the games after it) |
| `web/src/ui/copy.test.ts` | an em dash or an old product name in anything a player sees |

### Balance: simulated games (`npm run test:balance`)

Thousands of games of every mini-game, played in memory through the room's own code by simulated people, with what
the numbers must stay within. Minutes long, so it is not part of `npm run test:unit`. Run it after a change to a
mini-game's numbers or to what its simulated hand presses (`offers()`).

```bash
npm run test:balance                                             # every *.balance.ts file, side by side
npm run analyze:game -- --list                                   # the games, their modes, the tables of people
npm run analyze:game -- mecha_santa --players 3v3 --table family --games 300
npm run analyze:game -- elf_tower_wars --sweep rules.units.brute.hp=30,40,50     # one number changed, a line each
npm run analyze:game -- nutcracker_knockout --seed 3 --trace     # one game, with the game's own log
npm run analyze:towers -- --matchups                             # Elf Snowball Chaos: what stops what, a toy passing a stationary defender
npm run analyze:gremlin -- --rounds 3000                         # a game's own measures (also :mecha, :towers)
npm run analyze:points                                           # Party points over whole nights (GAMES=300 nights a table size; `-- --real 10`: phone games played out)
npm run analyze:snowcross                                        # the snowboard knockout by field size: length, team balance, fastest losers (GAMES=40 a field)
```

| File | What it holds |
|------|---------------|
| `web/src/sim/arena-sim.ts` | The simulator: `simGame` (one game from a seed), `playMany`, a share with its 95% interval (`share`, `said`), `withNumber`. It knows no game's rules: a game is its id, and each seat presses what the game's `offers()` says. A game's own file may pass a way of playing (`choose`: some of the offers, or presses of its own, such as a wrong answer), and a `watch` that is told of every press and deadline with the state before and after |
| `web/src/sim/arena-sim.ts`: `Person`, `PEOPLE`, `TABLES` | A simulated person: reaction time and how much it varies, fumbles, looking away, skill (1 to 5), a phone that drops out. Named people (`steady`, `gamer`, `adult`, `child`, `grandparent`, `distracted`) and tables of them (`family`, `friends`, ...). Both sides of a game are dealt the same people. The numbers are estimates: nobody has timed real players |
| `web/src/sim/arena.balance.ts` | What every registered game must manage, in every mode: it ends, it names a winner, neither seat is better (40 to 60), a family table gets through it, a dropped phone does not break it, quicker hands do better. A game is covered the day it is registered |
| `web/src/sim/towerproto-sizes.balance.ts`, `towerproto-maps.balance.ts`, `towerproto-choices.balance.ts` | Elf Snowball Chaos: by table size, by map, by how well people play and which projectiles do damage |
| `web/src/sim/towerproto-matchups.test.ts` | In the unit suite (it is quick): the table of what stops what, pinned, and what it is meant to say |
| `web/src/sim/gremlin-sim.ts`, `mecha-sim.ts`, `towerproto-sim.ts` | A game's own measures and report, each played by the shared simulator (`npm run analyze:gremlin`, `:mecha`, `:towers`) |
| `web/src/sim/points.ts`, `points-pool.ts`, `points-report.ts` | The points model (`npm run analyze:points`, `ECONOMICS.md`): whole nights on the real engine with the wheel, the calls and the phone games on, each phone game ended from a pool of simulated ones, and the snowboard knockout as a what-if from a pool of whole simulated events (`EVENTS=200` a field). Its quick checks are `web/src/sim/points.test.ts` in the unit suite |
| `web/src/sim/points-rules.ts`, `points-rebalance.ts` | The same nights priced again under other reward rules (what a call is worth, a cap on calls, a team series paying once, Ring Toss paying a big tie, duelists and place points, the point for fighting), a target to judge them by, and the fewest changes that meet it (section 9 of the report; `ECONOMICS.md`, "Rebalancing"). `web/src/sim/points-rules.test.ts` holds each rule to the engine's own points or to a night written out by hand |
| `web/src/sim/points.balance.ts` | Nights with pooled endings against nights with every phone game played out: the same duels, scores and game points, within a stated tolerance |
| `web/src/sim/snowcross-sim.ts`, `snowcross-report.ts`, `snowcross.balance.ts` | North Pole Snowboard Cross's own numbers (`arena.balance.ts` also covers it): the duel race inside 90 s, the knockout's length by field (4 to 16 riders), even teams at 40 to 60. `npm run analyze:snowcross` prints the tables |

How to read it:

- Every game is played from a fixed seed, so the same rules give the same numbers every time. A band is passed or it
  is not; nothing is flaky.
- A run's log has a line for each set of games: who won with the interval (`52% (44 to 60)`), the length, how games
  ended. Read a failing band against its line.
- **`WANTED`** tests are things known to be off. They are written with `it.fails`: they pass while the problem is
  there and fail the day it is gone, and are then made plain tests. The list of them is the list of balance work
  to do (`ROADMAP.md`).
- A band is a decision about the game, not a measurement. Change one when the owner changes what the game should do.

Some games have numbers of their own that `analyze:game` does not print: who the Gremlin dooms by speed and
accuracy, what a weak player costs Mecha Santa in each job, how fast a defender reacts in Elf Snowball Chaos,
which launcher does its hurting. Their reports (the `analyze:` scripts above) play the same simulator, so the hands are the
shared `Person`, and the game's file adds only its way of playing and its measures.

### Agent play-testing (playability & balance)

`agents/` has persona agents (The Accountant, The Alpha, The Endgame Shark …) that play
real games through the real pages: `npm run agents:watch` to watch one live,
`npm run agents:sweep` to compare settings presets. Stalls, page/console errors,
missing buttons and invariant breaks are reported with screenshots. See
[`agents/README.md`](agents/README.md).

### Requirements

- Node 22.5+ (the room server uses `node:sqlite`); Playwright serves everything on :4173

## Logic-Only Testing

For logic-only runs without browsers, `web/src/sim/` plays whole games through the real engine in memory (`npm run test:unit`, `npx vite-node web/src/sim/play-table.ts`). It does **not** exercise the UI.

## Manual testing on real phones (iPhone Safari, Android Chrome)

`npm run dev` on a PC; phones on the same Wi-Fi. (Windows: allow Node through the firewall on private networks.)

1. **Host on a phone:** open the PC's Wi-Fi address from `npm run dev`'s output → `player.html` → "host a new game" → Create → "Join as a player too". The phone shows two tabs, My game and Host: switching is instant, the Host tab gets a dot when the game waits on you (two players in: Start), and the console's dialogs (prompts, confirms) work inside the tab on iPhone Safari too.
2. **TV:** on the casting/TV device open the console's TV link (`tv.html?room=CODE`): no buttons, the join QR.
3. **Players:** scan the TV's QR on 2+ more phones; pick avatars; join.
4. **A round:** draw, bid (change a bid once), check the TV shows bids only as "in", the host's 👀 Peek shows amounts on the console only, reveal, duel, verdict.
**Trying one mini-game on its own: the Game Lab.** In the lobby, the console's Controls card has **🧪 Game Lab: try a mini-game**: pick the game, who plays (one player can practise alone: a free-for-all), how (head to head, everyone with two duelists, two captains' teams) and the duelists or captains, then **Start practice**. It runs on the real phones and the TV with nothing at stake (no gift, bids, chips or Party points); the result stays up until **Play again** or **Back to the lobby**, and the real game can't start until then. **On your own:** in the lab's picker, **Add a practice bot** (up to 8): bots play like a so-so guest on the room server's clock, so one person (or nobody: just watch the TV) can run any game, the team ones included. Whack-an-Elf and Sketch-Off are on the lab's list too. Bots stay when the real game starts and play it (one real person and two seats make a table: `canStart` in `core/bots.ts`). The quickest way to tune a game: the host on the PC (also "Join as a player too" for a second seat, or untick everyone else), your phone as a player. (`core/minigames/lab.ts`, `e2e/lab.spec.js`.)

5. **Pass the Gremlin** (tick it at setup; Duel pick: wheel, no room duels; or the Game Lab): the holder's phone buzzes (Android; iPhone has no vibration API), the keypad is big enough, a wrong answer waits briefly, Random and named passes work, the TV never shows the answer; Pause / Resume on the console. With the challenge mix: the memory row is readable in the time it shows; the timing marker moves smoothly (no stutter on an older phone) and a tap that looks in the zone counts (if good taps miss, the phone's clock offset or touch latency needs a look); the sound switch works and is remembered; sounds play after the first tap (iPhone's silent switch mutes them).
6. **AI Art Critic** (tick it, enter your key): both duellists draw; the TV hides drawings until judging; the critic decides; try a wrong key → the console says so without showing it.
7. **Resilience:** lock a phone for 30 s and unlock (it reconnects, same screen; a "Reconnecting..." strip shows if it takes a moment); a dead phone: the host's "A phone died?" link seats that player on another phone; turn Wi-Fi off/on mid-game; reload the host console; restart `npm run dev` mid-Gremlin (it comes back paused).
8. **Accessibility:** text zoom keeps the keypad usable. (The game ignores the OS "Reduce motion" setting on purpose: its animations are the feedback; Kevin, 2026-11-12.)
