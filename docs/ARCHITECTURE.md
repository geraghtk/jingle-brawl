# Architecture

How YuleDuel is built. This describes the system as it is; what is still to do is in `ROADMAP.md`, how it got
here is in `CHANGELOG.md`.

## The shape

```
 host console        TV              phones
 (host.html)     (tv.html)       (player.html)
      │              │                │        one WebSocket each: intents up, that screen's view down
      └──────────────┼────────────────┘
                     ▼
            room server (Node, server/)
            one RoomActor per room: the referee
              parse → due timers → dispatch → commit → save → project → send
                     │
            SQLite: the game + an event log per room
```

- **A public site**: static pages (`web/index.html` the landing page; the contact page with its feedback form; rules, quick reference, the Play anywhere guide, privacy and terms in
  `web/public/`, sharing `web/public/pages.css`, whose tokens match the app's).
- **Three kinds of screen**, all React 18 + TypeScript built by Vite (`vite.config.mts`, root `web/`):
  the host console (`web/src/host/`), the shared screen (`tv`: `web/src/tv/`, which draws with the console's components in a
  read-only mode; players and hosts read "the shared screen", the code says `tv`: page `tv.html`, viewer kind `tv`) and the phone (`web/src/player/`). What two of them draw lives in `web/src/ui/`.
  Any number of shared screens can watch one room (a hello with no token is a `tv` viewer, with no cap), each drawing
  the game on the room's clock, so on a video call each home can run its own; `tv.html?room=CODE&big=1` is for one seen
  through the call, whose lobby shows the code and the address to type large instead of a QR code.
- **One room server** (`server/`): a plain Node process. It serves the built app, holds every room, and is the only
  thing that changes a game. It has its own `server/tsconfig.json` with no DOM types.
- **One rules engine** (`web/src/core/`): pure TypeScript with no DOM and no I/O. The server runs it; the screens
  import it only to read state and to describe it (never to change it); the tests and the simulators run it directly.

## Life of a press

1. A button calls `send({ type: 'bid', amount: 2 })`. Screens never build a change themselves:
   `web/src/core/boundary.test.ts` fails if a screen imports an action.
2. `RoomClient` (`web/src/net/client.ts`) sends `{ t: 'intent', id, intent }`. The `id` is unique per press, so a
   resend after a dropped socket is answered, not done twice.
3. `RoomActor.handle` (`server/src/room/actor.ts`):
   - `parseIntent` (`web/src/core/intents.ts`) checks the shape and bounds of the message.
   - `runDue` first runs every automatic step whose time has passed, so a deadline always beats a late press.
   - `dispatch` refuses anything that is not on that person's screen right now. What is on a screen is `offers(game,
     who, now)` in `web/src/core/table.ts`; `perform()` there turns the offer into a `Plan`. Host-only `admin_*`
     and `lab_*` intents are handled in `intents.ts`.
   - The plan is committed by `commitPlan` (`web/src/core/commit.ts`), saved to the store together with an event
     row, and only then becomes the room's state. Memory never runs ahead of the store.
4. `afterChange` re-arms the room's timer and sends every connection its own view: `projectGame(game, viewer)`
   (`web/src/core/projection.ts`). A screen gets its whole view once (`state`), then only what changed (`patch`,
   from `web/src/core/diff.ts`).
5. The screen's `useRoom` hook (`web/src/net/hooks.tsx`) applies it and React draws.

**Adding a button** therefore means, in `table.ts`: a member of the `Offer` type, an entry in `offers()` (who sees
it and when) and a `perform` case; its shape in `intents.ts` (`SHAPES`); the action that builds the plan; the
button that sends the intent. A field the person types (a name, a drawing) is listed in `HAND_FILLED` so it is not
matched against the offer. Bots press what `offers()` lists (`botplay.ts` `choose`), so decide what a bot does with
it; the words for simulated guests are in `screens.ts`.

**Bids are the one press that is not in `offers()` twice.** A bid of 0 is a pass. A sealed bid can be replaced by
another `bid` until the reveal (`changesBid` in `table.ts`; the phone's Change Bid), though `offers()` lists bids
only for someone who has not bid yet.

## The rules engine (`web/src/core/`)

An **action** is a function `(game, ...) => Plan`. A `Plan` is a set of path updates plus log events, built with
`Tx` (`tx.ts`). Nothing is mutated; `commitPlan` applies it.

- **Claims.** An action that moves chips or gifts claims a path first (`tx.claim('currentTurn/resolvedBy')`). The
  commit applies it only if that path is still empty, so a double tap, a timer racing a button or a second host tab
  cannot pay twice. Every new chip-moving action does the same.
- **Settings.** Always read through `config(game.settings)` (`settings.ts`). A new setting is added in six places:
  the `Config` type, `DEFAULTS`, `LIMITS` (if it is a number), `sanitizeSettings` (what a stranger's request may
  set) and `config()` in `settings.ts`; `Settings` in `types.ts`; a field in `web/src/host/Setup.tsx`; and a row in
  the rule pages' settings table.
- **State conventions.** A Misfit gift has `ownerId: 'misfit'` and a `misfitOrder`; never `null`. "In the bag" means
  a player has no `giftId`; there is no bag list. Empty objects and nulls do not survive storage or a view, so read
  defensively (`?? {}`, `!= null`).

| File | Holds |
|---|---|
| `types.ts` | `Game`, `Turn`, `Player`, `Gift`, `Plan` |
| `tx.ts`, `commit.ts`, `diff.ts` | building, applying and diffing changes |
| `actions.ts` | lobby, start, draw, name the gift, bids, reveal, end, play again |
| `duel.ts` | `resolveDuel` (the one place a duel moves chips and gifts), yields, the Misfit Lottery |
| `duelgame.ts`, `duelready.ts`, `voting.ts` | which game a duel is, the wheel, Ready from both duellists, the table's call |
| `party.ts`, `partyflow.ts` | Sketch-Off and Whack-an-Elf |
| `ahead.ts` | a game made ahead of its party: the day (`settings.playOn`, held by the room to today through 30 days on), whether a game is waiting for it (`waitingFor`) and whether it is still kept (`keptForItsDay`, which the room's purge asks) |
| `invite.ts` | the invitation to a game made ahead: what somebody with the link is shown before they have a seat (`inviteView`: the games that are in), the catalogue of every game the host can choose from (`catalogue`), and the host setting the game list in the lobby (`setGames`) or taking a game off the invitation (`hideOnInvite`). There is no voting on games |
| `door.ts` | who waits for the host to be let in; and in the lobby, a guest back on another device asking for their seat (`seatNamed`, a knock that `claims` a seat, `admit` moving the seat to the new device) |
| `bonus.ts` | bonus rounds: what the game aims to last (`settings.gameLength`, or the host's change in `game.bonus.length`), the guess of when it will end (`bonusOutlook`), whether a round is due between two turns (`bonusDue`), the round itself (`startBonus`: a turn with `bonus` set, in `minigame_party` or `minigame_arena`), and its ending (`bonusOver`, which `arenaOver` calls; `partyBonusOver` for a party game) |
| `standings.ts` | the Party Score on the shared screen through a game: the opening word when the game starts (`game.intro`, until the host's `intro_done` or `INTRO_MS`), the board between turns when a score has changed (`standingsDue`, `showStandings` keeps the scores then and now in `game.standings`, the next name waits `STANDINGS_MS`), who moved (`standingRows`) and who leads (`leaderOf`) |
| `film.ts` | the how-to-play film (`game.film`): after Start (`settings.openingFilm`) or from the lobby (`film_play`), until it ends or the host's `film_skip`. The room waits `FILM_WAIT_MS` for a shared screen to say it is running (`reportFilm`, the one message a shared screen may send) and goes on without it if none does; `filmDiffers` is where the house rules are not the film's. The screens are in `web/src/host/Film.tsx`, the film is `web/public/site/tour.mp4` |
| `classic.ts` | the classic exchange: open or steal, a steal that is a duel (`classic_duels`), frozen gifts, the first player's last swap; `afterClassicDuel` is what `resolveDuel` does in place of a Reprisal |
| `pledge.ts` | a video-call night's gifts (`settings.giftsAhead`): entered in the lobby (`pledgeGift`), dealt at the start so nobody opens their own (`dealPledges`), unwrapped on every screen when a name is drawn (the `unwrapping` step, then `finishUnwrap`), and who gave what kept from every view until the end (`projection.ts`) |
| `tiegame.ts` | which of the night's phone games settles a tied bid, and the way from its ending to the duel |
| `roster.ts`, `series.ts` | who plays a game that holds fewer than the table, and a duel played best of three with a new crew each round |
| `drawoff.ts` | AI Art Critic |
| `minigames/` | the mini-game platform and its games (`docs/MINIGAMES.md`) |
| `table.ts`, `intents.ts` | who may press what, and the wire shape of each press |
| `hostauto.ts`, `scheduler.ts` | every automatic step, as data |
| `projection.ts` | what each screen may know |
| `turn.ts`, `reveal.ts`, `rules.ts`, `names.ts`, `labels.ts`, `stakes.ts`, `scoring.ts`, `recap.ts` | facts derived from the state that screens and rules share: use these, do not re-derive |
| `nudge.ts` | does the game wait on the host (the dot on the host's phone tab) |
| `screens.ts` | the TV and a phone described in words (for simulated guests) |
| `bots.ts`, `botplay.ts`, `doodle.ts` | stand-in players |
| `admin.ts` | the host's Manual Override and Undo |
| `settings.ts`, `avatars.ts`, `rng.ts` | settings, avatar list, seeded random |
| `testkit.ts` | `table(n)`, `apply`, `ctx` for unit tests |

### The turn

```
lobby → main ─┬─ (draw) → naming (or unwrapping: gifts entered beforehand) → bidding → reveal ─┬─ no bids: opener keeps
              │                                       ├─ one top bid: duel_pending / yield_pending → duel
              │                                       └─ tied top bid: tiebreaker_pending → its game (minigame_party or minigame_arena) → duel
              │        duel → [minigame_arena | minigame_party | minigame_draw_off] → verdict → reprisal?
              └─ every gift open, someone without one → endgame (endgame_choice → steal duel | endgame_bidding → endgame_reveal)
        → ended  (→ lobby again with "play again")
```

A classic game (`settings.style`, `core/classic.ts`) has its own, shorter turn: `(draw) → classic_choice ─┬─ open: naming (or unwrapping) → turn over` `└─ steal: the gift moves (or, with duels, duel → it moves if the thief wins, else the thief opens) → classic_choice for the player robbed`, and after the last gift `classic_final` (the first player's swap). It never enters `bidding`, `reprisal` or `endgame`. `isClassic`, `usesChips` and `keepsScore` say what a screen should leave out.

`game.phase` is `lobby | main | endgame | ended`; `game.currentTurn.phase` is the step inside it. `currentTurn` is
absent between turns: `betweenTurns(game)` in `turn.ts` says what comes next (`draw`, `endgame` or `done`).
`game.lastDuel` is the outcome the room publishes so every screen shows the same verdict. `game.handover` is which gifts last changed hands and between whom (`web/src/core/handover.ts`: written when a duel is settled or a Misfit is claimed by Reprisal, cleared by Undo); the screens word it with `handoverLines` and `myHandover`, and "in one room" is a game without `giftsAhead`.

### The room moves the turn on

`hostAuto(game)` (`hostauto.ts`) returns the steps that are due and when. Each has a `key` that changes when the
state it waits on changes, so it runs once. The room server arms one timer for the earliest (`RoomActor.schedule`)
and, because steps are derived from saved state, a restarted server re-arms them. The simulated table runs the same
list on a virtual clock.

| Step (`key` prefix) | When |
|---|---|
| `keep` | the loser of a duel is choosing which gift to keep (`currentTurn.phase` `keep_choice`): at `keep.endsAt` they keep their own (`keepChoice` in `core/duel.ts`) |
| `intro`, `standings` | the opening word ends by itself after `INTRO_MS`; between turns, a changed Party Score puts the board up first (`core/standings.ts`), and the steps below wait for it |
| `autodraw`, `autoend` | between turns with `settings.autoDraw`: draw the next name (or first play a bonus round, when `bonusDue` says the game is on course to end well short: `core/bonus.ts`), or end the night when everyone has a gift |
| `bonusq` | the host asked for a bonus round during a turn: it starts when the turn is over, whoever draws the names |
| `reveal` | a moment after the last connected bidder is in |
| `tie` | a tied top bid starts its game |
| `spin`, `vote`, `toss` | the wheel picks the duel game; the table's call opens; a bot's room duel is a coin toss |
| `duelgo` | both duellists pressed Ready (`duelready.ts`; a bot is always ready, a dropped phone is not waited for) |
| `appgo`, `app` | an in-app duel game starts itself, and its winner settles the duel |
| `party`, `draw` | each phase of a party game and of AI Art Critic |
| `arena` | a runtime mini-game's deadlines, briefing, practice hand-over and hand-off |
| `endgame`, `lottery` | the Misfit Lottery begins, and draws its next player |

A new automatic step goes in `hostAuto`, never in a screen. A step that waits for a person needs a time to wait
until, and a turn has no start time of its own: the action that opens the wait stores one on the turn
(`voteEndsAt`, `duelGameAt`, a bid's `submittedAt`) and the step reads it. Test a step in
`web/src/core/hostauto.test.ts` and, for the room's timers, `server/src/room/actor.test.ts`. A stuck turn has one
way out, the host's Manual Override and `resetTurn` (`admin.ts`). What stays the host's: starting the night, the winner
of a duel played in the room (a physical game), and overrides. `nudge.ts` lights the host's dot only for those.

### How a duel played in the app ends

1. The game's `reduce` returns a `resolved` result naming the winning duellist; the runtime marks the arena
   `completed` with `endedAt`.
2. `hostAuto` step `arena|...|handoff`, after the ending has had `RESULT_HOLD_MS` on the screens, runs `handoff()`
   (`minigames/runtime.ts`): it claims `currentTurn/arenaHandedOff`, returns the turn to `duel`, sets
   `currentTurn.duelGameWinner`, pays any Party points, and marks `duelAnnounced`.
3. `hostAuto` step `app|...` sees `duelGameWinner` and runs `resolveDuel` (`duel.ts`): it claims
   `currentTurn/resolvedBy`, moves the chips and gifts once, and writes `game.lastDuel` (with `announced`).
4. Meanwhile `projectGame` adds `stakes` (what the winner takes, from `stakes.ts`) to the ending every screen is
   showing, so the game's ceremony announces the duel itself.
5. `web/src/host/DuelVerdict.tsx` (TV; the console says it in a line) and `web/src/player/VerdictModal.tsx` (phones) show a verdict
   for every duel except one already `announced`.

Two claims guard it: `arenaHandedOff` against a second hand-off, `resolvedBy` against a second payment. A duel
played in the room skips steps 1, 2 and 4: the host's press runs `resolveDuel`.

### What each screen may know

`projectGame` returns a game of the same shape with secrets missing or sealed: others' bids until the reveal (the
host too, unless they use the logged Peek), others' chips when `publicChips` is off, other people's drawings,
Undo data (host only), and the running mini-game (`game.arena` stays on the server; a screen gets
`game.arenaView`, built per viewer by the game). The TV is a viewer with no token and no secrets.

## Screens

| Folder | Holds |
|---|---|
| `web/src/net/` | `client.ts` (`RoomClient`: socket, reconnect, resends), `hooks.tsx` (`useRoom`, `useServerNow`, `useSecondsLeft`), `api.ts` (create, lobby, join), `protocol.ts` (the wire types), `lan.ts` (join link and QR for this network), `storage.ts`, `seats.ts` |
| `web/src/host/` | the console: `Setup.tsx`, `GameScreen.tsx`, `TurnPanel.tsx`, `Sidebar.tsx`, `NowPlaying.tsx` (what is on, in words), `LabModal.tsx`, dialogs; and what the TV draws: `TvStage.tsx`, `TvScenes.tsx`, `TvParts.tsx`, one `*Stage.tsx` per mini-game |
| `web/src/tv/` | the TV page: the console's `GameScreen` under `HostProvider tv`, which hides every control |
| `web/src/player/` | the phone: join and rejoin (`App.tsx`, `resume.ts`, `session.ts`), `StatusCard.tsx`, `BidPanel.tsx`, one `*Card.tsx` per mini-game, `SeatTabs.tsx` (the host's phone: My game and Host tabs) |
| `web/src/ui/` | everything shared: the design tokens, motion, sound, music, icons, the briefing and ceremony, per-game pictures (`docs/DESIGN.md`) |

`web/src/host/` and `web/src/player/` never import each other. A mini-game's TV stage and phone card are picked from
a map by game id (`web/src/host/ArenaStage.tsx`, `web/src/player/GameScreen.tsx`).

Clocks: screens never trust their own. `useServerNow` gives the room's time (from ping and pong) and countdowns use
`secsLeft` (`web/src/ui/clock.ts`); `web/src/ui/serverClock.test.ts` checks it.

## The room server (`server/src/`)

| Folder | Holds |
|---|---|
| `room/actor.ts` | one room's referee (above). Knows no sockets or files: it is given a `Clock`, a `Store` and connections, so it runs the same under Node, in tests on a fake clock, or behind another runtime. Also presence (a dropped phone is "away" after a grace period), bots on a tick, and AI Art Critic's judge calls |
| `room/rooms.ts` | the registry: create, load on demand, the token secret, limits on live rooms, `purge` (a room is deleted 2 h after it ends or after 24 h idle; a screen still open on it is told, `ROOM_EXPIRED`, and forgets its seat; contact-page messages past six months go in the same pass). The store deletes for good (`secure_delete`) |
| `room/replay.ts` | rebuilds a room from its event log |
| `store/` | `Store` interface; SQLite through `node:sqlite` (`sqlite.ts`) or memory |
| `auth/tokens.ts` | HMAC-signed host and player tokens; each carries the room's `born` time, so a token for an earlier room with the same code is refused |
| `node/http.ts` | the site and the app (`/` is the landing page, `/join` the phone page, an unknown page gets `404.html`; `POST /api/feedback` keeps a message from the contact page in the store, never in a log, and `GET /api/feedback` gives the inbox to the operator's token; text is sent compressed; fonts, icons and the manifest come from our own server), `POST /api/rooms`, `GET /api/rooms/:code/lobby`, `POST /api/rooms/:code/join`, `/healthz`, `/metrics`, `/api/info`, `/api/client-error`, `POST /api/critic-check` (Setup asks whether an AI critic key is good; the key is kept nowhere), `POST /api/rooms/:code/gift-link` (a player in a video-call night's lobby has their gift read from a shop's page), security headers and CSP, and `/debug` (only with `--debug-api`, only from this machine) |
| `node/ws.ts` | the WebSocket at `/ws` |
| `node/limits.ts`, `node/log.ts` | per-address limits; JSON logs and metrics that never contain names, drawings, keys or addresses |
| `web/src/core/door.ts`, `web/src/core/roomcode.ts` | who may come in: a six-character code; in the lobby anyone with it, unless Setup's "Ask me before anyone joins" is on; once the night has started a new name waits (`knocks`) until the host lets them in or turns them away (`web/src/host/Door.tsx`). The host removes a player with `removePlayer` (`web/src/core/admin.ts`). Wrong codes are counted per address (`miss` in `server/src/node/limits.ts`) on the lobby, join and socket routes |
| `link/fetch.ts`, `link/gift.ts` | the one place the server fetches an address somebody typed: a gift read from a shop's link. `fetch.ts` is the guard (https to a named public site only, the request made to the address that was checked, each redirect checked again, size and time limits, nothing of the player sent). `gift.ts` reads the page with Metascraper and fetches its picture the same way; the phone shrinks the picture. `JB_FAKE_LINKS=1` gives tests a reader that contacts nobody |
| `critic/` | AI Art Critic's judge: Claude, OpenAI, Gemini or an OpenAI-compatible service (OpenRouter, Groq, Together AI, Mistral AI) with the host's own key (held in memory only), the local critic, the operator's own endpoint from the environment, a fake one for tests; the fixed addresses in `providers.ts` |

## Trust

Anyone can create a room, so the host console is untrusted input like any phone. The server is the only authority:
intents are parsed and bounded, refused unless offered to that person, and applied one at a time. Tokens are signed
by the server. Secrets stay off screens through projections. No user or AI text goes through
`dangerouslySetInnerHTML`. Pages run under a CSP with no inline scripts or handlers. A host's AI key is never saved,
logged or put in a view, and is forgotten when the game ends. AI Art Critic sends a drawing to another company only after its
duellist has said yes on their phone (`drawoff_consent`), and never a name: the critic sees "Player A" and "Player B".
The host can delete the room at once (`delete_room` on the host's socket, `Rooms.deleteNow`: the store's rows go and every
screen gets a fatal `ROOM_DELETED`; a screen that was between connections then is told the same for ten minutes after, `Rooms.goodbye`). The landing page, the join screen and Setup show a one-time notice of what the device
keeps (`ui/Notice.tsx`, `site/notice.ts`); `web/src/ui/compliance.test.ts` holds the code to the privacy page: no cookies,
no other origins, and every storage key listed there.

## Simulation and play-testing

| Tool | What it is |
|---|---|
| `web/src/sim/simulate.ts`, `report.ts`, `strategies.ts` | whole games through the real engine for the economics report (`ECONOMICS.md`) |
| `web/src/sim/arena-sim.ts`, `game-report.ts`, `*.balance.ts` | the shared mini-game simulator: any game played by simulated people through the runtime (`npm run analyze:game`, `npm run test:balance`) |
| `web/src/sim/*-sim.ts`, `*-report.ts` | a game's own measures on the shared simulator (`npm run analyze:gremlin`, `:mecha`, `:towers`) |
| `web/src/sim/table.ts`, `live.ts`, `table-bridge.ts`, `world.ts` | a party at the table for simulated guests, on the engine or on the real app in a browser, behind one JSON-lines protocol |
| `agents/` | persona agents that play the real app (`agents/README.md`) |
| `tools/shots/` | photographs and frame bursts of the screens (`docs/DESIGN.md`) |
| `tools/art/` | the art pipeline |

## Tests

Unit tests (vitest) sit beside the code in `web/src/` and `server/src/`. Browser tests (Playwright, one worker)
are in `e2e/` and drive real pages against the room server with `--debug-api`. `TESTING.md` lists them. Every fix
and every new code path ships with a test that fails without it.

Guard tests that keep the structure honest: `web/src/core/boundary.test.ts` (screens send intents; `host/` and
`player/` stay apart; `core/` has no DOM), `web/src/ui/hookOrder.test.ts`, `web/src/ui/serverClock.test.ts`,
`web/src/ui/cssBraces.test.ts`, `web/src/ui/copy.test.ts`, `web/src/ui/docs.test.ts`.
