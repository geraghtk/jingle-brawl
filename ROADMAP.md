# Roadmap

What is still to do, in the order it should be done, and what the owner still has to decide. An item is removed
when it is done; what was done is in `CHANGELOG.md`. How the system works is in `docs/`.

## Waiting on the owner

**Verdicts** (built, not yet played or judged by the owner):
- A video-call night's gifts: entered on each phone in the lobby, unwrapped on screen, "send it to" at the end.
  Not yet tried on real phones (the camera and photo picker differ by phone).
- A gift filled in from a shop's link (Metascraper behind a guarded fetch). Not yet tried against real shops: no
  live page has been fetched, so which shops allow it is unknown.
- The Setup screen's one Games group (room duels ticked, your own through a card, phone games by who plays), and a
  tied bid settled by one of the ticked phone games instead of a setting of its own.
- How many each game holds at a big table (`maxPlayers`: 8 for Mecha Santa, the Conveyor and Elf Tower Wars, 8 for
  Pass the Gremlin, 15 for Sketch-Off; Whack-an-Elf and Ring Toss take everyone), best of three with new crews for
  Mecha Santa, the Conveyor and Elf Tower Wars, and how sitting a game out feels with a real crowd. Not yet tried with people: any
  table above 15. Not built: letting those who are not drawing vote in Sketch-Off.
- The Play anywhere guide's advice on gifts when apart (`web/public/play-anywhere.html`), and the video-call switch in Setup with the ratings behind it (`web/src/core/minigames/remote.ts`).
- The room moving the turn on by itself: the pace of the automatic steps with real people (the pause before the
  bids reveal, before the next name is drawn, before an in-app game starts).
- The drawn player naming their own gift on their phone.
- Elf Tower Wars in Santa's village (`docs/games/towers.md`): see it move and play it. Not built: sound cues, the
  phone in the village's look, the win card naming the elves' colour, a setting for how many play at once. Its
  rule page picture and wheel slice are the village's snowball tower, to look at. Its relaxed pace (toys a fifth
  slower, the bell at 110 s) has not been balanced. For the owner to say: whether a bump should cost a toy anything
  (it knocks a little health off both: a tenth of all the hurt), whether a Big One with nothing in reach should be
  thrown away or refused, and whether a toy a player paid for should pay a bounty (today it pays none).
- Elf Tower Wars maps (`docs/games/towers.md`, "The maps"): nine are baked, eight with forks, and a game
  picks one from its seed. For the owner to look at and say: which maps stay (a contact sheet, or play them: maps 4
  and 8 are tight in the middle), and whether a host should be able to choose. Not built: a street generator (the
  eight are four layouts and their upside-down twins: a search over a grid found too few good streets), maps drawn
  live so every game differs, a fork across the middle, a street with more than one fork a half.
- Mecha Santa Mayhem and Elf Tower Wars after their redesigns; the Conveyor's factory screen; the Gremlin's table
  and elimination; Sketch-Off's live wall; Whack-an-Elf's stage.
- The music and the sound cues, old against new, and the wheel's clicks and landing sound (audition page:
  `web/sound-check.html` on the dev server).
- The duel wheel in a real night (try it alone: `web/wheel-check.html` on the dev server).
- The rotating lines: any that fall flat or grate on a second hearing (pools in `web/src/ui/quips/`).
- The AI Art Critic consent step and the one-time notice, as a player meets them.
- The redrawn Reprisal reindeer and gingerbread avatar; whether other avatars should be redrawn (three are small
  full figures beside the face avatars: the nutcracker, the gnome and the llama).
- The practice round, relaxed pace, the shared briefing and ceremony in a real night.
- Numbers the owner has not confirmed: Ring Toss bystander rewards (3, 2, 1), the Conveyor's speed-up over time,
  a small team striding further in Mecha Santa.

**Decisions:**
- Where to host it (`DEPLOY.md` covers one small machine with the Dockerfile; the room actor can run behind
  another runtime).
- Whether spectator betting (the pool) becomes the default. It is off by default.
- Whether players who watch a game they are not in should earn anything (today: only on a winning team, or as a
  bystander in the Gremlin and Ring Toss).
- The governing law for the terms page (marked `data-todo` in `web/public/terms.html`), and a read of the terms as
  written. The contact address on the pages needs a mailbox behind it before launch.
- A read of the privacy and terms pages by someone qualified if the site is aimed at children or at the US.
- The landing page's headline and copy (`web/index.html`).
- Claude's default model for the AI critic: it is the most capable one; a cheaper one would cost a host less per
  duel (`server/src/critic/providers.ts`, or `JB_ANTHROPIC_MODEL`).
- Whether Reindeer Ring Toss counts as fine through a shared call (`web/src/core/minigames/remote.ts`).
- Picture art for the Conveyor's four toy kinds (bear, robot, train, car), to be chosen from takes: today each
  piece is drawn in code, one small component per piece (`PIECE_ART` in `web/src/ui/conveyorBelt.tsx`), and the
  creature names' words (`web/src/core/minigames/conveyor/words.ts`) await the owner's yes.
- Art that still differs in hand: Whack-an-Elf's pop-ups (thin outlines, soft shading) beside the bold stickers;
  the `party` and `swap` icons are weak at small sizes.

**To try with a real key** (no live call has been made): one AI Art Critic each with Anthropic, OpenRouter, Groq,
Together AI and Mistral AI, and the operator's own endpoint with Ollama (`AI_ART_CRITIC.md`).

## 1. Before the site is public

1. **Removing a player in the middle of a turn, or on a night with gifts entered beforehand.** The host can remove
   someone in the lobby and between turns (`removePlayer` in `web/src/core/admin.ts`); the other cases are refused.
2. **Drawings out of the game state (security, load).** A full room's drawings are cloned, projected and saved on
   every press. Store them by reference with a smaller cap; cap the event rows read when the host connects; a
   per-room intent budget (`server/src/room/actor.ts`, `server/src/store/sqlite.ts`).
3. **Host it** (once the owner has chosen where). Build the Docker image once locally, deploy, check that per-address limits see the real client
   address behind the proxy, load test (rooms x players x drawings), back up `rooms.db`, an uptime check on
   `/healthz`.
4. **Play it on real phones** (`TESTING.md` checklist): iPhone Safari, Android Chrome and a real TV. The
   mini-games' feel (flick tuning, pad sizes, pace), the 3D games' frame rate on a TV browser, wake lock on https.

## 2. The game

1. **Betting screens.** The pool is in the engine (`web/src/core/scoring.ts`: `settleBets`, `poolOdds`, `betLine`)
   but no screen shows what a call pays or the pool. Add it to the phone's call and the TV, restore `betPool` on
   Undo, a browser test, then re-run `npm run analyze:economics`.
2. **Sound where there is none.** Sketch-Off and AI Art Critic are silent; so are the main game's moments on the TV
   (a player joining, the reveal, the wheel, the verdict) and several wins. A volume control and a mute on every
   game.
3. **More team games.** `captain_teams` for Ring Toss (team total decides) and the Gremlin (the team holding it
   loses), so the default team duel is not always the same games. Reuse `web/src/core/minigames/engines/teams.ts`.
4. **Change the duel games mid-night.** A host intent (`admin_set_duel_games`) and a small editor in the sidebar;
   today the list is fixed at Setup.
5. **A line of advice near the end**: chips are worth nothing after the last gift.
6. **Onboarding.** Setup presets ("Quick party", "Family", "Chaos") over the full form; a 60-second "How to play"
   on the phone generated from the settings; a demo room against bots.

7. **Balance the simulator has found** (`npm run test:balance`; each is a `WANTED` test that flips when it is fixed).
   These are simulated hands, so each wants a look first: is the game unfair, or is the game's `offers()` foolish?
   - Elf Tower Wars: the quicker team loses, about two games in three; a team that only levels up beats one that
     also buys toys (70 to 30), and one that only buys toys (80 to 20); two against three, the two win one game in
     three, and three against four, the three win two in three; a table of beginners leaves 4 games in 100 to the
     host; a table of beginners goes to sudden death nearly nine games in ten; the snowball does under a fifth of
     the hurt.
   - Only Ring Toss, Elf Tower Wars and the Conveyor listen to the skill a simulated hand is given; the other games'
     `offers()` ignore it, so "an expert against a beginner" cannot be asked of them yet.
8. **The simulator, further.** A ledger of where coins and chips come from and go to; ways of playing by name for
   each game (a hoarder, a spender); the party games (Whack-an-Elf, Sketch-Off) and a whole night, which the
   runtime simulator does not play.
9. **Timings from real games** (the owner said yes). The room measures how long each person takes to press once
   the game has something for them, and how often the press is the one a sensible hand would make; it keeps the
   totals by game with no room, name or seat, and they outlive the game. Two uses: the simulated people are set
   from them, and a bot matches the people by their measured pace rather than by counting presses (`matched` in
   `core/bots.ts` is the rough version). Before it is built, for the owner: the wording on the privacy page, which
   today says everything about a game is deleted.

## 3. Platform tidy

1. **Sketch-Off and Whack-an-Elf onto the mini-game platform** as `GameDefinition`s (they are the older
   `game.minigame` system). Gives server-counted Whack scores, platform games as tie-breakers, one code path.
   The largest item here: plan it on its own.
2. Small contract additions: `hydrate()` on a game (one place to normalise stored state), result builders in
   `web/src/core/minigames/scoring.ts`, per-game `words()` for `web/src/core/screens.ts`, `configFromSettings`.
3. Admin edge cases to decide and pin in `web/src/core/admin.test.ts`: `resetTurn` during a mini-game or after a
   paid bid; `undoDuel` with a late joiner.
4. Names through `web/src/core/names.ts` in the last few places that format their own
   (`web/src/core/stakes.ts`, `web/src/ui/mascots.ts`, `web/src/core/recap.ts`, `web/src/host/GameScreen.tsx`).
5. Tooling: ESLint and Prettier in CI; a build stamp in the console footer and in client error reports.

## 4. Later

- A games-only night (the owner's idea): no gifts, no bids, a run of mini-games and a leaderboard, the winner is
  the G.O.A.T. To decide first: how a night is built (a set number of rounds, or the host's playlist), who plays
  each game at a big table (the roster in `web/src/core/roster.ts` already takes turns), what scores (the games'
  places, as Party points do now), and whether chips exist at all. The Game Lab already starts any game with no
  duel behind it; this mode is that, with a score kept across games and an ending.
- Hard-coded colours and inline styles onto the tokens, worst files first; contrast fixes.
- Allow pinch-zoom on the phone page.
- Dark mode; a translation layer.
- More games from the catalogue (candidates: a snowball fight on the throw engines, which
  `web/src/core/minigames/testgames/snowballs.ts` already proves; a kart race; a line-up game).
- Learning agents on the real engine through `web/src/sim/table-bridge.ts` (`tools/rl/README.md`).

## How the work is run

- Small independent fixes go to parallel agents on disjoint files; shared files and anything about taste are done
  in the main session with the owner looking at screens.
- Every step: both `tsc` configs, `npm run test:unit`, the step's own spec, then the full `npm run test:e2e`
  before a push.
- Pause for the owner's review before anything that changes a rule, and before a new screen's design is built out.
