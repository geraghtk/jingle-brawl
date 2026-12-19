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
- Setup as three steps (Set the scene, Pick your games, House rules): the name of the first step, and the wording
  of the 25 "How to play" cards for room games (`web/src/core/minigames/roomHowTo.ts`), drafted without having
  played them to the owner's rules. The party tested lot has five games with shop links; the names
  "Robot Rumble" and "One-Minute Challenge" and their rules are drafts.
- A game made ahead of its party (`web/src/core/ahead.ts`): try it across real days and devices. The wording of the
  invitation, the "Is that you?" card and the privacy page's paragraph are drafts. The invitation and its poll (`web/src/core/invite.ts`) are built: its wording is a draft. Not built: changing the games after the game is made; an AI Art Critic key does not
  survive the wait (the room forgets it after two idle hours), so a dated game with that game ticked is judged by the
  host unless the key is given again.
- Bonus rounds (`web/src/core/bonus.ts`): play a quiet game with people and say whether the room adds too many (the
  automatic length is 7.5 minutes a player; a table that never duels gets a round after almost every gift) and whether
  they should pay less than the same game pays in a duel (`npx vite-node web/src/sim/bonus-whatif.ts`). Not built: a
  team bonus round has not been played in a browser test; the whole-night points model does not play them.
- The classic games (`web/src/core/classic.ts`; Setup's "Which game?"): play both with people. The names and lines
  of the three choices, and the words on the open-or-steal screens, are drafts. Not built: counting owners in place
  of steals, a Yankee swap turn (open first, then swap), a simulated classic table for the balance suite. The four
  guides (`tools/site/guides.py`) are held back until this ships; their band can then offer the classic rules.
- The film (`web/public/watch.html`), watched at speed; the word "Watch" in the landing page's bar; and the second
  line of the landing page's "Before the party" band.
- North Pole Snowboard Cross (`docs/games/snowcross.md`), a registered game, as a duel race and as a
  team knockout: play both, on real phones for the tilt. For the owner to say about the knockout:
  - its length: about 6.5 minutes for six to eight riders (five races), 8 for nine to twelve (six) and 9.25 for
    13 to 16 (seven), where the slowest tenth of events reaches ten minutes. A shorter course for round one would
    cut it;
  - 13 to 16 with winners only into pair semi-finals, or the top two into a final of four;
  - whether a medal the fill-in bot wins should pass to the next rider (today the bot keeps the place and is paid
    nothing), and whether a rider not home 8 s after the first finisher should have longer;
  - the final is between team-mates in about half of events, so the duel is settled before it;
  - the briefing lines and the words on the board, the cards and the result (`eventwords.ts`, `phonewords.ts`).
  Not built: its rule-page text and Setup card (it is not a
  registered game yet), its own sound cues, sticker art, a relaxed pace, the video-call rating, a practice of its
  own, the allowance for its length in the shared balance bands. Not tried: tilt on any real phone, frame rate
  on a TV browser with the picture split in four, a table above 16. The other three winter-games events are not
  planned yet.
- Party points (`ECONOMICS.md`, "Party points" and "Rebalancing"; `npm run analyze:points`). A right call is worth
  half a point, a quarter at a table of 13 or more, and the points meet the proposed target. Still to say, none of
  them needed for the target: whether Ring Toss should pay 3, 2, 1 when it settles a tie of three or more, as Whack-an-Elf does;
  whether duelists take place points (Whack-an-Elf and Sketch-Off pay them, Ring Toss does not); whether level
  places each take the full place points; whether the player who starts a Reprisal has the point for fighting it,
  and whether a duel's winner should have more than its loser; whether `partyPrize: none` should also stop the
  other games' points; whether a room duel or Nutcracker Knockout should pay bystanders anything beyond calls.
  The model assumes the wheel picks every game evenly, calls made 85% of the time and right 60%, nobody better
  than anybody else, and players who go on calling when a call pays nothing: real figures for these would sharpen
  it.
- Setup's game cards (`web/src/host/Setup.tsx`): the one line on each, the wording on a card's rules sheet, and
  whether "who plays" is the right way to group them.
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
  slower) has not been balanced. For the owner to say: whether a bump should cost a toy anything
  (it knocks a little health off both: a tenth of all the hurt), whether a Big One with nothing in reach should be
  thrown away or refused, and whether a toy a player paid for should pay a bounty (today it pays none).
- Elf Tower Wars maps (`docs/games/towers.md`, "The maps"): nine are baked, eight with forks, and a game
  picks one from its seed. For the owner to look at and say: which maps stay (a contact sheet, or play them: maps 4
  and 8 are tight in the middle), and whether a host should be able to choose. Not built: a street generator (the
  eight are four layouts and their upside-down twins: a search over a grid found too few good streets), maps drawn
  live so every game differs, a fork across the middle, a street with more than one fork a half.
- Mecha Santa Mayhem and Elf Tower Wars after their redesigns; the Conveyor's factory screen; the Gremlin's table
  and elimination; Sketch-Off's live wall; Whack-an-Elf's stage.
- The recorded sounds in a real night, on the phones and the shared screen: any moment too loud, too quiet,
  repeated or missing (each moment and its take: `web/sound-check.html#takes` on the dev server).
- The duel wheel in a real night (try it alone: `web/wheel-check.html` on the dev server).
- The rotating lines: any that fall flat or grate on a second hearing (pools in `web/src/ui/quips/`).
- The AI Art Critic consent step and the one-time notice, as a player meets them.
- The redrawn Reprisal reindeer and gingerbread avatar; whether other avatars should be redrawn (three are small
  full figures beside the face avatars: the nutcracker, the gnome and the llama).
- The practice round, relaxed pace, the shared briefing and ceremony in a real night.
- Numbers the owner has not confirmed: Ring Toss bystander rewards (3, 2, 1), the Conveyor's easing of a belt for the toys a team loses,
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
2. **Sound, the rest.** Every moment plays its picked recording (`web/src/ui/sfx.ts`). Still silent: Sketch-Off
   and AI Art Critic. A volume control beside the on and off switch.
3. **More team games.** `captain_teams` for Ring Toss (team total decides) and the Gremlin (the team holding it
   loses), so the default team duel is not always the same games. Reuse `web/src/core/minigames/engines/teams.ts`.
4. **Change the duel games mid-night.** A host intent (`admin_set_duel_games`) and a small editor in the sidebar;
   today the list is fixed at Setup.
5. **A line of advice near the end**: chips are worth nothing after the last gift.
6. **Onboarding.** A 60-second "How to play" on the phone generated from the settings; a demo room against bots.

7. **Balance the simulator has found** (`npm run test:balance`; each is a `WANTED` test that flips when it is fixed).
   These are simulated hands, so each wants a look first: is the game unfair, or is the game's `offers()` foolish?
   - Elf Tower Wars: the quicker team loses, about two games in three; a team that only levels up beats one that
     also buys toys (70 to 30), and one that only buys toys (80 to 20); the snowball does under a fifth of the hurt; with a button for each launcher the cannon does 46 of every 100 hurt at two against two (wanted: 45 or less; its number is pinned by what one cannon must stop); a short team with its bot is level at ordinary tables (40 to 49 in 100) but wins seven in ten against a team of simulated experts (`towerproto-fillin.balance.ts`).
   - A person against the bot in Nutcracker Knockout (`duelbot.balance.ts`; the Game Lab and Try a Duel): a grown-up wins four fights in five, a child or a grandparent one in three, an expert every one. Wanted: everyone between 35 and 80. (The shares
     in this item are from games with a round clock and have not been measured again without one.)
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
