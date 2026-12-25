# Agent play-testing harness

Persona agents play **real** games: the real `host.html` and one real `player.html` per
agent, in a browser, against the room server. Each agent reads only what its player
could see, decides in character, and clicks the same buttons a person would. A referee
drives the host (Draw, Reveal, Start, and declaring duel winners by fair coin flip). It presses these
buttons itself because the harness was written when the host did; the room now does several of them
unprompted (see "Settings the harness needs").

Use it to:
- **Watch** a table of personalities play (`--watch`).
- **Check playability:** it catches stalls, page and console errors, alerts, buttons that never
  appear, and broken invariants. Each issue comes with screenshots.
- **Compare settings and balance:** `--sweep` runs every preset over the same seeded tables
  and writes a report.

```bash
npm run agents:watch                 # one paced game, streamed live to a single window
npm run agents:sweep                 # all presets × 8 games, headless → agents/reports/<time>/summary.md
npm run agents -- --games 5 --set max-payout=3,loser-dividend=everyone
npm run agents -- --lineup brawler,miser,shark,sibling --watch --seed 7
npm run agents -- --personas         # list the cast
npm run test:agents                  # persona unit tests
```

It starts the app and the room server (`npm run dev`) if they aren't running, and stops them
afterwards. Options are documented at the top of `play.js`.

## Settings the harness needs

The harness changes only the vote window (`vote-window=0`, so the referee calls duels once the agents
have voted) plus whatever `--set` and the preset give; everything else is the app's default
(`DEFAULTS` in `web/src/core/settings.ts`). Several defaults now move the turn without the host:
the room reveals the bids once the last one is in, a duel starts when both duellists press Ready,
`autoDraw` draws the next name itself (the drawn player then types the gift, phase `naming`), and the
Ready check and the practice round come before mini-games. The referee's Draw, Reveal and Start
clicks are still there as overrides, but it does not press Ready or type a gift on a phone, and it has
no step for the `naming` phase. For a clean run switch those off, as the Playwright kit does
(`e2e/helpers.js` `createGame`):

```bash
npm run agents -- --set auto-draw=off,ready-check=off,practice-round=off,duel-pick=off,duel-table-games=off
```

The ids are the setup screen's `<select>` ids without `setting-`. The sweep presets in `presets.js`
do not include them, so a `--sweep` with the defaults may report stalls that come from these
settings, not from the rules (not re-run since the room took over the turn).

## Which games the agents can play

- **Can:** the main game (bids, fight or yield, Gambit, Reprisal, steals, the Misfit Lottery) and the
  two party games that settle ties or serve as an in-app duel game: Whack-an-Elf and Sketch-Off.
- **Cannot:** AI Art Critic (needs the AI critic), and every runtime mini-game (`core/minigames/`: Pass
  the Gremlin, Reindeer Ring Toss, Some Assembly Required, Nutcracker Knockout, Mecha Santa Mayhem,
  Elf Snowball Chaos): a duel that picks one stalls the agents. Keep them out with `duel-table-games=off`
  and unticked games, or test them with the Playwright specs, the Game Lab and `web/src/sim/` (bots
  play them on the room server). The harness does not use bots.

## Playing with the agents (join mode)

You host and play a phone; agents fill the other seats.

1. The app and the room server: `npm run dev` (:5173).
2. Open `http://localhost:5173/host.html`, create a game, note the room code.
3. Your phone: a tab on the **same computer** at `http://localhost:5173/player.html?room=CODE&testId=1`
   (the agents read the room through the server's debug API, which answers this machine only).
4. `npm run agents:join ABCD` with your room code.
   A window streams their phones and thoughts. More options (`--players N`, default 4;
   `--lineup a,b,c`) need `node agents/play.js --watch --phones http://localhost:5173 --join ABCD …`,
   because npm swallows `--flags` in PowerShell.
5. Press **Start Game** on the host and play. The agents never touch the host page or your
   moves; they bid, vote, fight/yield, Reprise, steal and play party games for themselves.
   Gifts you type get an average value (plus each agent's own taste).

## The cast (`personas.js`)

Real-world gift-exchange types, built from shared traits: bid threshold and scale,
reserve, endgame saving, all-in, herd/FOMO, attachment to what they hold, yield
threshold, Gambit/Reprisal appetite, cost aversion, conflict aversion, spite, nemesis,
and leader-hunting.

| key | who | plays like |
|---|---|---|
| `miser` | 🧾 The Accountant | small bids, clear upgrades only, hoards |
| `brawler` | 🥊 The Alpha | bids big and often, never yields, always attacks |
| `sniper` | 🎯 The Collector | ignores average gifts, all-in on great ones |
| `wildcard` | 🎲 The Party Animal | random everything |
| `grump` | 😈 The Grudge Holder | goes after whoever beat them |
| `strategist` | ♟️ The Chess Player | modest early, saves for the endgame |
| `peacekeeper` | 🕊️ The People-Pleaser | avoids conflict, yields readily |
| `sibling` | 🤼 The Competitive Sibling | fixated on one nemesis |
| `follower` | 🐑 The Bandwagoner | bids what the room has been bidding |
| `highroller` | 🎰 The High Roller | all-in or nothing, loves a Gambit |
| `sentimental` | 🥹 The Sentimentalist | overvalues what they hold, always defends |
| `shark` | 🦈 The Endgame Shark | silent all game, steals in the Misfit Lottery |
| `contrarian` | 👑 The Kingmaker | targets whoever's winning |
| `newbie` | 🐣 The First-Timer | tiny bids, misses options |

With no `--lineup`, each game seats a random mix (`--players N`, default 6). The mix
is seeded, so every preset in a sweep sees the same tables.

**Gift value model:** each gift has a hidden quality (1 to 10), plus a personal taste offset of
about ±1.4 per player. The report's *gift value* is how much each player values what they
took home.

## Files

- `play.js`: CLI, server start-up, watch-mode stage (screencasts of every page plus commentary)
- `arena.js`: runs one game. Contains the state → whose-move → click loop, stall detection, issue capture and results
- `personas.js`: the cast and their decisions (pure functions over a "what I can see" view)
- `presets.js`: settings presets for `--sweep`
- `report.js`: results → `summary.md`

## Limits

- Party tiebreakers are agent-driven: in Whack-an-Elf each agent taps on its own phone with its
  persona's reaction time (`reflexMs`) and Grump slip rate; in Sketch-Off agents scribble and
  vote at random (drawing quality isn't modelled). Presets `party-whack` / `party-sketch`.
- Duels are coin flips, so skill is not modelled.
- Agents don't see other players' chip counts, which matches the default `publicChips: false`.
