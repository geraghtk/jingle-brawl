# CLAUDE.md

Guidance for working in this repository. It says what is true now and where to look. Keep it that way: no history
here (see "Keeping docs current" at the end).

## What this is

**YuleDuel** (one word; the repo folder is `jingle-brawl`) is a real-time party game for a gift exchange. Guests bid
Jingle Chips on unwrapped gifts from their phones, the top bidder duels the gift's opener for it, and duels are
played in the room or as mini-games on the phones with the TV as the stage. The room server is the referee.

## Where to read

| Need | Read |
|---|---|
| How the system fits together, where a change goes | `docs/ARCHITECTURE.md` |
| The mini-game platform, engines, adding a game | `docs/MINIGAMES.md` |
| One game's rules, files, numbers and design rules | `docs/games/` (one page per game) |
| Blender and ComfyUI workflow, model comparisons and handoff between agents | `docs/MODEL_REVIEW.md` |
| The look, motion, sound, taste rules, how to photograph a screen | `docs/DESIGN.md` |
| The rules of the game (source for the rule pages) | `docs/RULES.md` |
| What is open, in order, and what the owner still has to decide | `ROADMAP.md` |
| What was done when | `CHANGELOG.md` |
| Tests, deploy, economics, the AI critic, persona agents | `TESTING.md`, `DEPLOY.md`, `ECONOMICS.md`, `AI_ART_CRITIC.md`, `agents/README.md` |

Read the page for the area before changing it, and propose changes against it.

## Commands

```bash
npm install
npm run dev                      # room server (:8787, rooms.db) + the app with hot reload (:5173, phones on Wi-Fi too)
npm run build && npm start       # production build: one Node process serves the app and the rooms

npm run test:unit                # vitest: web/src and server/src
npx tsc -p tsconfig.json --noEmit && npx tsc -p server/tsconfig.json --noEmit
npm run test:e2e                 # full Playwright suite on the room server (builds, serves, --debug-api)
npm run test:flows               # game-flow permutations only
python -m unittest discover -s tests   # the local critic's unit tests

npm run analyze:economics        # chip flows and incentives (ECONOMICS.md)
npm run analyze:points           # Party points: whole nights, where every point comes from (minutes; ECONOMICS.md)
npm run analyze:gremlin | :mecha | :towers | :snowcross   # one mini-game's own measures, on the shared simulator
npm run test:balance             # every mini-game's balance, thousands of simulated games (minutes; TESTING.md)
npm run analyze:game -- <gameId> # any mini-game simulated: who wins, how long (--list, --table family, --sweep, --trace)
npm run agents:watch | agents:sweep          # persona agents play the real app

node tools/shots/tv-audit.mjs <out> [--players 15]      # every TV scene at six window sizes + a measured report
node tools/shots/lab-shots.mjs <gameId> <out>           # a bots-only mini-game on the TV
node tools/shots/burst.mjs <gameId> <dir> --from s --to s --every ms   # frames of anything that moves
node tools/sound/render.mjs <out>                       # every sound cue as a WAV + measurements (listen: /sound-check.html)
node tools/video/walkthrough.mjs <workDir>              # records a scripted game and cuts the site's film (/watch.html); needs npm run dev and ffmpeg
```

Local screens (`npm run dev`):
- Host console: `http://localhost:5173/host.html`
- Shared screen (`tv.html`): `http://localhost:5173/tv.html?room=ABCD`
- Phone: `http://localhost:5173/player.html?room=ABCD&testId=1&name=Alice` (`?testId=N` isolates storage, so one
  browser can be many players)

One person can play a whole night here: add bots on the lobby card (they stay for the night only where the server
allows it: `npm run dev` does, the live site does not, `JB_FULL_BOTS` in `DEPLOY.md`). The Game Lab (lobby, Controls)
starts any mini-game directly, with bots anywhere.

## Rules for changing code

**Structure**
- Buttons send intents, never plans: `send({ type })`. A new button is an offer and a `perform` case in
  `web/src/core/table.ts`, its shape in `web/src/core/intents.ts`, and the action. `dispatch()` refuses anything
  not on that person's screen.
- `web/src/core/` is pure: no DOM, no I/O (the server compiles it). `web/src/host/` and `web/src/player/` never
  import each other; what both draw goes in `web/src/ui/`.
- A step the game takes by itself goes in `hostAuto` (`web/src/core/hostauto.ts`), never in a screen. The room
  moves the turn on; the host starts the night, judges a duel played in the room, and overrides.
- An action that moves chips or gifts claims a path first (`tx.claim(...)`), so it cannot apply twice.
- Read settings through `config()` (`web/src/core/settings.ts`).
- Use the shared facts instead of re-deriving them: `turn.ts` (`sitterOf`, `giftOnTable`, `bidProgress`,
  `betweenTurns`), `reveal.ts`, `rules.ts` (`reprisalTargets`, `gambitTargets`, `topTiedBidders`), `names.ts`,
  `labels.ts`, `stakes.ts`. Duel help text comes from `web/src/ui/notes.tsx`; do not hard-code rules in copy.
- A new turn phase needs a TV scene (`sceneOf` in `web/src/host/TvStage.tsx`), a phone state and an entry in
  `web/src/core/screens.ts`.

**State**
- A Misfit gift has `ownerId: 'misfit'` and `misfitOrder`; never `null`. "In the bag" means no `giftId`.
- Empty objects and nulls vanish in storage and in views: compare with `!= null`, normalise a view on read.
- A mini-game never moves chips or gifts; `handoff()` gives the duel its winner.

**Screens**
- Countdowns use the room's clock: `useServerNow` and `secsLeft`, never `Date.now()`.
- No hook after an early return.
- The TV is one 16:9 picture sized in `--tvu`; it never scrolls and nothing leaves the picture. After a change to
  it, run `tools/shots/tv-audit.mjs` and read the pictures.
- No native `prompt`, `confirm` or `alert`: the console uses `web/src/host/Dialogs.tsx`, the phone
  `web/src/ui/ConfirmSheet.tsx`.
- Never put user or AI text into `dangerouslySetInnerHTML`.
- Pages run under a CSP: no inline scripts, styles or `on*=` handlers in HTML.
- The app's CSS is one bundle: an unclosed brace in one file blanks the files after it.
- Use the motion kit (`web/src/ui/motion.css`) rather than a new keyframe; the shared opening
  (`web/src/ui/Briefing.tsx`) and ending (`web/src/ui/Ceremony.tsx`) rather than a per-game one.

**Copy and taste** (reasons in `docs/DESIGN.md`)
- No em dashes in anything players see. The product is "YuleDuel". The villain is "the Grump"; no characters owned
  by others.
- Players and hosts read "the shared screen"; "TV" is only the code's name for it (`copy.test.ts` checks).
- No reduced-motion mode: never add `prefers-reduced-motion` rules or checks.
- Backgrounds are quiet: nothing may compete with the players' pieces.
- A screen is not done until it has been photographed and looked at; anything that moves is judged from a burst of
  frames, not a still.

**Tests**
- Every fix and every new code path ships with a test that fails without it (`e2e/regressions.spec.js` for fixes).
- Playwright runs one worker. The test kit, `web/src/sim/table.ts` and `e2e/helpers.js` switch off `autoDraw`,
  `readyCheck` and `practiceRound`; a test that needs them switches them on.
- Guard tests: `web/src/core/boundary.test.ts`, and in `web/src/ui/`: `hookOrder.test.ts`, `serverClock.test.ts`,
  `cssBraces.test.ts`, `copy.test.ts`, `docs.test.ts`.
- A rule change that moves chips or bids re-runs `npm run analyze:economics`. A change to what pays a Party point
  (a game's rewards, the calls, what is on the wheel) re-runs `npm run analyze:points`. A change to a mini-game's numbers,
  or to what its simulated hand presses, re-runs `npm run test:balance` (and its `analyze:` script if it has one).

**When behaviour changes**, update in the same change: `docs/RULES.md`, `web/public/rules.html`,
`web/public/quick-reference.html` (rules), and the page under `docs/` for the area.

## Working with agents

- Pick a fitting model for each delegated job and say which.
- Parallel agents work in the one tree on disjoint files. They do not run Playwright or builds.
- Commit and push only when asked. Branch first; never commit the owner's untracked notes at the repo root.

## Keeping docs current

- Docs say what is. No dates, no "was", no names of people, no record of what changed.
- History goes in `CHANGELOG.md` only, one short entry per day of work.
- What is open goes in `ROADMAP.md`; remove an item when it is done.
- `web/src/ui/docs.test.ts` fails when a doc names a file that does not exist or uses a retired name.
