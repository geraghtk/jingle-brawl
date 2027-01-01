# Look, sound and feel

For Blender models, follow [the shared model review guide](MODEL_REVIEW.md) to compare candidates in the game camera.

## Mini-game scenery and controls

The shared screen uses enamel score panels, navy clocks with brass trim and the team's colour on the edge. The phone keys have an inset highlight. These treatments live in `web/src/ui/arena.css`. Keep focus, pressed, leader and hurry states distinct. Ring Toss puts its clock and objective in `web/src/host/ArenaBanner.tsx` so the title, message and fullscreen button share the available width.

Mecha Santa and Knockout look out on the same village at dusk. The rooftops move past it and the ring sees it through haze behind the crowd. The skyline is a painted Blender mesh with no ink outline or shadow pass. Keep the warm windows dimmer than the active pieces. The factory uses the same brass on its gantry and the Gremlin table uses it on the rim. In Elf Snowball Chaos only the map recedes in contrast, so the toys stand out on the street.

How YuleDuel looks, sounds and moves, and the rules that keep it consistent. The product name is YuleDuel (one word). For the mini-game platform see `docs/MINIGAMES.md`.

## Tokens and type

The visual system is called Frost: a calm, near-white app look with optional zine accents (stickers, a halftone, a riso offset on a hero headline).

- `web/src/ui/frost.css` holds the tokens and the rules that the host console and the phone share identically. It is imported before each page's own sheet. A page sheet (`web/src/host/host.css`, `web/src/player/player.css`) keeps only what differs.
- The rule pages, the quick-reference card and the privacy page share `web/public/pages.css`, in the same look. Its tokens are the same values as the app's `:root`: keep them in step. The server's CSP serves that file and Google Fonts only, so a page needs no inline styles or scripts.
- Colours: `--accent` (punch pink, `#ff3366`), `--accent2` (green, `#18b88a`), `--bg` and `--bg2` (cool grey), `--surface` (white), `--ink` and `--ink2` (near-black), `--muted`, `--line`. Extra: `--accent-gold`, `--accent-blue`. Older token names (`--accent-red`, `--bg-card`, `--text-primary`, ...) repeat the same values as literals, and `web/public/pages.css` copies the block for the static pages (a test keeps the two in step). Many components still hard-code a colour, `#ff3366` above all, so changing a token does not yet restyle everything: search for the old value after changing one.
- Type: `--f6-disp` (Space Grotesk, headings and numbers), `--f6-body` (Manrope), `--f6-zine` (Bungee, sparing), `--f6-mark` (Permanent Marker, handwritten notes). Numbers that change use tabular figures (`.f6-num`).
- Space and shape: `--space-xs` to `--space-2xl` (4 to 32 px), `--radius-sm` to `--radius-xl` (12 to 26 px), `--shadow-card`, `--shadow-modal`, `--focus-ring`.
- Zine flourishes switch on `<html data-zine="off|subtle|loud">` (subtle by default). `data-motion` is set too. Helper classes are `.f6-*` (card, chip, coin, gift) and `.fz-*` (sticker, riso, halftone, tape).
- There is one light theme. There is no dark mode.
- Games keep their own palette, art and controls inside their frame (a Gremlin is not an elf workshop). Shared chrome (bars, buttons, dialogs, the ceremony) stays Frost.

## The three screens and what each is for

| Screen | Page | For | Rules |
|---|---|---|---|
| Host console | `web/host.html` | The person running the night. Setup, controls, the full game state. It shows no game, wheel or verdict: those are the shared screen's, and the console says what is on in a status card (`web/src/host/NowPlaying.tsx`) beside the host's buttons. | Dense is fine. It can scroll. A host who also plays gets a second tab on their phone (`web/src/player/SeatTabs.tsx`). |
| Shared screen | `web/tv.html` | The screen the whole room watches (a TV, laptop, projector or tablet), read from across a room. Public view, no controls. | One fixed 16:9 picture. Never scrolls. See next section. |
| Phone | `web/player.html` | One player's private screen: bids, choices, controls. | Thumb-sized. A mini-game takes the whole screen. |

Players and hosts read "the shared screen" (the code calls it `tv`: page `tv.html`, viewer kind `tv`). The console and the shared screen show the same moment, so their words and labels must agree (never "Challenger 1" on one and "a party game settles it" on the other). They should read as one family, though not identical: the shared screen fills the screen and never scrolls.

## The TV stage

The TV's main game is its own stage, not the console's cards (`web/src/host/TvStage.tsx`, scenes in `web/src/host/TvScenes.tsx`, pieces in `web/src/host/TvParts.tsx`, styles in `web/src/ui/tvstage.css`, the sums in `web/src/ui/tvLayout.ts`).

- **One picture.** A 16:9 picture that scales to the window. Every length is in `--tvu`, one hundredth of the picture's height (`--tvu: min(1vh, .5625vw)`), so the picture is 100 by 177.78 units and is the same picture at any size. In code, `u(n)` (`web/src/host/TvParts.tsx`) turns n units into a CSS length. When the window is wider than 16:9, grids get the extra width (`usePicWidth`).
- **Never scrolls.** `html` and `body` are locked while the TV is up. Nothing may leave the picture.
- **Frame.** A top bar (name, phase badge, room code), the scene, a strip for mascots, and the players' rail along the bottom (`.tvs-pic` grid rows).
- **Scenes.** `sceneOf` maps each turn phase to a scene (a `key`, a badge and a body). A new turn phase needs a scene there. Mini-games, the duel, the verdict and the finale lie over the stage full screen (`web/src/ui/tvstage.css` sizes the duel and verdict for the room).
- **Text that fits.** `Fit` sets text as big as its box allows. It shrinks, then wraps between words, and never breaks a word or leaves the box (`fitText`, `linesAt` in `web/src/ui/tvLayout.ts`: widths are estimated from letter counts, so no screen measures anything). A one-line box with a fixed height (`boxH`) may break a long name once into two lines instead of shrinking it.
- **Rows share a size.** Names in one row (the rail, the lobby, sealed bids, under the reveal's bars) are set at one size, the one the longest ordinary name needs (`fitRow`, `row` prop on `Fit`). A name longer than `LONG_NAME` (14 letters) does not set the row (it shrinks alone), and nothing takes the row below `ROW_FLOOR` (0.6) of its maximum. Mixed sizes in a row read as a mistake.
- **The rail.** One row while the tiles stay readable, then two rows of smaller ones (`railShape`). A tile whose name would not fit grows into spare room (`railWidths`).
- **Grids.** `bestGrid` finds the columns and rows that give the biggest tile for n tiles in an area.
- **Mascots** speak only in the stage's own strip above the rail (`.tvs-says` holds the `data-mascot-slot`), never over the badge, the brand or a headline.
- **Wide and short windows.** The TV page is also watched in a browser window, wide and short (1366 by 650). Every scene must work there too (`e2e/tv-view.spec.js`).
- **Tests.** `web/src/ui/tvLayout.test.ts` for the sums, `e2e/tv-view.spec.js` for "never scrolls, nothing leaves the picture".

## The phone frame

A runtime mini-game on a phone is one frame, `.ap` (`web/src/ui/arenaPhone.css`, pieces in `web/src/ui/arenaPhone.tsx`). A game keeps its own palette, art and controls. What is the same:

- `.ap` takes the whole screen (the app header and "Leave game" are under it), with padding clear of a notch and the home bar. A practice ribbon rides in the top edge and the frame starts below it. Under the host's tab bar, it starts below the bar.
- `.ap-bar`, the top bar, one line at any width: left, who you are in this game (`.ap-pill`: your team in its colour, or the round); middle, the score; right, the clock, the round or one status (`.ap-clock`).
- `.ap-word`, the line under it: what the game says to you now. It keeps its height, so what is under a thumb never moves when the words change.
- Type: bar 13 px at weight 800, clock 13 px at 900, word 20 px at 900 (17 px on a narrow phone), all in the display face.
- Text selection and tap highlights are off in the frame.
- Someone watching a game they are not in gets the same frame (`web/src/ui/ArenaWatch.tsx`), saying what is on and to look up.
- The party games and the main game's cards are not `.ap`: they are cards in the page's flow, except while Sketch-Off or Whack-an-Elf is playing, when they fill the phone.
- Tokens and rules both pages share (`web/src/ui/frost.css`) and the full-screen frame for the TV (`web/src/ui/arena.css`, `.arena-full`) are separate from the phone's.
- `web/src/ui/cssBraces.test.ts` checks that every stylesheet's braces balance: the CSS is one bundle, so one lost brace blanks every game after it.

## Motion

One set of moves for every screen (`web/src/ui/motion.css`, `web/src/ui/motion.tsx`), so the games come in, go out and celebrate alike. Use the classes, or the keyframes and easing variables in a game's own rule, rather than a new keyframe.

- Easings: `--mo-spring` (overshoots a little: things that land), `--mo-out` (fast then gentle: things that arrive), `--mo-in` (gathers speed: things that leave). Durations: `--mo-quick`, `--mo-base`, `--mo-slow`.
- Arriving: `.mo-pop`, `.mo-up`, `.mo-down`, `.mo-left`, `.mo-right`, `.mo-fade`, `.mo-slam`. Leaving: `.mo-out`. On the spot: `.mo-shake`, `.mo-bump`, `.mo-pulse`, `.mo-bob`, `.mo-wiggle`, and `.mo-nudge` (a rock and a swell, then a rest, for as long as something is waiting for a person). A list staggers its children with `--i` (0, 1, 2, ...) on each, `--mo-step` apart.
- The hurry pulse (`.mo-hurry`) is for a clock in its last seconds.
- `Confetti` (`n`, `seed`, `forever`): paper falling over the box it is in. The pieces are fixed by the seed, so a re-render does not reshuffle the air.
- `CountUp`: a number counting up to its value, easing out. Screen readers get the value itself.
- Motion tied to events: a thing moves because something happened. Play each new game event once (`web/src/ui/useHeard.ts`): a stage remembers the newest event it handled, so a re-render or remount never replays old ones.
- A game's own moving things (a 3D ring, a belt) are drawn from the view's numbers each frame, never from React state per frame.
- There is no reduced-motion mode. Do not add `@media (prefers-reduced-motion)` rules or `matchMedia` checks for it. See "Taste rules".

## The duel wheel

When the wheel picks a duel (`web/src/ui/DuelWheel.tsx`; on the shared screen and each phone; the console only says it is spinning):

- **Any number of games.** `web/src/ui/wheelLayout.ts` lays it out for 1 to 16 options, for where the wheel will come to rest (known from the moment it is spun), so once it stops every name reads left to right, like a printed prize wheel. Up to six, each name sits along an arc near the rim with its icon toward the hub, turned over in the lower half. More than six, the name runs along the slice, rim to hub on the left and hub to rim on the right. Icons stand upright at rest too. A name takes two lines, then smaller type, never "..."; all names on a wheel share one size; if any name cannot fit at the floor (9 px; on the shared screen's small tiebreak wheel 1.6 units) every slice shows its icon alone, and a phone with more than eight games always does. The pill under the wheel names the slice under the pointer while it spins, then the winner.
- **Room duels' icons** come from a word in the name (`ROOM_ART`: rock, paper, scissors; thumb; arm or wrestle; rhyme, sing, joke...; stare; dice; coin), any other gets the dartboard (the duel sticker is candy canes, which reads as a placeholder).
- **Colours** are the four Frost accents (pink, green, gold, blue), no two neighbours alike for any count; type is ink on all four (contrast over 5 to 1).
- **Art:** the rim, hub cap and pointer are pictures (`web/public/art/wheel/`, `tools/art/README.md`), laid with the drawn slices in one SVG box, so nothing drifts at any size.
- **Motion from the room's clock** (`web/src/ui/wheelMotion.ts`, pure, tested): `wheelAngle(spin, now)` winds back a little, kicks, slows nearly as friction would, creeps a hair past its stop and settles back, done at `spunAt + SPIN_MS`. Where it stops inside the winning slice is seeded from the spin (every screen agrees, never near an edge). A late screen draws the same angle. The disc and the pointer are moved per frame outside React; the pointer flicks as each peg passes.
- **The landing is seen:** the wheel stays up, the winner vivid and the rest washed pale (their own colours through frosted glass, never darkened), for `WHEEL_HOLD_MS` (`web/src/core/duelgame.ts`), then the game's name slams in (confetti on the shared screen). Nothing the room does next (the vote opening, an in-app game starting, a bot's coin toss) comes before the hold ends (`web/src/core/hostauto.ts`).
- **Sound:** `peg` as pegs pass (at most about 14 a second, lower as it slows) and `land`; full on the shared screen, soft on each duellist's phone.
- **To look at it:** `web/wheel-check.html` on the dev server (`?n=11&index=3&size=700&stage=tv|phone&sound=full`, a Spin button) shows the wheel alone. `node tools/shots/wheel-burst.mjs <out> [--n 2,6,11] [--stages tv,phone] [--every 120]` spins it there and saves frames per count and size for `tools/shots/sheet.py <out>/tv-6 0 9000 --prefix f`.

## Names that fit

A name is never broken mid-word, never ends in "...", and never pushes its neighbours out of line.

- On the TV, `Fit` and `fitRow` (above).
- A name drawn large elsewhere (a duel corner, the verdict, the Party MVP) goes through `FitName` (`web/src/ui/FittedName.tsx`, the rules in `web/src/ui/nameFit.ts`, no DOM). The place says how many average letters fit a line at full size (`chars`) and how many lines it has (`lines`, default 2). The name is scaled down (not below `min`, default 0.4) until its longest word fits one line and the whole name fits the lines. Only a name that cannot fit even at `min` may break inside a word. It breaks at a space or after a hyphen only.
- Test names: use realistic ones. A mix of short ones, "Bot Sprinkle" and a 24-letter name, in one row.

## Art and icons

- Avatars and icons are sticker pictures (a die-cut vinyl sticker look: thick outline, flat bright colours). They are WebP files in `web/public/art/avatars/` (256 px) and `web/public/art/icons/` (160 px), made with the pipeline in `tools/art/` (Flux schnell in a local ComfyUI, cut out of a plain background). `tools/art/README.md` has the steps.
- One rule per family. Each is made by `python tools/art/normalize.py all web/public/art` (`FAMILIES` and `OVERRIDES` in that file):
  - **Stickers (avatars, icons): one even white rim, made by us.** The subject is everything inside and including its dark outline. Round it goes a white rim of the same width all the way round, with round joins and no shadow. Avatars: 2.34% of the side (6 px at 256). Icons: 3.75% (6 px at 160). Both come to about 0.8 px at their use sizes (an avatar's picture is about 35 px on a 40 px tile, an icon about 22 px), so they match side by side. The sticker fills 94% of the canvas, centred. The image model never draws the rim. Asked for "a white sticker border", Flux drew it as an offset backing with a shadow, and the cut kept a grey crescent on one side only (bottom right) of about half the avatars and icons. That was the one-sided outline. The prompt now says "no white border, no backing". Reason: on a coloured avatar tile and on the pink and ink surfaces, the rim is what makes a sticker read as a sticker, and an even rim reads as finished.
  - **Game art (gremlin, whack, wheel, ringtoss): no white rim, no grey fringe, clean edges.** The Gremlin and the Whack-an-Elf pop-ups have the model's border peeled and the outline anti-aliased onto transparency (`peel`). The wheel and the reindeer keep their exact alpha, size and place, because code measures them (`defringe`: only edge colours are cleaned). Elf Snowball Chaos' village (`web/public/art/village/`) is made whole by its composer (`tools/art/village/`) and is not run through this.
  - **The landing page's game cards (`web/public/site/game-*.webp`): the same sticker drawings with no rim.** They sit on a tinted card, where any of the model's border shows as an outline down one side, so `tools/art/site.py` peels it; `audit.py --check` covers them.
- After adding or changing any picture, run `python tools/art/audit.py --check` (exit 1 on a break: wrong size, an uneven or missing rim on a sticker, content touching the canvas edge, grey fringe, stray specks, a white rim on a game picture). `python tools/art/audit.py <outDir>` writes contact sheets (use size and 3x, on white, the app's grey and the tile colour) and `report.json`. `--compare` lays before and after side by side. Look at the sheets; the check cannot judge taste.
- `<Icon name>` draws an icon. `<Glyphs>` draws text with the emoji it knows as icons (`web/src/ui/icons.tsx`: the `ICONS` table maps an emoji to a name). The alt text is the emoji, so button names, screen readers and tests read the same.
- A new avatar needs a line in `web/src/core/avatars.ts`. A new icon needs its emoji mapped in `web/src/ui/icons.tsx`. Unit tests check every avatar and icon has its picture.
- Game art lives in folders by game: `web/public/art/gremlin/`, `ringtoss/`, `village/`, `whack/`. Each has a generator in `tools/art/`. Where code measures the art (Ring Toss pegs, the village's street and tower spots, the whack hole's 384 px canvas), move the art and the numbers together.
- The Party MVP's picture is the goat icon (a golden goat in sunglasses: the G.O.A.T.); the trophy is for a duel won and the crown for a leader or a top bid.
- The Grump is an original character: a sour troll, lime green all over with shaggy fur and pointed ears, in a black top hat with holly and a dark scarf. On the Gambit icon he is that lime green. In Whack-an-Elf the one who pops up is his cousin: the same troll, hat, holly and scarf, but brown, because a lime-green troll among green elves could not be told apart at a glance (`brown()` in `tools/art/whack2d_place.py`). The top hat, the troll's ears and the scarf are what make him ours: he never wears a red suit. Never name or describe other people's characters in art prompts or copy.
- Logos: `web/public/ydlogo3.png` is the full logo, for big spots (Setup, the join screen). `web/public/ydmark.png` is the elephant in its gift box with no tag and no bow (`tools/art/no_tag.py`), for small spots (top bars, tab icons). Do not use the full logo small.
- The landing page's top bar is white and holds the logo: tall with the full logo and the tagline beside it at the top of the page, slimmer with the mark and the wordmark once the page scrolls (`brandBar` in `web/src/site/showcase.ts`). The hero carries no logo of its own. On a phone the tagline is in the white bar too, on its own line under the logo and Host a game, and goes when the bar slims; between a phone and a wide screen it sits under the headline instead. The headline says what you do ("Unwrap. Bid. Duel."), the tagline is the fun line: both stay.
- The landing page's hero picture changes every few seconds between the bidding reveal and three games in action, the shared screen and the phone together with a caption (`heroShow` in `web/src/site/showcase.ts`). "Nothing to install." belongs beside Host a game; Try a Duel sits under the picture. The facts strip under the hero is four centred panels, the last a link to the film (`web/public/watch.html`). Under the steps of the night, one band sends a host to set up the shared screen before the party.
- The landing page's rhythm (`web/public/site.css`): every band has the same gap at its top and bottom (`--hm-sec`), a heading leads its content by `--hm-lead`, and the steps of the night are `--hm-step` apart. Each band has its own ground (grey, white, ink, pink) so sections read apart. A step's number sits on the dashed spine between its picture and its text, never inside the picture. Handwritten notes are sparing: one for a step, one for a section. For the shared screen in site pages use `web/public/art/icons/screen.webp`, for a player's device `web/public/art/icons/phone.webp` (a phone in front of a tablet); the eye is the Staring Contest.

## Mascots

Santa, an elf and a reindeer pop up with a one-liner at game moments (`web/src/ui/mascots.ts`). On the TV they speak about table-wide moments; on a phone, only about that player's own.

- They never block taps and never lie over the game. Each screen gives them a slot in its own flow (`data-mascot-slot`: the phone under its header, the TV in its strip, the console in its page). An empty slot takes no room.
- One at a time. The rules are DOM-free in `web/src/ui/mascotQueue.ts`: a line belongs to the turn it was said about, a waiting line is dropped once its turn is over or it is `STALE_MS` old, only the newest moment waits, and a bubble that must give way stays up at least `MIN_SHOW_MS` so it can be read. Idle chatter comes only when nothing else is up or waiting, and never right after another line.
- `?mascots=0` turns them off.
- Their lines are copy: no em dashes, funny, plentiful.

### Rotating lines

A line a player sees every turn is a pool, not a string, so a table does not read the same words all night.

- The pools are plain data: `web/src/ui/quips/screenPools.ts` (`SCREEN_LINES`: one pool per spot, each with a comment naming the file and the character limit its layout allows; `AWARD_BLURBS`), `web/src/ui/quips/mascotPools.ts` (`MASCOT_LINES` by moment, `OVERHEARD_LINES`) and `web/src/core/botPools.ts` (bot names and gifts, more Sketch-Off and AI Art Critic prompts). The first line of each screen pool is the line the app used before pools existed.
- `web/src/ui/quips/pick.ts` picks the line: `quip(pool, seed, step)` walks a shuffled order of the pool (the shuffle is seeded, so each room has its own order), one line further for each `step`. The same seed and step always give the same line, so the shared screen, the console and every phone show the same line for the same moment, and a reloaded screen shows the line it showed. Any `pool.length` steps in a row are all different. Nothing is stored.
- A screen asks `screenLine(spot, game, salt?)`. The seed is the room (`game.createdAt`) and the spot; the step is the turn (gifts opened, counting the one being named) or, for the duel spots (verdicts, mini-game endings, the three `{name}` titles), the duels settled so far. Neither changes while a turn goes on, so a line never changes under a player. A line seen on one phone only (the verdict, the sealed-bid words) may add the player's id as `salt`. A component that must not re-word itself when a count moves on later (the mini-game ending card, the verdict) words its lines once, as it comes up.
- Mascots walk their pool the same way, one further each time a moment comes round on that screen (`line()` in `web/src/ui/mascots.ts`).
- Placeholders: `{name}` (only the three title pools, always first; the screen puts the name in the fitted title), `{chips}` and `{n}` (`fill()`).
- To add a line: put it in its pool, within the limit in the pool's comment and the rules in "Copy rules". `web/src/ui/quips/quips.test.ts` checks sizes, limits, placeholders, duplicates and the house rules, so a bad line fails there. A test never pins the app to one line: e2e specs match the whole pool (`quipPattern(spot)` in `e2e/helpers.js`) or use a test id.
- To judge a layout on its longest line, add `?quip=<index>` to any page on the dev server (`npm run dev`): every pool shows its line at that index (`pick.ts`; it does nothing in a production build). `?quip=0` is the old fixed line.

## Sound and music

Structure only. The cues and tunes are data, and they change.

- `web/src/ui/sfx.ts`: every moment that makes a sound, in the party and in each game (`MOMENTS`: `party.unwrap`, `knockout.hit`, `snowcross.land` and so on), who hears it (the shared screen, a phone, or both) and the synth cues it plays. Screens call `hear(moment, pitch, level)`, never a cue (`web/src/ui/sfx.test.ts` checks), so each moment can have its own sound. A moment plays a recorded take once one has been picked (`TAKES`: one to three files under `web/public/sfx/`, chosen at random each time, each with its library and licence) and loaded; until then, or if a file fails, it plays its synth cues. A moment with no cues is silent until a take is picked. Files are fetched once, after the first touch, and only by the side that plays them.
- Recorded sounds come from libraries kept outside the repo (never committed; their licences allow use in a game, not handing out the files): Gamemaster Audio's Pro Sound Collection, Sonniss GDC bundles, and CC0 packs (Kenney, Freesound filtered to CC0). `node tools/sound/import.mjs <list.json>` cuts each into a short cue (lead-in silence trimmed, mono, one loudness, a short fade, MP3 at 96 kbps) in the takes folder under `web/public/sfx/` (ignored by git) with a `takes.json` for the audition page. A picked take is moved beside the others under `web/public/sfx/`, listed in `web/public/sfx/SOURCES.md`, and added to `TAKES`. All shipped files together stay under 1.5 MB.
- `web/src/ui/sound.ts`: the synth cues are made on the spot with Web Audio, with no files to load. A cue (`Cue`) is a short phrase of notes (`cueNotes`) with a top, a body and a tail, spread left to right. Voices (`VOICES`) are small synthesized instruments (chime, mallet, pluck, brass, drum, air, tin) built from sine partials, filtered noise and filtered saws with real envelopes, through a shared room reverb, a compressor and a limiter. `play(cue, pitch)` plays one, a little different each time (pitch, timing and level vary slightly), and no more than `MAX_VOICES` notes sound at once. A game's start sound plays once, when its briefing ends (`web/src/ui/startSound.ts`). `buzz` vibrates a phone. Sound is silent until the page has been touched (a browser rule) and muted per device (the choice is remembered).
- No bare square or sawtooth beeps: they read as an old computer. `web/src/ui/sound.test.ts` checks that every cue stays within hearing and that raw saws only go through a filter.
- `web/src/ui/music.ts` has three layers kept apart: the tunes (`TRACKS`, data: a bar is a string of tokens like `E5:1`, chords per bar), the score (`trackNotes`, `trackScore`, `trackFor`: pure, checked without a browser in `web/src/ui/music.test.ts`) and the player (`setTrack`, `setMusicOn`: a look-ahead scheduler on the AudioContext's own clock). The tunes are original: no carol, nothing borrowed. Four track names: lobby, game, tense, results. `trackFor` picks from what the screen shows.
- No music plays: `web/src/ui/music.ts` is kept but nothing calls it. Each device has one switch for the sound effects (`web/src/ui/SoundToggle.tsx`; on a shared screen nobody has touched, where the browser keeps the page quiet, it asks for a click in gold, and sounds missed meanwhile are dropped): a cell on the console's top strip and the shared screen's top bar, an icon by the chips on a phone. Off is remembered per device.
- Each new game event plays its sound once (`web/src/ui/useHeard.ts`). The TV plays sounds for table-wide events; each phone plays its own.
- The party's own moments (a player joining, the bids, the duel called, the calls, the verdict, a steal, the Gambit and the Reprisal, the Misfit Lottery, the standings moving) are worked out from two states of the room by one pure function (`partySounds` in `web/src/ui/partySound.ts`, which says what each keys on) and played by `usePartySound` (`web/src/ui/usePartySound.ts`), mounted once on the shared screen and once on each phone. A screen's first look at the room never sounds. A Gambit, a Reprisal, a yield and a Lottery result stand in for the plain moment they coincide with, so one change plays one sound; a burst of calls is throttled. Every button press on the console and the phones taps softly through one listener on the page, except inside a game's own card (`.ap`, the Whack-an-Elf grid, or `data-own-sound`), which sounds its own.
- To pick a recording: `web/sound-check.html#takes` lists every moment, its sound today beside its takes, with a box to tick per take; the ticks are copied out as a list. To judge a cue: `web/sound-check.html` on the dev server plays every cue, the previous version beside the current one (a cue with no previous version has only "New"; the wheel's pegs also play as a whole spin); `node tools/sound/render.mjs <out>` renders each to a WAV file and prints its length, peak, loudness and brightness. Nobody can hear a cue from the code: change one, then measure it and have the owner listen.
- Phones are kept awake during a mini-game and the TV always (`web/src/ui/wakeLock.ts`).

## Dialogs

There are no native `prompt`, `confirm` or `alert` boxes anywhere. They look foreign, block the page, and cannot be styled or tested.

- Console: `web/src/host/Dialogs.tsx` (`useDialogs`: a confirm and a notice; `GiftDialog`: the gift's name, asked each turn), shown in the host's modal (`web/src/host/Modal.tsx`).
- Phone: `web/src/ui/ConfirmSheet.tsx`, a sheet that comes up from the bottom in the app's look. Escape or a tap outside is "no".
- `e2e/console-dialogs.spec.js` fails on any native dialog.

## Ceremony

Every game ends on one shared card (`web/src/ui/CeremonyCard.tsx`, fed by `web/src/ui/Ceremony.tsx`): the headline lands, the winners come in, paper falls, Party points count up, the scores line up. When a game decided a duel, it also says what the duel was for (the gift, the pot, what the loser gets), so nothing announces that duel a second time. The party games end on the same card. Do not draw another winner card under it. What it says comes from the result alone (`web/src/core/minigames/ceremony.ts`).

## Copy rules

- No em dashes or spaced en dashes in anything players see (screens, mascot lines, rule pages, AI critic replies). Use a comma, colon, period or parentheses. `web/src/ui/copy.test.ts` scans shipped text with comments removed. The AI critic's replies are cleaned of dashes on the server.
- Say YuleDuel, one word, everywhere a player or host sees a name. The repo, package names, file names and in-world terms such as Jingle Chips keep their own names. `web/src/ui/copy.test.ts` fails on the old names.
- Say "the Grump". Never name or describe other people's characters.
- Do not hard-code rules in help text: duel help is generated from settings and the turn (`web/src/ui/notes.tsx`).
- Never put user or AI text into `dangerouslySetInnerHTML`. Let React escape it.
- Short sentences, plain words, a warm and slightly cheeky voice.

## Taste rules

Rules the product's owner has set, each with its reason. Follow them without being asked.

- **A screen must look finished.** The bar is "polished, professional". Look at a picture of the screen before calling it done: a real scene, the players' avatars, feedback when something happens, no large empty areas. The bar covers sound and use of screen space, not only art. Reason: a screen that works but looks like a wireframe is not done. The game is headed for a public release.
- **Test with realistic names, in the real window.** Mix short names, "Bot Sprinkle" and a 24-letter name. Check the TV in a wide, short browser window (1366 by 650). Look for rows that are out of line, not only overlaps. Compare the TV with the console's version of the same moment: words must agree and the look should be one family. Reason: a wrapped name that pushed its avatar out of line, a rail with names on one and two lines, and mismatched labels all reached the owner's eyes before they reached a test.
- **Quiet backgrounds.** A more interesting backdrop means muted and still: low-saturation colours from the sky's palette, no outlines on far things, depth haze, one warm colour for lights, movement only when something happens. Bright colour and constant animation are for the things players control. Reason: scenery as bright or as lively as the characters competes with the action and reads as "too busy".
- **Judge motion, not stills.** For anything that moves, capture a burst and read the contact sheet before calling it done. Check the path, not the end points: where is the thing halfway, and what is it passing through? Check where an engine's position starts at a hand-over (grip to jump, climb to vault): the picture must start from where the thing was last drawn. When adding an overlay, remove what it replaces and look at what is still drawn underneath. When one glitch is found, sweep for the same class everywhere. Reason: a still cannot show a robot sinking through a stack, a snap between two poses, or an old card left under a new one.
- **No reduced motion.** The game ignores the OS reduced-motion setting everywhere. Do not add `prefers-reduced-motion` rules or `matchMedia` checks. New effects animate unconditionally. Reason: a site-wide "no animation" rule once blanked effects that start invisible and only appear by animating (Ring Toss's stars and smoke). The animations are the feedback. Test effects with a browser context set to reduced motion to be sure nothing depends on it.
- **No em dashes in anything players see.** See "Copy rules". Reason: a stated taste.
- **The Grump, never the other name.** Reason: the other character is under active trademark and copyright, a real risk for a public site. The Grump is original.
- **Frost is the system.** New screens use its tokens and helper classes, not new colours or fonts. Restyle by editing tokens. Reason: one family of screens, and one place to change the look.
- **YuleDuel is the name.** One word, capital Y and D. Reason: one name for a public release.

## How to check a screen

Run `npm run dev` first. All the scripts below drive a running dev server and a real browser (Playwright).

| Tool | What it does |
|---|---|
| `tools/shots/lab-shots.mjs` | `node tools/shots/lab-shots.mjs <gameId> <outDir> [--bots 4] [--at 6,20,45] [--phone]`. Opens the host console, makes a room, adds practice bots, starts the game in the Game Lab and saves the TV (1920 by 1080) at each of the `--at` seconds. Also the console, and with `--phone` one joined phone. For checking how a game looks. |
| `tools/shots/burst.mjs` | `node tools/shots/burst.mjs <gameId> <outDir> [--bots 4] [--from 0] [--to 30] [--every 120] [--tv 960x540] [--phone]`. The same game, but photographs the TV every `--every` ms between `--from` and `--to` seconds, as `tv-<ms>.jpg`. It also writes `events.json`: every new event the game's state reported, so frames round a moment can be found. For anything that moves. |
| `tools/shots/sheet.py` | `python tools/shots/sheet.py <burstDir> <fromMs> <toMs> [--prefix tv] [--cols 5] [--max 20] [--crop x0,y0,x1,y1] [--out sheet.png]`. Lays burst frames side by side in order, as one contact sheet, so a movement can be read off one picture. Crop to the part that moves. |
| `tools/shots/wheel-burst.mjs` | `node tools/shots/wheel-burst.mjs <outDir> [--n 2,6,11] [--stages tv,phone] [--every 120]`. The duel wheel alone on `web/wheel-check.html`, spun and photographed through the spin, the landing and the hold, at the shared screen's and a phone's size. Read with `sheet.py <outDir>/tv-6 0 9000 --prefix f`. |
| `tools/shots/site-rhythm.mjs` | `node tools/shots/site-rhythm.mjs <outDir> [--only landing,quick]`. Photographs every site page whole at four widths (and the quick card as it prints) and writes `rhythm.md`: the space above and below each band's content, the space between bands, and the gaps between the children of every card. Use it after any change to the site's spacing. |
| `tools/shots/live-smoke.mjs` | `node tools/shots/live-smoke.mjs <baseUrl> <outDir>`. A check of a deployed site through real screens, with no debug API: makes a room, opens the shared screen, joins three phones, starts, and photographs every screen. |
| `tools/shots/tv-audit.mjs` | `node tools/shots/tv-audit.mjs <outDir> [--players 7] [--chips] [--lab full|brief|none]`. Plays one real game and, at each TV scene, photographs the TV at five window sizes. It writes the pictures and `report.json`: overlaps, clipped text, things off the stage, the phase badge's offset, and the font sizes of name rows (so mixed sizes show up). Run it after any change to the TV, with `--players 15` for a full table. |

A checklist before calling a screen done:

1. Look at it as a picture, at the sizes it will be seen (TV from across a room, phone in a hand).
2. For anything that moves, read a contact sheet, not a still.
3. Try long and short names together.
4. Check the console's status card and the TV say the same thing.
5. Run `npm run test:unit` (layout sums, copy, CSS braces) and the matching Playwright spec.

## The Setup screen

- Setup is three steps in order, shown as tabs: Set the scene, Pick your games, House rules. A step opens once the one before it has been seen, and Create is off until all three have been (it says which step the host is on). A host who changes nothing can press through.
- Set the scene asks two things: which game (YuleDuel; Classic, with duels; Classic), then where it is played (in one room, or on a video call), and under them says how to show the shared screen for that answer: the ways with no delay, each with what to do and who it is best for, a warning off casting and mirroring, and a link to the guide.
- Set the scene also asks when: now, or another day (a date up to 30 days on). A game with a day shows a card on the console's lobby (`web/src/host/AheadCard.tsx`): the day, an invitation to copy and send, and the host's own link, which opens the console on any device and is marked as not for sharing. A guest's lobby says the day and lists what will be played. A guest who joins under a name already in the lobby is asked "Is that you?" before anything happens.
- A game made ahead has an invitation. Before a guest has a seat, the join screen shows the day and what will be played (`web/src/ui/GameList.tsx`): a plain list, a room duel's steps opening in place, the room's duels folding after six. Seated, the guest's lobby has "What we are playing". Nobody votes on games: guests found it more confusing than helpful. On the console, "The games" (`web/src/host/GamesCard.tsx`) lists the games that are in, the rest behind "Show every game"; the host ticks and saves, and nothing changes until they do.
- A classic game changes the other two steps: plain Classic has no duels, so Pick your games says so and shows nothing to tick; House rules gains a Stealing group (when a gift freezes, steals in a turn, the last swap) and drops Chips and bids and Winnings (and, for plain Classic, Duels).
- A screen leaves out what a classic game does not have: no chip count on a phone, no pot on a verdict, no Naughty Level on a gift, and for plain Classic no Party Score card and no podium (the ending lists who takes home what).
- A bonus round says so out loud (`web/src/ui/BonusBanner.tsx`): BONUS ROUND! across the whole shared screen and every phone for 4 seconds from its start (a tap puts it away; the instructions are already under it, so nobody waits), then a gold band over the game's instructions. Both say what it is for (`BONUS_FACTS`); the big words also have a cheeky line under them, another each round (`BONUS_CHEEK`).
- The console has a Bonus rounds card while the main game is on (`web/src/host/BonusCard.tsx`): one line saying how long has been played, when the game is on pace to finish and what it aims for; the length to change; and "Play a bonus round now" (any game, or one named). While a round is on it has one button, to stop it. A bonus round says what it is wherever its game is announced: a sticker over a party game's title, a kicker on a game's briefing, the badge on the shared screen and the console.
- Pick your games is the Games group, always open. House rules is three groups, closed until opened, each with a one-line summary: Duels, Chips and bids, Winnings.
- Games is organised by when a game is played, because a first-time host cannot tell a "mini-game" from a "tie" setting: what a duel can be (in the room, on your phones), then one note on what settles a tied bid.
- Games are ticked, never typed. A host's own room duel is added through a card (name, how it is won, works on a video call), not a text box.
- The games on phones are grouped by who plays (the whole table, two teams, just the two), in plain words. Each is a card: its sticker (the one the wheel shows), its name, one line, how long a go takes, "Shared screen" where it is watched there, and a switch. A card that is off is grey. "Rules" on a card opens the game's briefing lines with who plays, how long, and how it does on a video call. The duels in the room stay a tick list: there are too many for cards. They start unticked and come in lots: no props needed, with things from around the house, party tested (`tested` on an idea in `web/src/core/minigames/remote.ts`, with a `shop` link where there is one), and the host's own. A lot shows five and "More" adds the rest to the same list ("Less" takes them away); a ticked game always shows. "Tick every game" and "Clear every game" work the whole Games step. Each listed room game has a "How to play" link that opens its card (`web/src/core/minigames/roomHowTo.ts`: steps and how it is won; a test fails if a listed game has none); opening it does not tick the game.
- The games on phones are grouped by who plays (the whole table, two teams, the two duellists). Each group's heading says how many of its games are in and has All and None, so a whole kind goes in or out in one press; "All" never ticks AI Art Critic (it needs a judge).
- The video-call switch asks one more thing, how everyone sees the shared screen (one person shares it through the call, or every home opens its own), and ticks the phone games to match. Changing the answer starts again from the host's own ticks, and the summary says what it took out or kept.

## The unwrap

- On a video-call night a gift is unwrapped on every screen by one shared scene (`web/src/ui/Unwrap.tsx`): the wrapped box bobs, then the paper is off and the gift's name and photo land with paper falling. It runs on the room's clock, so every screen opens it at the same moment.
- It uses the motion kit only. The shared screen says it with one sound; the phones are quiet.
- A gift's photo is its giver's own picture, shrunk on their phone. It is drawn as an image and never as markup, and it then shows wherever that gift is on the table.
- Who gave a gift is not hinted at anywhere until the night is over.
- **To look at it:** `web/unwrap-check.html` on the dev server. Paste a product's link (or `?url=...`), see what the room server read from the page, then play the unwrap as the shared screen and a phone show it.

## The wheel, and calling a duel

- While the wheel spins it is the picture. On the shared screen it takes about four fifths of the height, on a disc of the page's ground; the red corner fills the left and the green the right, each curving in round the disc and keeping its sticker, face, name and role (`--dw` in `web/src/ui/tvstage.css` sizes the wheel, the disc and the corners' clear space). On a phone it is as wide as the card.
- A card that needs a decision says so in its headline. The phone's call-the-winner card is headed "Your call" and "Who will win?", with a bar that says what to do and a label on each corner; once the call is made it goes back to describing the duel.
- Asking for something, one way everywhere:
  - The shared screen says "on your device" (guests play on phones and tablets), with the device mark that rocks (`web/src/ui/DeviceCue.tsx`): "Bid on your device", "Who wins? Vote on your device", "Vote on your device".
  - A device that is waiting for its owner shows the yellow ask bar (`web/src/player/AskBar.tsx`): it pops in with a buzz and keeps rocking (`.mo-nudge`) until the thing is done. The duel call and the Sketch-Off vote use it; the bid panel buzzes and its title pops in the same way. On a phone an arrival is a pop, never a slam: a slam starts bigger than its box and the page scrolls sideways for a moment.
  - Gifts that change hands: the shared screen and the console show a strip, "Gifts on the move", for 15 s (`web/src/host/HandoverStrip.tsx`); in one room each person in a move gets a card on their device saying what to hand over or collect, until they tap Done (`web/src/player/HandoverCard.tsx`). Nothing waits for either. On a video call nothing can be handed over: the strip says who has what now and the devices say nothing.
  - The host's "Join as a player too" is a button in the console's top strip, and rocks while the lobby is open.
