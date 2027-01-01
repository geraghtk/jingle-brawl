# Changelog

What was built and decided, newest first. This is the only place the project's history lives: the other
docs describe the code as it is. Dates are when the work was done; "Kevin" is the owner and his calls are
marked as such. The product was renamed YuleDuel on 2026-11-23 (the repo folder is still `jingle-brawl`).

## 2026-12-31

- The shared screen says "Click for sound" while the browser keeps it quiet, where it used to say On; that click no longer also turns the sound off, and sounds missed meanwhile are dropped, not played together (Kevin's test).
- No fanfare as AI Art Critic's voice begins (Kevin); it still sounds when a player reads the review.
- With fights in person, a yield duel's wheel has the phones' games on it too (Kevin).
- A long game no longer runs the server out of memory: the console's log has its own table, so connecting a console does not read the room's whole history.

## 2026-12-29

- AI Art Critic: when the critic stops working mid-duel, both drawings are kept and the console asks for a new key, another try, or the host's pick, for three minutes. The key is checked as the duel begins, so the host hears of a dead one while the two draw. The shared screen and the phones only say the critic has stepped out.
- AI Art Critic's review can be read aloud (Kevin): a player reads it from the shared screen as before, or the host picks an ElevenLabs voice (Hale, Giles or Zara) and gives their own key. The free voice on our own hosting waits (Kevin; ROADMAP).
- The Game Lab tests the AI critic (Kevin): two artists, or one and a bot on paper, with the keys and the voice given there. A player reads the review unless the host ticks "Have an ElevenLabs key?"; Zara is Kevin's pick for the first voice, each has a "Hear it", and the voice can change on the night.
- AI Art Critic's verdict waits for its voice, 30 seconds at most, so the winner and the reading arrive together (Kevin's test with real keys).
- The console and the Game Lab say when a key given in Setup is already in, with nothing to enter (Kevin). A practice bot finishes its drawing soon after the other artist.
- A Mecha Santa race may last 3 minutes, 4 at a relaxed pace (Kevin; they were 90 seconds and 2 minutes).

## 2026-12-25

- The Toy Workshop takes the conveyor game's place and its name, Some Assembly Required (Kevin). The conveyor game is removed; it is in git before this day. A list of games ticked earlier means the new one. It has a sticker of its own (an elf hugging a robot), a place in the rules, a relaxed pace, and on a video call it needs a shared screen in each home. A team one short always has a bot, which goes by the score: with the old rule the short team won one game in seven at a quick table.
- A bot in the Misfit Lottery with no chips for any gift could set out to steal one and stand there for ever.

## 2026-12-24

- The Toy Workshop, a preview game for the Game Lab only (Kevin: yes to building it): two teams fetch, throw, build, wrap and load toys, with a thumb pad and one button. Kevin compared a felt look and a storybook one and picked felt: it has its own pictures, recorded sounds, a demonstration beside the instructions, and an ending where the full sleigh flies off. Every game's demonstration is now written many times faster. After Kevin played it, the two rooms fill the whole window, edge to edge, with the scores, clock and orders in one strip of wall; each has two benches and two orders at once, every part looks like what it is and is ticked off on the wall, the big parts' box has a label, and nobody walks on the river or is hidden by a table. The bridge is low down, by the big parts' box and the sleigh, with clear floor where it comes out. Kevin's layout: the river further left, the two benches higher and lower on one centre line with the sleigh. One elf alone now crawls with a big part, so two carry it; the instructions are one step a job, and the stations are numbered to match until a team loads its first toy. The Conveyor's play is unchanged.
- Two games renamed by Kevin: Elf Tower Wars is Elf Snowball Chaos, The Great Gift Conveyor is Some Assembly Required. Their ids and files keep the old names; both films say the new ones. Elf Snowball Chaos has a sticker of its own (an elf with a huge snowball).
- The Watch page opens with the narrated how-to-play film; the silent one of the real screens is under it.


## 2026-12-23

- The narrated how-to-play film is in the app (Kevin approved the film, and asked for the lobby button): it plays on the shared screen after Start unless Setup's switch is off, and from the lobby whenever the host likes, with the join code on it. The host can skip it, the phones say to watch the shared screen, and a film no screen can play is passed over in twelve seconds. Where the house rules are not the film's, the opening word says so.
- Quicker hands now win Elf Tower Wars about three games in four (the simulator's old finding against it is gone, and is a plain test now). The live check after a deploy looks at the film too.

## 2026-12-22

- Fights over a present are in person (Kevin): Setup starts there, with the six no-props games ticked and a "What have you got handy?" list that adds more. The phones' games settle ties and fill bonus rounds, and a game gets one bonus round at least. A room duel fought is off the list until the others have had a turn, and the shared screen shows its steps.
- AI Art Critic can be drawn on real paper (Kevin): two minutes with a pen, then each duellist photographs their page from their own phone, looks at the photo and sends it to the critic. On paper it is one of the in-person fights; Setup starts there when fights are in person.
- The Naughty Level is said in words on every screen, with what a challenge costs (guests asked what the dots meant).
- Pass the Gremlin and Reindeer Ring Toss paid nobody in a bonus round. Ring Toss now pays its top three; the Gremlin is last one standing there (Kevin). The Gremlin's hop could stay lit on the shared screen.
- Sketch-Off and AI Art Critic are heard on the shared screen: counted in, the start, time up, the winner.
- A bonus round announces itself (Kevin): BONUS ROUND! across the shared screen and every phone, then a gold band over the instructions. The long instructions (Mecha Santa, the Conveyor) fit the shared screen again, and Whack-an-Elf's "Waiting for" line is a readable size there.
- While the AI critic is judging, the screens say what it is doing and the line changes every few seconds: reviewing, contemplating, critiquing (Kevin).
- The AI critic writes to be heard (Kevin): short sentences, a pause before the punchline, no trailing dots, numbers as words. What comes back is cleaned the same way, and a long reply stops at the end of a sentence.
- Elf Tower Wars reworked after a review (Kevin: all seven suggestions, and no map on the phones). The phone is a thumb pad, three launchers, Big One and Send a bear. Characters are picked on the Ready screen and wear their team's colour. Players run on a footpath beside the road (Kevin). Toys get through earlier and more evenly. A Big One stuns, and a teammate's second one lands three times as hard. Frozen toys take extra damage. The old coins, levels and hopping are gone.
- Elf Tower Wars after Kevin played it: the footpaths are further from the road and stop short of the other team's end; defenders have a white edge and people's names are larger than bots'; bots come home for a toy that gets past; games run about two minutes, not a minute and a quarter; a bear steals two presents, not three; the instructions and the demonstration say what each launcher does and what each toy steals (Kevin).
- The shared screen's line while a gift is being named now tells the opener what to do: "Ann, type what it is on
  your device. The sooner it has a name, the sooner someone tries to take it."
- The shared screen's line under the bids was cut off when it took two lines ("...and swap if you win"), and the passes above it lost their bottom edge. The row now holds both.

## 2026-12-21

- Elf Tower Wars gives each teammate a distinct roaming character, tap-to-run movement, automatic waves and three projectile choices.

- From Kevin's party the evening before: AI Art Critic's key was gone by the time the game started (it lives in the server's memory, and the server had restarted since Setup). The open console now gives the key again when the room says it has none, and the lobby says when AI Art Critic has no key.
- The critic's review was cut off on the shared screen and left after 15 seconds. It is now set whole, at the biggest size that fits beside the two drawings, and stays until the host or a duellist presses Continue (3 minutes at most). The critic is asked for 30 words on a drawing and 60 for the verdict.
- Reindeer Ring Toss ran slowly on his TV with eight throwers. With eight throwers the scene's SVG held over two hundred separately animated pieces (snow, stars, shards, confetti), restyled and repainted every frame. They are now sums (`ui/ringtoss/fx.ts`) drawn on one canvas over the scene (Kevin: rebuild the effects layer). Measured with graphics acceleration and the CPU slowed twelve times: 18 frames a second with quarter-second hitches before, the browser's cap of 31 after; main-thread work down by about 45% at six times.
- AI Art Critic's drawings grow on the shared screen as they are drawn (Kevin: live for the room, more fun that way).
- Second list from the same party (Kevin). Nutcracker Knockout went quiet in round 2: each round numbers its events from 1 and the stage kept the first round's count (`ui/useHeard.ts`, and the same for the hit effects in `ui/robots/scene3d.ts`). A phone's controls no longer move while a game is on (the word line and Mecha Santa's "coming up" slot are a fixed height). Ring Toss phones no longer say where a miss went. The bid button says what it sends ("Confirm: bid 3", "Confirm: pass"), pulses once something is picked, and nothing looks picked before it is. The voting on games is gone (guests found it confusing); the host still changes the game list before the start. Plain errors on the shared screen put right ("1 chips", "0 gift", "min bid", "defended for free" under a challenger who lost).
- More from the second list (Kevin's calls). The loser of a duel who already holds a gift chooses which to keep, their own or the winner's old one (it used to be their own that went to the Misfit pile, with no say); left alone for 25 seconds they keep their own. Before Ready, a phone says its team and its job; practice has a gold band and frame. Mecha Santa: a colour per job, lit on the shared screen while that job is wanted (his pick over phone prompts, an easier course or auto-walking). A demonstration plays beside the instructions on the shared screen, slowed and stopped under captions (Knockout and Mecha Santa so far; he asked for every phone game). Ring Toss screens are sent only the new ring on each throw.
- The Party Score through a game (Kevin): an opening word on the shared screen when the game starts, until the host presses Continue; the standings between turns whenever a score has changed, with who climbed and who fell; the leader marked on their seat in the rail.
- The rest of the second list. Every mini-game on the runtime has a demonstration beside its instructions, each staged (Kevin asked for the five that had been left to the game's own simulated hand to be written like Knockout's): a moment to learn, held under a caption that says what just happened. The older party games (Whack-an-Elf, Sketch-Off, AI Art Critic) have none. Ring Toss's flying rings are on the canvas too, in five layers so the far snow and a long throw pass behind the reindeer, and a throw sends only itself to the screens. The shared screen explains a Reprisal, a Gambit and a gift going to the Misfit pile in a line (Kevin's picks). Three new sounds (the standings, a new leader, a Misfit). The film's caption reads "Now, let's see a few of them in action."
- A duellist's corner says what they have in the pot only when they have something in it; the Misfit auction's line names who cannot bid; the team pill on a phone is bigger. Two sound moments wait for Kevin's pick (the loser's line on a verdict, the choice of which gift to keep).

## 2026-12-20

- A screen that was between connections when its room was deleted or expired is told so when it comes back, not "no such room" (the cause of the room-deletion browser test failing now and then).

- The AI critic speaks as a famous art critic and humorist who may mock a drawing, never the person, and says why the winner won (Kevin's wording from an earlier prompt of his).

## 2026-12-19

- An invitation and a poll for a game made ahead (Kevin's design): the games on offer are shown before a guest has a seat, seated guests tag the ones they fancy, everyone sees the counts, and the host changes the games in the lobby with the poll in hand. His calls: a name when a guest first tags or adds a gift, counts for everyone and names for the host only, the poll changes nothing by itself, every game on offer unless the host takes it off.

- Party tested gains Magnetic Soccer and Balance Tower (Kevin's links; the improvised Wobbly Tower stays in the household list at his word). A room game's "You need" line no longer runs over How to play on a desktop (Kevin saw it). A game made ahead reminds the host to give AI Art Critic's key on the day (Kevin: the host "should be able to enter the API key at the start": the console's AI critic card already takes one at any time).

- A game can be set up ahead of its party (Kevin: "get a game configured in advance and... share with players ahead of time"): Setup asks when, a dated game is kept until its day and three days past it, the console gives an invitation to send and a host link that opens it on any device, a guest's lobby says the day and what will be played, and a guest back on another device asks for their seat. His calls: up to 30 days ahead, one shared link, gifts entered ahead only for games played apart, no reminders.

- The landing page on a phone and a tablet (Kevin: "a bit jacked up"): the Host button's line no longer leaves a gap under it on a phone, the Before the party band gives its words the row, the mini-games card stacks below a small laptop, and the bar between a phone and a desktop keeps to the pages so nothing wraps or runs off. Its intro also says the classic games are built in (Kevin's pick).

## 2026-12-16

- One menu on every page, the landing page's (Kevin: "the top menus are different on some screens"), and a way home from the screens without one: Setup's logo, and a small link on Try a Duel, a cup and the join screen. Setup's steps have no Next of their own (the main button is enough), and Show all works in a classic game.

- The landing page's mini-games card is headed "Just here for the games?" (Kevin's line) with two new icons, and the Host button's line is his pick, "Classic rules or full chaos: your call." Setup has one main button that is always in view: the next step, then Create (Kevin found the Next buttons below the fold, then a floating one "odd"). A Mini-game Cup's host picks one to eight rounds, and a cup needs two people: no bots (Kevin: "the cup is for multiple players").

- The local critic is no longer offered on the public site (Kevin: it "should not be available in the live site"): Setup lists it only where the server runs on somebody's own machine, and a server behind a proxy refuses it.

- Two classic games beside the full one (Kevin: "we could also support vanilla rules too right?", then "classic and classic with duels"): Setup asks which game first. Classic is open or steal with no chips, duels or scores; Classic, with duels makes a steal a duel. His calls: a thief who loses opens a new gift, only a steal that succeeds counts toward freezing a gift, Party points stay in the duels game, and the four search guides wait for this to ship.

- The homepage Mini-games card opens practice duels and a three-round Cup with phone pairing and shared standings.

- The landing page's Before the party line is Kevin's pick: "The hardest part of hosting, and it takes two minutes." Party tested has his three games with where to get the props (Kevin's links): Antler Ring Toss, Robot Rumble (fighting robots) and One-Minute Challenge (a box of challenge cards). For search (Kevin: "get my site indexed by Google, OpenAI etc"): `llms.txt`, an IndexNow key and `tools/indexnow.mjs`, and four guides to the classic games (white elephant, Yankee swap, Dirty Santa, a gift exchange on a video call) written by `tools/site/guides.py`. They were first built as landing pages pitching the game; Kevin: "the issue I have is that they are alternates to the main landing page", so they are guides that name the game in one band.

## 2026-12-15

- Setup is three steps in order: Set the scene, Pick your games, House rules (Kevin: "they shouldn't be able to create a game before going through the workflow", "'pick your games' as a separate step"). The first asks where the night is played and says how to show the shared screen for that answer (Kevin: "shouldn't the shared screen instructions be on the first step"). Create is off until all three have been seen.

- Room games in Setup start unticked and come in lots (Kevin: "no props needed", then "common household items", then "add your own"; "start with everything unchecked"): five shown, More and Less in place (Kevin: "I don't want a drop down"), a party tested lot for games Kevin has played (Antler Ring Toss so far, no shop links yet), and a "How to play" card for each of the 25 listed games, drafted for Kevin to correct.

- The landing page: "See it in action" is the fourth panel of the facts strip (Kevin, after it was tried as a pill over the hero), and a "Before the party" band under the steps sends a host to set up the shared screen (Kevin: "how to setup the game... prominently linked").

- The film was re-cut: captions typed out with a blinking caret, the scoreboard and Party points, the full list of ten games before four in action, Kevin's picks for the cheeky lines, no red and green border, 97 seconds.

- A walkthrough film on its own page, `/watch.html` (Kevin: "a 'video' that does a walkthrough", "captions only and silent"): a scripted game recorded from the real pages and cut by `tools/video/walkthrough.mjs`, linked from the landing page's bar and its closing band. The server answers `Range` requests so phones can play it.

- The landing page's hero: Try a Duel under the picture with "Find out how bad you are before anyone is watching." (Kevin's pick), "Nothing to install." back beside Host a game, the two columns level, Grandma's bubble at a tilt, and the picture changing between the bidding reveal and three games.

- Measured: a short team with its bot in Elf Tower Wars, against a full team of simulated people (Kevin: "run the fill-in bot test"). It won about a third of games at ordinary tables. Fixed at Kevin's word: a bot that keeps the people's pace now chooses as a middling adult whatever the pace, and speeds up only so far (`BOT_MATCH` in `core/bots.ts`); the short team now wins 43 to 53 in 100 at ordinary tables. The same run for Mecha Santa and the Conveyor found the bot's team winning nine games in ten (Kevin: "could you fix the bot balance for these too"): in those two games such a bot now has a person's hands (`BOT_PERSON`: a reaction before every press, fumbles, looking away), and its team wins 37 to 66 in 100 at every table. Nutcracker Knockout against the bot (Kevin: "did you also check the balance on nutcracker knockout?"; the first game in Try a Duel) was lost 19 fights in 20 by a simulated person: there the bot now also keeps the fight close by who is ahead and gives the person a little (`standing` on the game, `BOT_MATCH.close` and `give`), and a grown-up wins four in five, a child one in three. The simulator can now play the room's own bot.

- Snowboard Cross starts every phone on the slider (Kevin: "default to screen control steering"); tilt is a choice on the Steering tab and on the card.

- Elf Tower Wars on the phone: a button for each launcher in place of Switch, and the pad in five labelled groups (Kevin: "three independent buttons", laid out "by category": Move, Launcher, Big hit, Send toys, Upgrade). The simulated hand goes straight to the launcher it wants.

- Elf Tower Wars opens gently (Kevin, as a new player: "things are happening really quickly before I get familiar with the controls"): the first wave 8 s in, one soldier in each of the first two waves. A team one short always plays with its bot helper (Kevin: "let's remove 'play one short'"), after simulated short teams could not be levelled by one setting of their boost.

- The landing page's Try a Duel button sparkles once as the page settles (Kevin's idea).

- Try a Duel pairs a phone with a shared screen for nine Game Lab games against bots. Its first screen says how in four steps (Kevin: the button "should take you to a new screen that instructs how to do it"), the landing page's button is an outline beside Host a game with "Nothing to install." kept (Kevin: "I liked the old tag line"), and the privacy page lists the practice seat a phone keeps.

- The Play anywhere guide lists seven ways to show the shared screen with no delay (a big tablet, a laptop, a monitor, a smart TV's own browser, a computer on HDMI, a projector, a tablet with an HDMI adapter) and warns against casting and mirroring, which send the picture late (Kevin found it casting to his TV). The host console's card says the same.

- Nutcracker Knockout adds the guardsman and drum major, a distinct block pose and smoother haymaker contact and recovery.

## 2026-12-14

- The site's security policy lets a page read the blob: addresses it makes itself, so the riders' baked textures load on the built server and not only in `npm run dev` (found by the full browser suite before the deploy).

- Snowboard Cross adds North Star V4 outfits, baked textures and individual ride loops for all six riders, plus freckles, blinks and a winning smile for the elf.

- Snowboard Cross adds alpine lodges, padded nets, amber takeoffs, banked carving, fading tracks, landing spray and a finish camera with a live scoreboard.

## 2026-12-13

- Snowboard Cross gives all six riders distinct silhouettes, matching knockout bib numbers and separated name tags in a pack.

- Mecha Santa gets brick chimneys with brass holds, frosted ice edges, braided swings and snow walls that crack and tumble as teams hit them.

## 2026-12-12

- A shared Blender village with grounded firs visible through the rooftop gaps in Mecha Santa and behind Knockout, brass and enamel details across the games, brighter factory stations, clearer marching toys and a larger Gremlin. Ring Toss and Conveyor keep the clock clear of names and titles. Mecha Santa uses Workshop Loader with Clockwork V3 as a fallback. Codex and Claude share a model review guide.

- Mecha Santa is blockier (Kevin: "a little more blocky, like a mech"): a cube helmet that keeps his open face, a
  box coat, shoulder pads, box limbs and boots, rebuilt from a new ComfyUI reference. A robot that falls over
  against a wall or a chimney stack (Kevin: "he shows through it") now falls back off it, and never lies through
  the bricks.

## 2026-12-11

- Recorded sound across the party and the ten games (Kevin: the sounds were "pretty crap"). Every moment is named
  (`web/src/ui/sfx.ts`) and plays the take Kevin picked from Gamemaster Audio and the Sonniss GDC bundle, cut by
  an import tool and picked on the sound-check page; the synth plays until a take has loaded. The party's own
  moments sound for the first time: a player joining, the bids, the duel called, the calls, a steal, the Gambit,
  the Reprisal, the Lottery, the standings moving, and a soft tap on every button.
- No music (Kevin: "remove the music option"): each device has one switch for the sound effects instead, on the
  console's strip, the shared screen's bar and by the chips on a phone. Sound that a phone or a browser put to
  sleep (a lock, a call, a tab in the background) wakes again on the next sound, touch or return to the page
  (Kevin: "sometimes the sounds stop").
- New 3D models, each built in Blender from a ComfyUI reference: the six snowboard riders and their wardrobe
  (fuller: scarves in two colours, hats, goggles), the Nutcracker Knockout robot (its face without outlines,
  Kevin: "much better!") and Mecha Santa. The shape-built robots stay as the fallback until a model loads.
- The landing page said a right call is worth 1 point; it says half a point.

## 2026-12-10

- North Pole Snowboard Cross as a team knockout (Kevin: "like an olympic event"; the fastest loser takes a spare
  place, not a bot; teams only for now). The slope engine carries two to four riders with the two-rider race pinned
  by golden tests; bracket rules; the event inside one game; the bracket board and the call on the shared screen; a
  card for every place a rider can be on the phone; a podium on the shared ending. A game's reward lines for one
  player are now added up (a second line used to replace the first).
- Kevin's calls on it the same day: medals pay 3, 2, 1; with four on the hill a four-way split should be rare, so
  the picture splits by pack and riders near each other share a panel; six to eight riders ride two heats of three
  or four with the top two through to pair semi-finals (five races, about six and a half minutes, where pairs took
  eight to nine and a half).
- A points model (`npm run analyze:points`), asked for by Kevin, who wanted it to say whether the ways of scoring
  need rebalancing: whole games at 6, 10 and 15 players with calls and phone games on, the real knockout in it, and
  the same games re-priced under other rules. Calls are the biggest source of Party points and grow with the table;
  it recommends two rule changes, in `ECONOMICS.md` and `ROADMAP.md`. No rule was changed.
- Landing page: a band under the four steps that says the score is its own race (Kevin picked "Lose the gift, win
  the..." and the line; "party", not "night", for the copy guard), with a link to the rule page's score section.
- The shared screen's instructions card ran off the bottom at 1920x1080 (Elf Tower Wars): its width was capped in
  pixels. Found by the audit.
- Kevin wants the room to bring in points-only games when a game is running fast: in `ROADMAP.md`, not built.
- Snowboard semi-finals after two heats: each heat's winner always meets the other heat's runner-up (Kevin's pick),
  where the draw used to put the two winners together when both those pairs were team-mates. The calls table (his
  idea: a place among the best callers pays, not each call) is in the points model beside the other two options.
- Landing page and rule pages: North Pole Snowboard Cross as the tenth built-in game (Kevin's ask), and Elf Tower
  Wars' tile shows the game's snowball tower, where it showed a cottage from an earlier version.
- North Pole Snowboard Cross leaves the Game Lab (Kevin's word): a registered game Setup ticks by default, the team
  knockout from four at the table and the race of two below that, with no practice round; on the rule pages, the
  quick reference and the Play anywhere guide.
- The points model re-run with Snowboard Cross on the wheel: the recommendation became half a point a call (a
  quarter at 13 or more), one change. Kevin took it: a right call now pays half a Party point, a quarter at a table
  of 13 or more (`callWorth`, a player's `callPoints`; a room's calls from before stay a point each). Calls fall to
  16, 22 and 18% of points at 6, 10 and 15 players, and the points meet the target.

## 2026-12-08

- North Pole Snowboard Cross, a prototype in the Game Lab (Kevin's idea: the first event of a four-event winter
  games for two teams): a slope engine, courses generated from a seed, a three.js stage with a split picture, tilt
  steering with a slider fallback, a Jump graded by timing, riders chosen on the phone.

- Setup: the four presets are gone. Each kind of game on phones (the whole table, two teams, the two duellists)
  has its own count and All / None instead.

## 2026-12-07

- Setup: the games on phones are picture cards (sticker, one line, how long, a switch, a rules sheet), and four
  presets sit above the groups. Kevin picked the names (House special, Kids and grandparents, In a hurry, Anything
  goes), a tick list for the room duels, and presets that reach games, pace and practice.

## 2026-12-06

- Landing page: Kevin dropped "Game on, no gifts needed" from the facts strip for now; three facts again.
- Kevin, after playing the new Conveyor: no vote for the funniest toy, keep the parade; "why do we have a timer if
  we have a first to eight?"; the same for Elf Tower Wars ("wait until all the toys from one tree are stolen"). The
  Conveyor's vote and its Party point are gone and the parade shows the creatures one at a time with who built
  them. Both round clocks are gone; each game keeps a long stop minutes away for a game nobody is finishing. The
  simulator said a family table never reached eight in a third of games once the clock went, because the belts sped
  up with time: so a belt now eases off for every toy its team loses and speeds up as it delivers (his idea, to slow
  it back down for a team not finishing toys), and every simulated table reaches eight. Elf Tower Wars ends by
  itself in about 100 seconds, and without the bell uneven teams (2 v 3, 3 v 4) come out fair; two trees emptied in
  the same moment left 12 beginner games in 100 to the host, so a last tie-break (whose elves hit the toys harder)
  was added. Landing page: on a phone the tagline is in the white bar under the logo (his idea).
- Why the simulator's first seats won: Knockout's was the simulator's own doing (seat one pressed first in every
  step, so it was always the one seen coming); which end presses first is now tossed each step and Knockout is even. The Conveyor's is the
  game's: a dead heat at the quota went to team A. Kevin's ruling: fewer rejects wins it; level on those, overtime.
  The first captain's team now wins 51 in 100.
- Bots play as the people in their game do (Kevin: "they should really play as an average player compared to other
  players"): the room counts each press it takes, and a short team's bot, a stand-in for a dropped phone and a
  practice bot set themselves by their count against the people's average; in Whack-an-Elf a bot scores about the
  people's average. The Game Lab's slider still fixes the practice bots' level once the host moves it.
- Kevin's list after playing the site. Landing page: his wording for the turns, the wrapped gifts, grandma, the
  code, and a "Game rules" button; the video-call guide said four-character codes (they are six). Whack-an-Elf:
  the Grump was lost among the green elves, so the one who pops up is his brown cousin (Kevin's idea). Deletion,
  after he asked whether it is real: it is, and now a screen open on a room deleted for its age is told, old
  contact messages go without waiting for a new one, and deleted rows are scrubbed from the file.
- The new Elf Tower Wars replaces the old one (Kevin: "should replace the existing one now"; delete both the old game
  and the two-paths prototype): the one-field village game is `elf_tower_wars`, holds 8, best of three at a bigger
  table. Gone: the workshops game, its lanes engine, art, simulators and tests. New: sound on the shared screen, the
  ending says which elves won, "Red elves" and "Green elves" on the phone, a relaxed pace. The prototype switch
  stays with no game behind it.
- The Great Gift Conveyor rebuilt from the proposals (Kevin: "let's do all suggestions"): four toy kinds (bear,
  robot, train, car) on four stations, three kinds' pieces to choose from; a wrong piece makes a named creature
  instead of a reject; a boss toy every sixth, worth two; the stations come in mixed order as the belt speeds up.
  After the bell every device votes on the funniest build for 10 seconds, and each player who built it gets a
  Party point (his call). The piece a toy wants shows only on the shared screen (his idea, against "too easy"):
  the device has the pieces, not the answer.
- The Conveyor's toys are pictures (Kevin: the drawn ones were "pretty rudimentary"): a bear, a robot, a train and a
  car from the local art model, each cut into its four pieces on one skeleton so creatures still line up, and a
  raccoon. Pieces renamed to match the pictures: robot chest and arms, train plough. The train is seen head-on
  with pistons at its sides (Kevin: side-on wheels on a train facing forward looked "weird").
- The Conveyor's factory redrawn after looking at how other assembly-line games stage theirs (Kevin: "as if a game
  designer created this"): toys about half as big again, slim signs on a rail, a pale workshop wall, a belt with
  depth, picture tools, hopper, checker, sleigh and bin, the station in reach lit, tags over the machines so they
  are never clipped, and a phone whose pieces fill the screen.
- A short team gets its bot by default (Kevin: "short team getting a bot should be the default - they can toggle if
  wanted"): it is there from the start, with or without the instructions, and the captain can play one short
  instead, or have it back, until the count starts. Nobody is held up by the choice.
- The older simulators (the Gremlin, Mecha Santa, Elf Tower Wars and its toy study) run on `arena-sim.ts`: each
  keeps its own measures and report, the game loop is in one place (`watch`, and a `choose` that can press what was
  not offered). Their numbers moved, as the hands are now the shared simulated person.

## 2026-12-05

- Guests' feedback (Kevin brought it): the shared screen says when to pick up a device ("Who wins? Vote on your
  device", and "device" wherever it said "phone", his call: guests use tablets too); the vote on a device lands with
  a slam and a buzz and keeps rocking until it is cast; gifts that change hands are said on the shared screen and the
  console, and in one room each person in the swap is told on their device until they tap Done; the host's "Join as
  a player too" is a button that rocks in the lobby.
- Elf Tower Wars, one field (Kevin played it): toys that meet bump for a moment and step round each other instead of
  fighting to the end in the middle; the street is a third wider; snowballs, cannonballs, frost and the Big One are
  redrawn; a toy passes in front of or behind an elf's face by where it is in the picture; nothing shows over the
  win card.
- Elf Tower Wars maps (Kevin: a baked set first, the same street for both teams, forks in the first version): the
  rules walk a forking street (each toy takes a branch by chance; a tower beside a branch reaches only that one),
  eight maps with a fork in either half are baked and a game picks one of the nine from its seed. The village round
  each street is laid out by the composer. The streets themselves are four layouts and their twins, not generated.
- Elf Tower Wars after Kevin played the maps: toys still bunched in the middle (each bumped every toy it met), so a
  toy bumps once and then keeps right past the rest; the rule that gave a present for getting further down the
  street is off (he asked what it was: with toys passing each other, presents are taken at the trees), and with it
  the dashed ring; a smaller team gets its whole boost again; a toy that reaches a tree is seen stealing a present
  (he asked for it). Level is gold stars on the tower's foot, not dots under the face (his pick).
- A simulator for every mini-game (Kevin: "world class"): `arena-sim.ts` plays any game in any mode through the
  room's own code with simulated people (reaction, fumbles, looking away, skill, a dropped phone; named tables),
  `npm run test:balance` holds what the numbers must stay within for every game, `npm run analyze:game` prints
  them. Elf Tower Wars has its own bands and a pinned table of what stops what. It found imbalances straight away
  (the Conveyor's first captain, Knockout's first duelist, quicker tower teams losing): in the roadmap.

## 2026-12-04

- Elf Tower Wars, one field (Kevin chose it over two paths): a rule that always gives a winner (each wave, the team
  whose toys get further down the street takes a present), and the field drawn as Santa's village: a painted map with
  a winding street, towers that show their elf's launcher, wind-up soldiers, mice and bears in red and green. The pad
  says Hop back and Hop forward there. Still behind `previewGames`.
- Live on Fly.io (`main` at `046cac5`, one machine in Dallas); the domain's records point at it.
- A game can be played at any hour (Kevin): "night", "tonight" and "evening" are gone from the pages, the rules
  and the app's own words (the occasion is "the party", one sitting "a game"); `copy.test.ts` keeps them out.
  The landing page says "Real gifts. Real grudges.", "The host plays too", "pick an avatar" and "How a YuleDuel plays".
- Site spacing, measured (`tools/shots/site-rhythm.mjs`): the landing page's facts strip has the same space above
  and below; the quick card has one gap inside a card, its last card no longer touches the ones above, and its
  cards are ordered so the three columns end level.
- The wheel on the shared screen is about four fifths of the picture's height, with the red and green corners
  full height either side, curving in round it (Kevin). The host's prompt no longer shows in the stakes row there.
- The Grump is green (Kevin): the Gambit icon shows him making off with a gift, and the design rule and the art
  prompts say lime green, top hat, scarf. The Party MVP has a golden goat in sunglasses (Kevin). The icon style
  prompt no longer calls a picture a sticker (Kevin: no sticker outlines from the model); the even white rim is
  still added by `tools/art/normalize.py`. New icons for room games: antlers, blocks, puzzle, cups.
- The small logo has no tag at all (Kevin: the empty tag looked odd): `tools/art/no_tag.py` replaces the
  blank-tag script, and the tab icons are remade from it. On the landing page the tagline sits closer to the
  logo, the sections sit closer together, the quotes' aside is gold, and the two "Settle it your way" cards have
  a border as solid as their shadow.
- Found by search (Kevin): a sitemap and its line in `robots.txt`, one canonical address and a whole-address
  preview picture on every public page, `www.` sent to the main address (`JB_CANONICAL_HOST`), the words people
  search for (white elephant, Yankee swap, Dirty Santa) in the landing page's description, and structured data
  there (`web/src/site/seo.test.ts`). The landing hero says "White elephant, with teeth. Grandma's in. So are her
  dentures."; the join screen and Setup no longer write the name under a logo that already says it.
- The landing page's first screen (Kevin, after many rounds): under the headline, "White Elephant, now with extra
  bite."; then "The party game that puts the taking into the season of giving. Bids are secret, duels are public,
  and revenge is free."; then grandma, with her denture grin, saying "Grandma's in. So are her dentures." in a
  speech bubble before the button. On a phone the second tagline is gone. Step 2's gift is a pair of light-up llama
  slippers and its Contested badge is black; step 3 is drawn like the shared screen, with the big wheel. The
  heading is "How a YuleDuel plays". A step's picture fills in as soon as any of it is on screen (on a tall
  screen the next card showed as an empty frame).
- Two prototypes of a rebuilt Elf Tower Wars (`tower_race`, `tower_clash`) behind `previewGames`
  (`JB_PREVIEW_GAMES=1`): Game Lab only, never a duel (`docs/games/towers-prototype.md`).
- Ideas for games in the room by type, with what each needs (Kevin: ring toss on antlers, a speed block tower, a
  puzzle race): `ROOM_IDEAS` in `web/src/core/minigames/remote.ts`, a picker in Setup, a card on the rules page.

## 2026-12-02

- The rule pages' type is one scale (tokens in `web/public/pages.css`: four sizes of running text, two of card
  headings, where there were about a dozen near-duplicates); the quick card reads at body size on a screen and
  packs its cards in columns. The console's Rules button lost its underline.
- Room codes are six characters (`web/src/core/roomcode.ts`), and wrong codes are limited per address on the lobby,
  join and socket routes (`miss` in `server/src/node/limits.ts`).
- The door (`web/src/core/door.ts`): once the night has started a new name waits until the host lets them in or
  turns them away; Setup's "Ask me before anyone joins" does the same in the lobby. The host can remove a player
  in the lobby and between turns (`removePlayer`).
- Bots are for the Game Lab: they leave when the night starts, unless the server keeps them (`JB_FULL_BOTS=1`,
  `fullBots`). The host sets how well they play (`botSkill`, a slider in the Game Lab); Ring Toss bots no longer
  hit every throw.
- A team one short: the smaller team's captain chooses, while the instructions are up, between a bot helper and
  playing one short (`arenaFill` in `web/src/core/minigames/runtime.ts`). The bot is in that game only, never a
  player at the table, and never plays above the middle level (`FILL_IN_SKILL`).

## 2026-11-30

- The under-16 tick is about one rule (an under-16 duellist picks the duel), not about who may host: the join
  screen's note, the terms and the privacy page no longer say a grown-up has to host. `fly.toml` for Fly.io.
- A contact page (`web/contact.html`, `web/src/site/contact.ts`): a feedback form and one address, linked from every
  footer, the terms and the privacy page. Messages go to the room server (`POST /api/feedback`: checked, rate
  limited, kept six months in the store, never logged) and are read with `JB_FEEDBACK_TOKEN`.

## 2026-11-29

- The landing page, from a spacing and type review (Kevin asked for one): running text on four sizes and headings
  on one ratio (tokens in `web/public/site.css`; the headline and the section headings were the same size at 1024
  wide), the hero paragraph at the top body size, three corner radii, game tile names at 14 px two across on a
  phone, footer links 44 px tall (`pages.css`, so every static page), and the one-time notice as a slim bar on
  this page.
- The console shows no game (Kevin: with a shared screen, the host screen is for host duties). The full-screen frame,
  the game stages, the duel window, the wheel, the verdict show, the unwrap and the finale's show are the shared
  screen's only. The console's turn panel has a status card (`web/src/host/NowPlaying.tsx`) and every host button,
  including the three that lived inside a stage (start without waiting, spin for them, close voting) and the
  winner buttons; after a duel it says who won in a line. `PartyPanel.tsx` and the console branches of the shared
  briefing, ending and unwrap are removed. Tests that watched the show on the host page watch the shared screen.
- The link reader gives up after 6 s on a shop that takes the connection and says nothing.
- The landing page, a further sweep with Kevin: the top bar is white in both states, with the tagline beside the
  logo while it is tall and a larger mark and wordmark once scrolled; "How the night works" on its own white band,
  each step's number on a dashed spine between picture and text, step 4 as three short lines ending "becomes the
  G.O.A.T."; one top-and-bottom gap for every band; the who-plays tags off the game tiles; a section for playing
  in one room or on a video call ("Same sofa, or six time zones") in place of the strip under "What you need";
  the copy tightened and the handwritten notes thinned. New stickers: Grump's Gambit (his words: "needs work"),
  the phone and tablet ("looks like a bandaid"), and a huddle of guests for "Your people".
- A big table takes turns (Kevin: "we need games to have max participants"; his choices: fair rotation, and the
  rest watch and back a side). Each game the table plays holds 8 or 10; the duellists always play, the other
  places go to whoever has sat out the most, people before bots; the roster is fixed when the duel's game is
  known, the phones of those sitting out say so, and they may stake a chip where bets are on. The same for a party
  game that settles a tied bid. The landing page no longer says a room holds 50.
- The limits, thought through with Kevin: Whack-an-Elf and Ring Toss take the whole table (nobody waits on anybody),
  Sketch-Off 15 (his number), Mecha Santa and the Conveyor 8 (four jobs a team). His idea for those two: at a
  bigger table the duel is best of three with a new crew each round, first to two.
- "AI Draw Off" is now "AI Art Critic" everywhere it is read (Kevin). File and code names keep `draw_off`.
- The AI critic's key is checked where it is typed (Kevin: "when entering the API key, it should be checked that
  it's valid"): Setup asks the provider through `POST /api/critic-check`, says accepted or refused under the field,
  and does not create a game with a refused key.
- A crowd on the shared screen, photographed at 24 and 30: the ready roster shrinks above 12 players, and
  Whack-an-Elf's live race shows eight rows (the leaders and the duelists) and counts the rest.
- Setup reworked after Kevin's review ("it's not clear what/when games are being selected for"): one Games
  group (room duels ticked from a list, your own added through a card with how it is won; phone games grouped
  by who plays), no Mini-games or Ties groups. A tied bid is settled by one of the ticked phone games that
  fits the number tied (his rule: a two-captain game only for a tie of two); every game but AI Art Critic is
  ticked to begin with.
- A video-call night (Kevin: "presents will need to be input by each player before hand"): with the video-call
  switch on, each player enters their gift on their phone in the lobby (a name and a photo), nobody else sees
  it, everyone is dealt somebody else's to open, and a drawn gift is unwrapped on every screen with nothing to
  type. Givers are told only at the end ("send it to"). His choices: name and photo first, the shop link later.
- A gift filled in from a shop's link (Kevin: "could we use Metascraper to get the prize image and
  description?", then "build the metascraper link reader now"): a player pastes a link in the lobby, the room
  server fetches the page behind a guard (`server/src/link/fetch.ts`) and reads it with Metascraper, and the
  name, a line about it and the picture come back for the player to check. Gifts gained an optional line
  about them, shown at the unwrap.
- The video-call switch asks how everyone sees the shared screen (Kevin): through one person's shared screen,
  or on a screen in every home. The games played by watching it are unticked for the first and kept for the
  second.
- The wheel takes most of the shared screen while it spins (Kevin): the two corners become a strip above it; it
  is wider on the phones too. The phone's call-the-winner card asks outright ("Your call. Who will win?", a
  "Pick the winner" bar, "Tap to pick" on each corner): he found it non obvious that he should pick. A new
  eye sticker (a pair of googly eyes): he did not like the single eye.
- The Crystal Ball award has a crystal ball sticker of its own (Kevin), and the party sticker (Life of the
  Party, "The games" on the rules pages) is a bold party hat and blower in place of the thin popper.
- Kevin tried the link reader on real shops through a new dev page, `web/unwrap-check.html` (paste a link, see
  what was read, play the unwrap). Amazon's page was over the size limit: a big page is now read up to 6 MB and
  what was read is used. Best Buy takes the connection and never answers an automated reader: the reader gives
  up after 6 s ("That shop did not answer"). Long titles are cut at a word; the description drops the title it
  repeats. The phone's gift card was wider than its border and its link box a dot (I had not looked at the
  photograph): fixed, with a layout check in the browser test. The link button reads "Go" (Kevin).
- The obsolete "Bots & auto-pilot" card is gone from the Admin tab (Kevin: old features should just be removed).
  The party hat sticker was redrawn again (a wide striped hat with a brim).
- A gift's photo broke the reveal and the contested card (Kevin): it was drawn at the size of its file. It now
  has a fixed place and size everywhere (shown whole, never cropped), the reveal fits the stage with a two-line
  name and note, and the browser test uses big wide and tall photos and checks nothing leaves the card or stage.

## 2026-11-28

- AI Draw Off's critic can be Claude (Anthropic), or OpenRouter, Groq, Together AI or Mistral AI through one
  OpenAI-compatible adapter, beside OpenAI, Gemini and the local critic; a self-hoster can add one OpenAI-compatible
  address from the environment (`JB_CRITIC_COMPAT_*`), never from the site. One list of names in
  `web/src/core/critics.ts`, fixed https addresses in `server/src/critic/providers.ts`; the consent step, Setup's
  sentence and the rule, privacy and terms pages name the company chosen.
- Everything to date merged into `main` and the review branch deleted (Kevin).
- Hygiene pass, at Kevin's request ("docs should be the current state"): `CLAUDE.md` cut to a short working
  guide; `docs/ARCHITECTURE.md`, `docs/MINIGAMES.md`, `docs/DESIGN.md` and a page per game under `docs/games/`
  written from the code; `ROADMAP.md` reduced to open work; this changelog made the one home for history.
  Deleted: the Firebase-era code review and audits, the 2025 Python simulator with its specs and configs, the
  stale agent definitions, unused images, the unused `workflow.ts` engine. `web/src/ui/docs.test.ts` fails when a
  doc names a missing file, uses a retired name or carries a date.
- The rules rewritten for the app only (Kevin: no physical-chip play) and the rule pages redesigned on the app's
  tokens: every setting, every game, the pool betting rule, bots, the Game Lab, an FAQ. Corrected against the
  code: the loser's own gift goes to the Misfits; a two-way tie after a yield is a direct duel.
  `web/src/ui/rulesPages.test.ts` ties the pages to the settings, the how-to-play lines and the cost formula.
- A public site: a landing page at `/`, `/join`, terms, a styled 404, robots.txt, link previews, a real icon set,
  an app manifest, compressed responses, and the fonts served from our own server (Google Fonts removed from the
  pages and the CSP).
- Sound: the 14 existing cues rebuilt as layered phrases (Kevin: "some of the sounds are rudimentary"; his
  choice: richer synthesis, not samples), with stereo, a larger room, small variation per play and a voice cap.
  Mecha Santa and Tower Wars made their start sound when the instructions appeared instead of at the start:
  fixed. An audition page (`web/sound-check.html`) plays old against new.
- The duel wheel rebuilt (Kevin: "more polished and match the theming"; "accommodate a different number of
  games"): slices and labels drawn for any count from 1 to 16, a generated rim, centre cap and pointer, motion
  from the room's clock, a held landing (it used to vanish as it stopped), labels upright at rest, a pill naming
  the slice under the pointer, peg clicks and a landing sting, a sticker for each room duel.
- "The shared screen" replaces "the TV" in everything players and hosts read (Kevin: it is often a laptop or a
  tablet); the code keeps `tv`. A guard in `copy.test.ts`. The stage is checked at 1024x768.
- Consent and privacy (Kevin: "prompt the user for any consent needed"; his choice: consent where needed plus a
  notice): a one-time "no cookies, no tracking" notice; each duellist is asked before AI Draw Off sends a drawing
  to an AI company and may decline; names are never sent; the host can delete the room at once; the privacy and
  terms pages match the code; `compliance.test.ts` fails on a cookie, a third-party request or unlisted storage.
- Rotating lines (Kevin: "a large set of fun quips"): about 1,300 lines in pools for the mascots, Overheard, and
  the phone's and shared screen's fixed lines, picked so every screen in a room shows the same one and no pool
  repeats until used up; more bot names, bot gifts and drawing prompts. The phone's verdict no longer promises a
  Reprisal that cannot follow.
- Play anywhere (Kevin: "instructions about zoom etc"): a guide to putting the shared screen up and playing across
  homes, a "We're playing on a video call" switch in Setup, a rating of each game for play apart, copyable links,
  and a large-code lobby (`?big=1`) for screens seen through a call.
- The landing page redesigned over four rounds with Kevin: the tagline back, body text at regular weight with
  tighter leading, "How a night works" built from the game's own pieces (his word for the first illustrations:
  "too cutesy"), one logo at the top, "Settle it your way" giving bring-your-own room games equal billing with the
  nine on the phones, "family and friends", "phone or tablet", one spacing scale.
- Art sweep (Kevin: "some avatars have a sticker looking outline on one side"): the cause was the image model's
  own offset border surviving the cut; every avatar and icon now gets one even white rim made by
  `tools/art/normalize.py`, game art has none, `tools/art/audit.py --check` holds it. New stickers: the room
  duels, a plain phone, four games; the Reprisal reindeer redrawn friendlier and the gingerbread avatar redrawn
  (both at his request).
- Later the same day, from Kevin looking at the landing page: the top bar is tall and clear with the full logo
  at the top of the page and draws down to the slim bar with the wordmark on scroll (the hero no longer carries
  the logo); sections sit closer together; the game cards' pictures (`web/public/site/game-*.webp`) lost the image
  model's leftover border ("the nutcracker" still showed it) and `audit.py --check` now covers them; the Reprisal
  reindeer redrawn again, stern with a headband ("too happy looking: it's doing a reprisal"); a screen sticker
  replaces the eye wherever it stood for the shared screen, and a phone-with-tablet sticker replaces the phone with
  the red button.
- And a flow review of the landing page at his request: the headline is "Unwrap. Bid. Duel." over the tagline;
  "Settle it your way" is two matching cards of sticker tiles ("In the room: bring your own" and "On your devices:
  nine built in", each of the nine a link to its rules with who plays), so the sideways rail of game cards and the
  screenshots in the cards are gone; step 4 of "How a night works" is three labelled cards in order (Grump's
  Gambit, Reindeer Reprisal, Party MVP) where it was three loose stickers; the strip under the hero says what makes
  it easy and no longer repeats "What you need", which lost the two notes said elsewhere on the page.

## 2026-11-27

- The room moves the turn on, not the host (Kevin: "starting a duel should be triggered by player
  readiness"). The room reveals the bids a moment after the last is in, starts a duel when both duellists
  press Ready on their phones (bots always ready, dropped phones not waited for), spins the wheel and
  starts an in-app duel game itself, begins the Misfit Lottery, and ends the night when everyone has a gift.
- `settings.autoDraw` (on by default; Setup's "Each turn"): the room draws the next name into phase
  `naming`, and the drawn player types the gift on their phone (the host can still name it for them).
- The host's tab dot now lights only for what is still the host's: Start, a room duel's winner, the Draw
  Off. The console's buttons stay as overrides.
- The small logo is a blank-tag version (`web/public/ydmark.png`, made by `tools/art/blank_tag.py`) beside
  the word; the full logo stays big on Setup and the join screen.
- Refactor sweep: a review listed 19 things that repeated, and they moved into shared modules (turn
  facts, the reveal, names, labels, the gift box, QR and join link, the arena HUD, team colours, the 3D
  stage hook, the phone-card pieces, the e2e journeys).
- Bugs the sweep surfaced, each fixed with a test: a hook after an early return (Knockout's phone, the TV
  rail), the console's Draw Off clock off the room's time, the host's steal override listing a departed
  owner's gift, the words-screens calling every phone game the Gremlin, a duplicate Skip Phase button, a
  night that could never end (every gift open, no Misfit left), and a lost CSS brace that blanked three
  games' styles. The simulators now take the room's path through the Misfit Lottery.
- Guard tests added for whole classes of mistakes: `hookOrder`, `serverClock`, `cssBraces`.

## 2026-11-24

- The core game's Draw button: on the host's phone the screen after Start said "Ready to draw!" with the
  button far down the page. The turn panel now carries it (and "Start the Endgame"); a browser test checks
  it is on screen at phone width.
- Bots play the real game (Kevin: a full game with himself and bots). They stay at Start (one real person
  and two seats make a table), bid, choose and call duels after a few seconds' thought (`core/botplay.ts`),
  play the app's duel games, and a duel a bot cannot play in the room is a coin toss the room makes.
- Tower Wars, reviewed against the genre and glitch-hunted from a whole battle captured at 400 ms: the
  field jumped whenever the top bar changed height (now a fixed height), a hit workshop burnt out to white,
  smoke hung beside the gate, and the middle lane's gate is gone (toys step out of the workshop's side).
- "Impossible to kill a tank": a snowball and the avalanche now take a share of what the toy set out with,
  and a snowball goes at the biggest toy in reach, so stopping a tank is a team shout of a path. Aiming chips
  on the phone were built and removed the same day (they pulled eyes off the TV, Kevin's first complaint).
- The toy study (`web/src/sim/towers-toys.ts`, `towers-toys-report.ts`): Kevin was right that tanks always
  got through (69% arrived against 5% of soldiers and 3% of mice). Adopted after sweeping about 110
  settings: snow and cannon 6 a second, tank 26 health (later 32 with the smarter bot, workshop 16), mice 3
  energy. The all-round simulated bot now reads the queue, defends the lane a tank is on and keeps snowballs
  back.
- Knockout: a haymaker's wind-up is a show (the arm goes round, the glove swells, the key races), since it
  is the only warning the other player gets.
- The count before a mini-game gets a plain card of its own instead of standing over the instructions.
- The TV audit (`tools/shots/tv-audit.mjs`): one real game through every TV scene at five window sizes
  with a measured report. Fixed: the mascot's bubble lying on the phase badge and headline (it has its own
  strip above the rail now), rows of names in mixed sizes (`fitRow`), the duel not filling the window,
  a squeezed gift card. `e2e/tv-view.spec.js` checks 1366x650 too.

## 2026-11-23

- The ten-item polish pass, built by six agents in parallel after a three-reviewer sweep of every game and
  the main flow, judged in motion:
  1. The TV's main game is its own fixed 16:9 stage that never scrolls (`host/TvStage.tsx`,
     `TvScenes.tsx`, `ui/tvstage.css`): a scene per phase and a rail of players.
  2. One announcement per result: the ceremony carries what the duel was for (`core/stakes.ts`) and the
     verdict stands down. Flying chips from the prize line to the winner came back (Kevin: "I kinda liked
     the flying coins").
  3. Long names: type fits the name (`ui/FittedName.tsx`); names are at most 24 letters.
  4. No native prompt, confirm or alert anywhere: the app's own dialogs.
  5. Setup is five closed groups with a summary line each and Create always in reach.
  6. The rule pages share one stylesheet in the app's look; the old Google Docs export was deleted.
  7. Mascots speak in a slot per screen; a line about a past turn is dropped.
  8. Phones show the revealed bids; a reloaded phone goes straight back into the game.
  9. Every runtime mini-game is full-bleed on the phone in one frame; the party games end on the same
     ceremony card.
  10. Per game fixes (the Gremlin's DUEL sash and pass trail, one Ring Toss call-out at a time, the
     Conveyor's two stations at 320 px, team-coloured mice, a gate on every Tower Wars lane).
- The name (Kevin: "the app name should be YuleDuel"): one word everywhere a player looks, enforced by
  `ui/copy.test.ts`; the logo's tag re-lettered; "Scan, join, duel." and "Let the duels begin".
- The polish plan built: a shared motion kit (`ui/motion.css`, `ui/motion.tsx`), one opening and one results
  ceremony for all runtime games, phones kept awake in a mini-game (Wake Lock, https or localhost only),
  per-game animation, the finale (MVP, podium, awards, a picture to share), Play again with the same
  people, a relaxed pace, an error boundary on every page, original music loops (TV on by default, console
  off), a practice round the first time a game comes up in a night, and the room playing a dropped
  teammate's part in a team game.
- Mecha Santa (Kevin's play-test): a robot left behind walked off the TV (the picture now splits in two); a
  new course every race with climbs, rope swings and ice, the TV and phones saying what is coming but never
  when. He then found a robot sinking through a stack it vaulted, a rope let-go snapping back, a climb that
  looked like walking, and the old winner card under the new one: all fixed, and motion is now judged from
  burst captures (`tools/shots/burst.mjs`, `sheet.py`), not stills.
- Tower Wars became rounds of plan, then watch (Kevin: "the pacing is a bit too fast, like I'm always
  looking at my phone screen"; his choice after Clash Royale's card pace and Legion TD's build and battle
  phases), with six cards and three reactions. A march lasts until the last toy is home or down; the battle
  goes on until a workshop falls (eight rounds at most). A health bar follows what a toy set out with.
- A replay of Mecha Santa did not match the course on the TV: a game's TV stage is now keyed by its
  instance, because a 3D scene builds its course once.
- Knockout (Kevin: a round went by too quickly): 3 blows a part, a health bar per robot, a quiet arena at
  dusk. His reaction to the first, brighter arena: "a bit too busy", so it was toned down the same hour.
  The pads follow the robot's side of the ring and the robots change sides every round.

## 2026-11-22

- Tower Wars redrawn with Flux art (toys, towers, workshops, scenery, a snowy field) and Mecha Santa rebuilt
  as a riveted clockwork robot, for one consistent look across the games (sticker avatars, flat Flux cartoon,
  toon 3D on one palette).
- Instructions and a Ready button before every mini-game (Kevin: "some games have instructions, but others
  don't... it might also be good for everyone to hit a button when they're ready as opposed to a
  countdown"), then a 3, 2, 1 once everyone has confirmed. Bots are always ready, a dropped phone is not
  waited for, the host can start without waiting; `settings.readyCheck` switches it off.
- Tower Wars after Kevin played it as the builder ("it wasn't that fun just waiting"): the three jobs went;
  every player has the same hand of cards. Free spending made an all-out rush win, so each workshop throws
  its own snowballs at toys that get close and toys toughen faster. A third toy (wind-up mice) and real
  counters (cannon against a crowd, snow tower against one toy, a teddy tank shrugs off a cannon), towers
  that level up, and an avalanche that needs two teammates on one path.
- Mecha Santa after Kevin played it ("boring to play as you tell me when I need to press a button"): the
  phone is plain pads that never light up or say when; every press does something, a wrong one trips,
  bonks or lurches the robot; shared jobs no longer take turns.
- A polish plan from a look at similar games (Gartic Phone, Kahoot, AirConsole, Clash Royale), proposed
  here and built the next day. Deliberately not copied: accounts or sign-up (the commonest complaint about
  gift-exchange apps), motion or camera controls (they shut out older phones).

## 2026-11-18

- Kevin tested and asked for three things. The Game Lab now lists Whack-an-Elf and Sketch-Off. Practice
  bots (`core/bots.ts`): the host adds them in the lab's picker and the room server plays them through each
  game's own `offers()`, so any game runs with one person or none. The Conveyor's host screen ("pretty
  rudimentary") became a factory line.
- Pass the Gremlin's TV screen became a table: everyone seated round it, the Gremlin hopping to the holder.
  With the whole table playing along a caught bystander is out and the rest play on with a shorter fuse;
  after two are out the duelists finish in sudden death. A bystander never caught earns 1 Party point
  (Kevin fixed the first 0 / 1 / 2 split the same day: a bystander nearly always earned 2, twice what a
  duelist gets for fighting). Ring Toss: everyone but the duelists earns 3 / 2 / 1 by their own score.
- Ring Toss fixes: the grey smudge under the reindeer was a flight shadow (a ring has one only near the
  ground), "a ring shows up below the antler" was a stack counting every earlier ringer, and the trail is two
  faint copies ("too busy").
- Two new team games at Kevin's request, from the spec in `agents/` (`yule_duel_priority_games_4_to_9_spec.md`:
  Mecha Santa is its number 6, Elf Tower Wars its number 9; Pie Face, Sleigh Kart, QR Lineup and Claim the
  Chimneys are not built). Mecha Santa Mayhem (3D toon robots; teams of 2 to 5 win about evenly after two
  fixes: small teams stride further) and Elf Tower Wars (the armies march past each other, his choice).
- Platform first: a finished game's ending stays up before the duel takes over (`RESULT_HOLD_MS`), jobs on a
  team are a shared engine (`engines/roles.ts`), and Setup says what a game needs (the TV, four players).
- New sounds: synthesized instruments through a small reverb, no bare square or sawtooth beeps.

## 2026-11-16

- Kevin played Nutcracker Knockout and liked it ("cool", "good to go"). His asks, built: rounds were over
  too soon (a part takes more than one blow), a dodge replaced the timed parry (one timed defence is enough
  for a phone you are not looking at), left and right became a quick jab and a slow haymaker that smashes a
  block, a slow-motion knockout with the camera on the head, tin sounds. Not wanted yet (his call): anything
  for the other players during a fight.
- The Great Gift Conveyor rebuilt as a real belt (Kevin's design; it replaced the phone-to-phone line): each
  team has a conveyor of unfinished toys rolling past one station per piece. His call on speed: no captain's
  lever; each belt speeds up with its own team's deliveries, and (added, to confirm with him) both creep up as
  the round goes on.
- Paused mini-games really stand still (`shiftTime`).
- Whack-an-Elf polished after a review he asked for: the TV's live bars never filled (fixed), full screen on
  the TV and console with a live race, the phone's board fills the screen with sound, vibration and a
  3, 2, 1, a roll (three hits in a row), and new flat 2D pop-ups from Flux replacing the Blender ones.
- The Grump: the villain was renamed everywhere (Kevin's choice, a trademark concern); never reintroduce
  the old name or another owned character.
- Betting follow-ups: the phone only says a call stakes a chip when bets really are open on that duel; browser
  tests for the pool and for a small table (a free vote).

## 2026-11-13

- Security review, plan approved. Fixed: the intent path can no longer write outside a player's own keys
  (`core/tx.ts` `own()`, the unsafe-path guard, the `ID` regex), settings are sanitized and bounded
  (`sanitizeSettings`, `LIMITS`), a malformed path cannot stop the server, the debug API is gated, failed
  saves, late presses, oversized bodies and floods are handled, a gift saved to an unknown owner no longer
  makes a phantom player (`'misfit'` means the pile). Still open then: drawings out of game state, and
  locking the room with seat revocation.
- Connection client: one socket per screen, every press answered, a room that came back older.
- Duels: `duelTableGames` (teams by default, all, or off) and pickers that say who plays; an away duelist is
  always a participant.
- Economy review (`ECONOMICS.md`, `tools/economy-review/`) and its three changes: the final standings rank by
  Party Score, a duel counts for its fighters, a flat team reward. Spectator betting was proposed as one pool
  per duel with a house line and a cap, simulated with a learning bettor and fixed habits, and built in the
  engine; it stays an optional setting. OpenSpiel 2.0.2 was installed for learning agents
  (`tools/rl/README.md`); the bridge to the engine is not built.
- Nutcracker Knockout started (Kevin chose the name and asked that parts come off hit by hit, the head
  last): the fight engine, the phone controller, a three.js TV ring with toon shading and ink outlines.
- That evening Kevin could not find the Game Lab to play Knockout (his room had already started, and the lab
  is lobby-only) and took the greyed Endgame button for the way out. The lab and Exit Game were to be made
  easier to find.

## 2026-11-08

- Production track, independent of where it is hosted (`DEPLOY.md`): per-address abuse limits, live-room and
  50-player caps, security headers and a CSP, rooms deleted 2 hours after the end or 24 hours idle, tokens
  bound to one room (`born`) so a reused code does not open for old tokens, JSON logs and `/metrics`, the
  reconnect banner and dead-socket detection, the host's "A phone died?" seat link, `privacy.html`, a
  Dockerfile and CI.
- M3, Pass the Gremlin's challenges: memory_flash and perfect_timing (server-checked), the host picks one
  kind or the mix, sticker art, sounds and a mute switch, accessibility labels.
- M4, Reindeer Ring Toss, game number 2, with the TV as the arena, on theme-free throw engines that a second
  game reuses (swipe to launch, deterministic flight, peg scoring).
- M5, the Great Gift Conveyor, game number 3: captain-led teams, the first version a phone-to-phone line;
  reward recommendations applied as Party points by the hand-off.
- The Game Lab: from the lobby the host tries any registered mini-game on the real phones and TV, practice
  only. No reduced-motion mode (the animations are the feedback; Kevin, 2026-11-12).

## 2026-11-07

- Firebase and the original vanilla pages were retired; the project is a React app plus its own Node room
  server (WebSockets, SQLite, HMAC session tokens) that is the referee.
- Buttons send intents, never plans: an offer plus a `perform` case per button, `dispatch` refuses anything
  not on that person's screen; one commit path for plans (`core/commit.ts`).
- Per-viewer projections: no phone or TV is ever sent a sealed bid; the host's Peek is audited.
- The room server, the client transport, the Playwright suite on the server, `npm run dev`, and the Wi-Fi
  join link.
- AI Draw Off came back as an in-app duel game run by the server: the host's key is held in server memory
  only, rate-limited, forgotten at the game's end; if the critic fails the host picks (marked as such).
- The TV as its own screen, the host playing from their own phone as a second tab.
- M1, the mini-game platform (`core/minigames/`), and M2, Pass the Gremlin as game number 1 (2 players: a
  direct duel; 3 or more: everyone plays and the duelists are resolved).
- Decision: hosting is later; the proposed target was Cloudflare's free tier with a Durable Objects adapter
  for the same room actor, or one small machine with the Dockerfile.

## 2026-10-18

- The written rules were synced to the app (`CODE_REVIEW.md`, "Rules vs code"): when behaviour changes, the
  three rule docs change with it.
- The first economics analysis of the chip economy and an external game-theory review checked claim by claim
  (`ECONOMICS.md`).

## 2026-10 (the full code review)

- A full review produced one regression test per bug fixed (`e2e/regressions.spec.js`): starting chips, duel
  voting, Gambit cancel and Misfit targets, reprisals, yield rounding, verdicts, Sketch-Off and Whack-an-Elf
  ties and points, Draw Off canvas wipe, three-way ties, the endgame auction, settings-driven help text.
  The rule since: every bug fix or new code path ships with a test that fails without it.
