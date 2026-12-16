# North Pole Snowboard Cross

A registered game: Setup ticks it by default, and it comes up on the wheel and in the duel picker. A table of four
or more plays the team knockout; a table of two or three, and a tied bid of two there, plays the race of the two
(`whoPlays` in `web/src/core/duelgame.ts`). It has no practice round (`OWN_PRACTICE`). It is meant to be the first of
four events in a winter-games competition for two teams; the other three events are not built.

## What it is

Riders race one course down a hill on the shared screen. Each steers from a phone by sliding a thumb, or by
tilting it if they choose to, and presses Jump at the lip of a jump. It has two forms:

- **The duel** (`direct_duel`): the two duelists ride one race. First over the line wins; the other has 8 s to
  finish; a race nobody finishes is called at a long stop (150 s) for whoever is further down.
- **The team knockout** (`captain_teams`, 2 to 16 riders): everyone rides, in two teams under the duelists, heat by
  heat inside one game. The team of the rider who wins the final wins the duel.

## The team knockout (`web/src/core/minigames/snowcross/event.ts`, `bracket.ts`)

- **The bracket** (`planFor`). A plan's round says its heats, how many of each heat go on by place (`through`)
  and how many more go on by time (`fastestLosers`); the room and every word on the screens read it from there.

  | Riders | Round one | Who goes on | Then | Races |
  |---|---|---|---|---|
  | 2, 3 | none | | one final of two or three | 1 |
  | 4 | 2, 2 | the two winners | the final | 3 |
  | 5 | 3, 2 | the two winners | the final | 3 |
  | 6 | 3, 3 | the top two of each heat | two semi-finals, the final | 5 |
  | 7 | 4, 3 | the top two of each heat | two semi-finals, the final | 5 |
  | 8 | 4, 4 | the top two of each heat | two semi-finals, the final | 5 |
  | 9 to 12 | three heats of 3 or 4 | the three winners and the fastest loser | two semi-finals, the final | 6 |
  | 13 to 16 | four heats of 3 or 4 | the four winners | two semi-finals, the final | 7 |

  The semi-finals and the final are pairs. Every heat of round one holds both teams and the captains ride apart
  (`seedRoundOne`). Where the top two of two heats go on, each heat's winner meets the other heat's runner-up
  whatever the teams, so the two winners can meet only in the final (`crossHeatPairs`); when both those pairs are
  team-mates, the final is one team against the other. Other semi-finals are drawn for the most pairs across the
  teams, then the fewest rematches, then by qualifying order (`seedPairs`). A rider in a place that goes on is
  through as soon as the heat is in, and one below it is out at once unless the round has a fastest-loser place
  they hold.
- **A round rides one course** (`event.seeds`), so times within a round compare; each round has a new one.
- **Stages.** `board` (the bracket and the call for the heat on deck: 9 s before the first heat, 7 s before the
  others), `gate` (3.5 s), `racing`, `result` (5 s; a walkover 2.5 s), and `done` straight after the final.
- **A heat ends** when every starter is home, 8 s after the first finisher, or at the long stop. Its order
  (`rankHeat`): finishers by time, then the rest by metres ridden, then riders who did not start; dead level goes
  to the lower lot (`drawLots`, once at the start).
- **Not there.** A rider whose phone is out of the room when the call ends does not start, and takes no place
  that goes on. One rider there: a walkover. Nobody there: the heat is written off and the event moves straight
  on. A place no starter took goes to the fastest of the round's other riders (`advancers`). A rider whose phone drops during a race is ridden by the room until it is back (`standIns`).
- **The end.** Gold and silver are the final's first two; bronze is the faster losing semi-finalist (with no
  semi-finals, the fastest loser of round one; in a final of three, its third). The winning team's members earn
  `rewardBase` (1) Party point each; gold, silver and bronze earn `medalRewards` (3, 2, 1) on top, read in one
  place (`eventRewards`). The result carries `placements` for everyone, `podium`, and `metrics.podiumTags` (the
  time of the ride that earned each medal). A final dead level between riders of different teams goes to the host
  (the lots still split gold and silver); between team-mates their team has won.
- **What a phone may send.** `steer` and `jump` from the riders of the heat on deck or on the hill only (a lean
  made on deck or in the gate is kept for the drop; Jump waits for the gate). `look` from any entrant while the
  instructions are up and between rides, but not from a rider whose race is running.
- **What the screens are told** (`web/src/core/minigames/snowcross/view.ts`): `order`, `looks`, `pops` and
  `race.r` by lane for the heat on deck or on the hill; `event` (the teams, the plan, every heat of every round
  with its state and result, the heat on deck and the one after, who is through (by place, as the plan has it),
  out, lucky or holding a fastest-loser place, everyone's look, the podium); and on a phone `my` (riding, on deck, next, waiting, through,
  lucky or out; the heat to come and how many races away; the last result).
- **The Game Lab** offers the duel to two players and the knockout to three or more (`defaultLabMode`).

## Rules the room keeps (`web/src/core/minigames/engines/slope.ts`)

- Steering is a level, -3 to 3, and it is a lean across the course, not a turn of the board: the board follows the
  hill, a turn carries a rider outward, and leaning in holds the line. A press that arrives late costs a little
  line, never the race. 1 and 2 carve; 3 is oversteer: the sharpest lean, and the board skids and loses speed.
- Jump is graded by how near the lip it was pressed, in time: perfect within 70 ms, less out to 450 ms, nothing
  beyond (and a 700 ms wait). A pop flies higher and further and keeps its speed on landing; a jump that was not
  popped lands flat and loses some.
- Past the blue line the snow is soft: it slows a rider and eases them back. Nobody stops on the hill.
- Riders side by side push apart with no speed lost. Close behind the other, in their line, is a slipstream.
- The race is a fixed-step simulation (50 ms) brought up to "now" on every press, tick and view. The phones send a
  steer level only when it changes (about 35 presses a rider a race in simulation).

## Courses (`web/src/core/minigames/snowcross/course.ts`)

A course is built from the game's seed on the server and on every screen, and is never stored. It follows the
sport's layout: a steep straight start into rollers, six to eight banked turns alternating with straights that
carry a roller pack, a step-up, a step-down, a double or a table-top, features growing down the hill, the big
kicker last, then the run to the line. `courseFault` holds the rules (length, no jump out of a turn, the hill
never turns back on itself); a seed that breaks one takes the next.

## Screens

Both forms share the hill, the plates and the controller. The knockout adds the bracket board, the call for the
heat on deck, a result after each heat, and a card on every phone that says where its rider stands.

- Course art in `web/src/ui/snowcross/alpine.ts` follows the seeded course. Blue lines bound the fast snow.
  The amber stripe ends at each takeoff, flanked by two chevrons on each side or three for the final kicker.
  Padded posts and woven safety nets mark the outside of turns. The lodges and clock tower are scenery.
- Board contact and landing in `web/src/ui/snowcross/ride.ts` use the local pitch and bank. The last vertical
  speed before touchdown sets the powder burst and the duration of the tuck. Tracks break at takeoff and
  fade over 2.4 seconds. The chase camera makes space for the highest jump in its panel and holds short of
  the finish arch. The board behind the line (`web/src/ui/snowcross/scoreboard.ts`) shows names and places,
  then official heat times or distance when available. These effects leave the race engine and jump grading unchanged.
- Shared screen: `web/src/host/SnowcrossStage.tsx` over `web/src/ui/snowcross/scene3d.ts` (three.js). The scene
  carries the room's view on to the present with the room's own engine, for two to four riders. The picture
  splits by pack, not by rider (`packsFor` in `web/src/ui/snowcross/fx.ts`): riders near each other along the hill
  share a panel and a chase camera. Two riders part when more than 30 m apart and join again under 20 m (in a
  field of three or four: 40 m and 28 m, `PACK_REACH`), and that holds for every two riders of a pack, so no pack
  is longer than one camera holds. Of the ways to cut the field
  it takes the fewest packs, then keeps together those who were together. A field of four is mostly one picture
  or two panels (leaders and chasers), sometimes three, and four only when every rider is strung out. Riders over
  the line are one pack. With two riders this is one picture or two halves.
  - Panels (`panelsFor`) are in race order, the leading pack first: the whole picture, left and right halves,
    three upright strips, or a 2 by 2 grid. Packs are runs of the race order, so the leaders are always on the
    left and no panel swaps sides. A panel with one rider is edged in that rider's bib; a shared panel is edged in
    white (`PackPanes` in the stage; `data-riders` lists its lanes). The scene and the stage both work from one
    list of the panels of a frame (`drawnPanes`), and the stage draws the edges in the frame the scene says they
    changed, so the edges never disagree with the picture.
  - Each pack's camera stands behind its rear rider, back by the pack's length, and further back for a wide pack
    (`chaseRoom`, for the panel's own shape). A panel's camera has a wider lens and turns to keep its pack in the
    middle (`aimShift`). Riders steer by this screen, so none may leave it: a camera that would have a rider near
    an edge stands further back until it does not (`fitBack`). The last resort, with three or four on the hill: a
    pack its camera would still lose a rider from (`holdsAll`) is drawn a panel a rider, in lane order, until the
    camera can hold them (`drawnPacks`).
  - When the packs change the panels change at once and the cameras ease: a pack behind the same rear rider keeps
    its camera (two packs joining start from the one behind), and riders who pulled away get a camera already in
    its place (`heirOf`). The panel edges fade in and out.
  - A heat of three or four is drawn without the sun's shadow pass (each rider keeps the disc under the board):
    the hill is drawn once a panel, and such a heat can reach three or four.
  - Places (`platePlaces`, used by the plates and by the phone's place pill): none before the gate drops; a rider
    within 1 m of the rider ahead shares that rider's place, as the gap readout says "Level"; riders over the line
    are placed by their times. Only a rider in front alone is marked as leading (`leadsAlone`).
- The knockout on the shared screen. Each lane of a heat wears a bib (`BIBS`: gold, blue, violet, ink; a rider
  keeps the one they were called in), on their plate, their runner on the course bar, the edge of a panel they
  have to themselves and a name tag that rides over them on the hill, kept inside their pack's panel (how a press of Jump went shows
  over the tag); the jacket and board stay the team's. Between heats (`board`) the
  bracket board (`web/src/ui/snowcross/Bracket.tsx`, also the phone's, with `where: 'phone'`) fills the stage
  under the call: who is up next in their bibs, a countdown on the room's clock, and who rides after. On the hill:
  the heat's heading and what is at stake, a plate a lane in the order called (place, speed; "Did
  not start" for a rider who was not at the gate). After a heat (`result`): its order, times and who goes through.
  After the final the shared ending has the podium. Every word comes from the view through
  `web/src/ui/snowcross/eventwords.ts`, so no screen states a rule the plan could contradict. Styles:
  `web/src/ui/snowcross/eventstage.css`, `web/src/ui/snowcross/bracket.css`.
- Before the start, in the briefing on the shared screen (`web/src/ui/snowcross/Showcase.tsx`): the duel shows its
  two riders; the knockout shows the two teams, every rider in their look, captains first, drawn by one canvas
  (`web/src/ui/snowcross/lineup3d.ts`).
- The knockout on a phone (`web/src/player/SnowcrossEventCard.tsx`, styles `web/src/ui/snowcross/eventcard.css`):
  one card for each place a rider can be. Called to the gate: "You ride next", the count to the gate on the room's
  clock, who they ride against, the live lean gauge, and one buzz. Riding: the controller, with the place among
  up to four. Otherwise: riding after this race, how many races away, holding a fastest-loser place, through,
  through as a fastest loser, the heat's result, out (with who on their team is still in), missed the gate, or
  watching for a phone that is not in the event. Every card but the controller sits over the bracket. The words
  are `web/src/ui/snowcross/phonewords.ts`, which also writes the knockout's briefing lines from the plan. A
  rider's look is sent as it is chosen and checked again by the card.
- Phone: `web/src/player/SnowcrossCard.tsx`: the lean gauge (the red ends are oversteer) and Jump. Tilt is read by
  `web/src/ui/tilt.ts`; where the page is not secure, there is no sensor, permission is refused or nothing
  arrives, the gauge becomes a slider and says why. Arrow keys and Space work on a laptop.
- Before the start, in the briefing on a rider's phone: `web/src/ui/snowcross/Wardrobe.tsx`: who they ride as (six
  kinds, built in `web/src/ui/snowcross/riders.ts`), a jacket or scarf colour, a board, and slider or tilt. Every phone starts on
  the slider (it works on any phone with nothing to switch on); tilt is a choice. The choice lives in the page only. The board is always the side's colour.
- The riders and the wardrobe are Blender models (`web/public/art/snowcross/`: one GLB per kind, and
  `wardrobe.glb` with `wardrobe.json`, where each piece sits on each kind). Each is made by a script in
  `tools/art/snowcross/v2/` from a ComfyUI reference; `wardrobe_fit.py` places the pieces and `wardrobe_check.py`
    checks they sit on every kind. The North Star V4 riders share a rig and have individual ride loops.
    The elf and bear wear quilted jackets, the penguin a teal racing shell, the snowman a diamond knit
    and the reindeer a pine jacket with gold trim. The gingerbread rider has piped icing and a baked crumb
    texture. Each GLB embeds one 128 × 128 colour map. The toon material keeps the map and tints the
    elf's jacket with the chosen colour. Team colours stay on the boards and bibs. Automatic headwear is the pointed cap,
    earmuffs, helmet, top hat, Santa hat or bare antlers. Explicit outfit choices take precedence. On the shared
    screen, bots wearing the default look cycle through the cast in first-round order and keep their kind as
    they advance. The elf's face uses unoutlined `paint_*` materials. The eyes blink in the wardrobe,
    lineup and race, and hold a closed-eye smile for a sole first finisher. The elf's boot
    shell follows the foot bone, its cuff the shin. The race model carries four skinned digit materials, `lane1`
    through `lane4`. Only the called lane's digit is kept in a knockout. Duels and wardrobe previews have plain
    team patches. The shared screen fits name tags and jump grades in each pack's panel with `packTags`.
    Check the actual exports with Blender from the repository root.

    ```sh
    blender --background --factory-startup --python-exit-code 1 --python tools/art/snowcross/v2/wardrobe_check.py -- --riders web/public/art/snowcross --wardrobe web/public/art/snowcross/wardrobe.glb
    ```

## Tests

`engines/slope.test.ts`, `snowcross/course.test.ts`, `snowcross/snowcross.test.ts` (the duel),
`snowcross/bracket.test.ts`, `snowcross/event.test.ts` (the knockout), `web/src/ui/tilt.test.ts`. Two golden tests
pin the duel race: `snowcross/snowcross.golden.test.ts` and `engines/slope.golden.test.ts`. The screens:
`web/src/ui/snowcross/fx.test.ts`, `eventwords.test.ts`, `eventscreen.test.tsx`, `phonewords.test.ts`,
`phonecards.test.tsx`. In a browser: `e2e/snowcross.spec.js` plays a four-phone knockout in the Game Lab to the
podium, and one with a rider gone at the call.

Simulated: `npm run analyze:game -- north_pole_snowboard_cross --mode direct_duel` for the duel;
`web/src/sim/snowcross-sim.ts` plays whole knockouts (`simulateEvent`, `measure`) and
`npm run analyze:snowcross` (`web/src/sim/snowcross-report.ts`) prints its tables for fields of 4 to 16. `arena.balance.ts` holds both forms to every game's checks, the
knockout with eight minutes for six riders where the others have four; `web/src/sim/snowcross.balance.ts` holds them
to their own numbers by field.

## Numbers (a family table, simulated)

- One race: a median 62 s with two riders, 66 s with three or four.
- The knockout, the middle event and nine in ten:

  | Riders | Races | Middle | Nine in ten inside |
  |---|---|---|---|
  | 4, 5 | 3 | 3:48 | 4:15 |
  | 6 to 8 | 5 | 6:30 | 6:56 |
  | 9 to 12 | 6 | 7:55 | 8:45 |
  | 13 to 16 | 7 | 9:15 | 10:00 |

  `web/src/sim/snowcross.balance.ts` holds nine events in ten inside 5 minutes for 4 and 5 riders, 8 minutes for
  6 to 8 and 10 minutes above that.
- Even teams win 42 to 55% of events, 50% over every even field together. The host is asked to decide at most 1
  event in 100.
- Riders not home within the 8 s after the first finisher are ranked on metres ridden: about 3% of starters with
  four riders, a quarter to a third with six to eight, and over a third above that.
- The final is between two team-mates in about half of events: the duel is then already settled and the final
  decides the medals.
