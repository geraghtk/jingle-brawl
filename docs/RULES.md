# YuleDuel: the rules

*A game of high stakes, low blows, and questionable gifts.*

This is the source text of the rules. The player pages say the same thing: `web/public/rules.html` (the full rules) and `web/public/quick-reference.html` (one printable card). When a rule changes in the code, change all three. The rules describe the app: everyone plays on their phone, and the shared screen shows the table. The code is the referee; file names in brackets say where each rule lives.

## 1. How a game goes

1. Everyone joins on their phone or tablet (anything with a touch screen; these rules say "phone" for both) with the six-character room code (or the QR code on the shared screen, which can be a TV, a laptop, a projector or a tablet) and picks an avatar.
2. The host starts the game. Everyone gets their Jingle Chips.
3. A name is drawn. That player unwraps a gift and types what it is on their phone.
4. Everyone else seals a bid. The top bidder duels the opener for the gift.
5. The winner keeps the gift, and gifts swap down the line. Then the next name is drawn.
6. When every gift is open, anyone still empty-handed plays the Misfit Lottery.
7. The game ends when everyone has a gift. The standings are by Party Score.

## 2. Chips and the bank

- **Jingle Chips** pay for bids and challenges. Defending is always free.
- **Starting chips**: 10 each for a table of up to 10, 12 each for 11 or more (`variableStartingChips`). The host can set a fixed number instead (8, 10, 12, 15 or 20).
- **Chip counts are private**: each phone sees its own until the game ends. The host can show everyone's.
- **The North Pole Fund** is the bank. Costs and Santa Tax go in. The Loser's Dividend, the Elf Bonus and the spectator-bet seed come out.
- **Santa Tax**: when the chips paid into a duel's pot reach 2 or more, the winner takes at most 2. The rest goes to the Fund. Pot 2: winner 2. Pot 3: winner 2, tax 1. Pot 4: winner 2, tax 2. (The host can change both numbers.)
- **Loser's Dividend**: a Defender who loses a duel gets 1 chip from the Fund. A challenger who attacks and loses gets nothing. There is no dividend after a yield duel or any Misfit Lottery duel. The host can pay it to every loser, or to nobody.
- **Naughty Level**: every gift has one, starting at 0. The first duel with bids sets it to the highest bid. Every duel after that adds 1, win or lose. It never goes down, except that a gift sent to the Misfit pile goes back to 0. Challenges cost more the naughtier the gift.

## 3. A turn, step by step

**What the room does by itself** (`core/hostauto.ts`): it draws the next name a moment after a turn ends, reveals the bids a moment after the last one is in, starts a duel when both duellists press Ready, spins the wheel and starts a game on the phones, begins the Misfit Lottery, and ends the game when everyone has a gift.

**What the host does**: starts the game, judges a duel played in the room (presses the winner), and can step in at any time: draw by hand, name a gift for someone, reveal the bids early, start a duel now, close the calls, pause or cancel a game, or press any button for a player without a phone.

1. **The draw.** The room draws a name from everyone without a gift (the bag). That player is the **Opener**. They unwrap a gift and name it on their phone (the host can name it for them). The gift starts at Naughty 0. With "The host presses Draw" set, the host draws and names it.
   - **In a video-call game** (Setup's "We're playing on a video call") nobody unwraps at the table. Before the start every player enters the gift they are giving on their own phone: a name, a line about it and a photo if they like. They can paste a shop's link and have the page's title, description and picture filled in for them to check and change (some shops refuse to be read; then they type it). Nobody else can see it, and the game does not start until everyone has (a bot brings one of its own). At the start the room deals each player somebody else's gift to open. When a name is drawn, that gift is unwrapped on every screen and the bidding opens by itself: nobody types anything. Who gave which gift is on no screen until the game is over; then each phone says where to send the gift it brought, and the shared screen lists who sends what to whom.
2. **Sealed bids.** Everyone but the Opener seals a bid on their phone: 0 (a pass) up to 4 chips, and never more than they have. A bid can be changed until the reveal. The room reveals all bids a moment after the last one is in. A phone that has dropped out is not waited for.
3. **No bids.** The Opener keeps the gift, or plays Grump's Gambit (section 7).
4. **One top bid.** With only one bidder, that bidder duels the Opener. With two or more bidders and one clear top bid, the Opener chooses:
   - **Fight**: the top bidder duels the Opener.
   - **Yield**: the Opener steps aside, and the top two bidders duel each other for the gift.
5. **A tied top bid.** The Opener still chooses Fight or Yield, and one of the phone games settles who duels: one the host ticked, that fits how many are tied. A game the whole table is scored in (Whack-an-Elf, Sketch-Off, Reindeer Ring Toss) settles a tie of any size. A team game, Nutcracker Knockout or Pass the Gremlin settles a tie of two only, with the tied pair as its two sides. AI Art Critic never settles a tie. If nothing ticked fits, the table plays Whack-an-Elf. The duel that follows is a different game, when there is another on the list.
   - Fight: the tie's winner (the best-placed tied bidder) duels the Opener.
   - Yield, two tied: the two tied bidders duel each other.
   - Yield, three or more tied: the best two tied bidders in the game duel each other.
6. **Paying in.** In a duel against the Opener, the challenger pays their whole bid into the pot. In a yield duel, both challengers pay half their bid, rounded down (bid 5 pays 2, bid 4 pays 2). Santa Tax comes off when the pot is made. The winner takes the pot.
7. **The swap.** The winner takes the gift. If the winner already had a gift, it goes to the loser. If the loser also had a gift of their own (not the one fought over), the loser chooses which of the two to keep, on their own device: their own, or the winner's old one. The other goes to the Misfit pile. Left alone for 25 seconds, they keep their own (`keepChoice`, `KEEP_CHOICE_MS`). The shared screen says who hands which gift to whom, and in one room each player in the swap is told on their own device too.
8. **Yielding costs the Opener their gift.** After a yield duel the Opener has no gift, so their name goes back in the bag. They will be drawn again.
9. **The bag.** Anyone without a gift is in the bag. Win a gift and you are out of it. Lose your only gift and you are back in.
10. **Reprisal.** The loser of a sealed-bid duel may strike back at once (section 7).

## 4. The duel

- **In person by default.** Setup starts with fights over a present played in the room, by the two duellists. The games on the phones then settle tied bids (section 3) and fill bonus rounds (section 16). When the Opener yields, the wheel has the phones' games on it as well as the ones in the room. The host can allow the phones' games in every fight. With a bot in the fight, or no room duel ticked, it is a phone game. A room duel that has been fought is off the list until every ticked one has had its turn.
- **Who picks the game.** By default the Defender picks one from the list on their phone, or lets the wheel pick. A yield duel has no real Defender, so the wheel always picks. The host can set "Always the wheel", or switch picking off ("the duellists agree on one": no list, no wheel, no games on the phones).
- **Under 16.** A player can tick "I'm under 16" when they join and give their age. A duellist under 16 always picks the game, even in a yield duel. Both under 16: the younger picks; the same age: the Defender.
- **Room duels.** The host lists games to play in the room (Rock, Paper, Scissors; Thumb War; Staring Contest; Odds & Evens; Arm Wrestle; Rhyme Battle, or their own). The host presses the winner.
- **Games on the phones.** When the host allows them in fights, the list also has the app's games (section 5): the ones the host ticked in Setup. To begin with that is every game but AI Art Critic, which needs a judge set up. A team game waits for a table of four. The room starts a phone game by itself, and the game decides the winner. A game that cannot decide (a tie, a failed critic, a cancel) goes back to the host, who picks.
- **Duels in the room.** The host ticks them in Setup and can add their own, each with a line on how it is won. The line shows under the game's name when it comes up. The six that need no props are ticked to begin with, and under "What have you got handy?" the host ticks what is in the house (cups, socks, cards) to add the games that use it. The shared screen shows a game's steps while the two get ready. Setup lists them in lots: no props needed, with things from around the house, party tested (games the makers have played, with what was used), and the host's own. Every listed game has a "How to play" card: two or three steps, what you need, and how it is won.
- **Ideas for more games in the room.** The games with things from around the house are of these types, each with what you need. A good one is over in about a minute, has a winner the whole room can see, and needs no referee.
  - **One-minute challenges** (a silly task against the clock): Cup Stack, Cookie Face, Candy Cane Hook, Wrap It.
  - **Toss and aim** (take turns, most hits wins): Antler Ring Toss, Sock in the Stocking, Snowball in a Cup.
  - **Steady hands** (whoever brings it down loses): Speed Block Tower, Wobbly Tower, Card House.
  - **Same thing, race** (the same task each, first done wins): Tiny Puzzle Race, Untangle the Lights, Sweet Sort.
  - **Daft and physical** (something tied on, and the room laughing): Tail Hook, Snowman Roll.
- **A big table takes turns.** A game where everybody plays their own game has no limit: Whack-an-Elf and Reindeer Ring Toss take the whole table. The others hold so many: 8 for Mecha Santa Mayhem (four jobs a team), 8 for Some Assembly Required and Elf Snowball Chaos (four elves a team), 8 for Pass the Gremlin, 15 for Sketch-Off. With more at the table than that, the two duellists always play and the room gives the other places to whoever has sat out the most games so far, so everyone plays about as often. The rest watch the shared screen and call the winner. The same goes for a party game that settles a tied bid: the tied bidders always play.
- **Best of three, with a new crew each round.** At a table bigger than 8, Mecha Santa Mayhem, Some Assembly Required and Elf Snowball Chaos are played best of three. The duellists captain every round; the rest of each crew changes, so up to 18 guests get a round. The first captain to win two rounds wins the duel; a round on its own wins nothing but its Party points. Calls on a series are free.
- **A team one short.** When a team game's teams come out uneven, a bot helper joins the smaller team. Its captain can choose on their phone, while the instructions are up, to play one short instead (the team shares the jobs between them), and can have the bot back until the game starts. Elf Snowball Chaos and Some Assembly Required are always played with the bot helper: there is no playing one short in them. A bot helper plays about as well as the people in that game do, on average (it watches how they are getting on and keeps pace), and is only in that game: it holds no chips or gift, never bids or calls a winner, and earns no Party points.
- **Ready.** A duel starts when both duellists press Ready on their phones. A phone that has dropped out is not waited for. The host can start it at once.
- **The table's call.** Once everyone knows which game it is, everyone else calls the winner on their phone. The duel waits until every connected spectator has called, or 30 seconds (the host can set 60, or not wait, and can close the calls early). A right call is worth half a point (a quarter of a point at a table of 13 or more).

## 5. The games

Every game ends on the same card on every screen: the winners and the Party points they earned, for a few seconds, before the duel is settled.

**Before a game on the phones.** How to play comes up on the shared screen and every phone, and nobody starts until every player has pressed Ready (then 3, 2, 1). The host can start without waiting, or switch this off.

**The practice round.** The first time each game comes up, it opens with a practice of about 25 seconds, marked Practice on every screen. It decides nothing. Then the same game starts again for real. Reindeer Ring Toss has practice throws of its own instead. The host can cut a practice short, or switch practice off.

**Relaxed pace.** A host who sets the pace to Relaxed gives everyone more time: slower machines, longer clocks, longer to draw and to vote.

**A dropped phone.** In a team game, if a player's phone drops out, the room plays their part until they are back.

### Pass the Gremlin (just the two, or everyone with 3 or more)

- The Gremlin is passed round the table, phone to phone.
- Holding it? Do the task on your phone, then pass it on.
- It goes berserk at a secret moment: do not be the one holding it!
- The tasks are quick math, a row of symbols to repeat, or a marker to stop in the zone (the host picks one kind, or the mix). A duellist caught loses the duel. A bystander caught is out, and the rest play on with a shorter fuse; after two are out the duellists finish it in sudden death. A bystander never caught earns 1 Party point.

### Reindeer Ring Toss (just the two, or everyone with 3 or more; needs the shared screen)

- Flick up on your phone to throw a ring at the reindeer on the shared screen.
- Each antler tip and the hat tip scores 1. Ring all five for a full set: 5 more.
- A few practice throws first, then throw as many as you can before time runs out.
- Rings come five at a time with a short reload. The duellists are compared by score; level, they throw one more ring each, then the ring closest to the hat wins. Everyone else earns Party points by their own score: 3, 2 and 1 for the best three.

### Some Assembly Required (teams; 4 or more; needs the shared screen)

- Fetch three parts for each toy on the wall. Throw them over the river, or take the bridge.
- Build it on its bench: fit the parts, then tap to hammer. Two elves are three times as fast.
- Wrap it at the pink table.
- Load it on your sleigh. First full sleigh wins!
- Carry BIG PARTS in twos.
- Push the pad to walk. The button says what it does. Eyes on the shared screen!
- The wall shows two orders, one for each bench, and the button hands you the next part a toy still lacks. Every second toy has a big part, from the box marked BIG PARTS: one elf alone can only crawl with it. A throw that nobody catches can end in the river. A wrong part makes a silly toy, which does not count. A raccoon takes parts left lying about. A full sleigh is four toys for teams of two, five for three and six for four. If time runs out after three and a half minutes, the team with more toys wins. Everyone on the winning team earns 1 Party point.

### Nutcracker Knockout (just the two; needs the shared screen)

- Two wind-up robots, one phone each: Jab, Haymaker, Block, Dodge.
- A block stops a jab. A haymaker smashes through a block. A dodge makes anything miss.
- Knock the parts off one by one. Best of three rounds.
- A punch into a wind-up counts extra, and a block held too long breaks. A round out of time goes to the robot in better shape.

### Mecha Santa Mayhem (teams; 4 or more; needs the shared screen)

- Each team drives a giant workshop loader with Santa in the cab along the rooftops.
- Your phone is only your buttons: a leg, the balance or the arms. Every job has its own colour.
- When your colour lights up on the robot, it is your move: press. Watch the shared screen, not your phone, and call it out!
- Legs: step in turn, left, right, left, right. The same leg twice, or a step before the last foot is down, and it trips.
- A gap: both legs JUMP together. A wall: the arms SMASH it. A rocket candle: the arms GRAB it. Balance: push it back before it tips over.
- A chimney stack: the arms GRAB, then the legs climb. A rope: the arms GRAB, then both legs JUMP to let go. The course is new every race.
- The first robot over the line wins.
- Or the one further along at the bell. Everyone on the winning team earns 1 Party point.

### Elf Snowball Chaos (teams; 4 or more; needs the shared screen)

- Toys are marching on your tree to steal its ten presents. A soldier or a mouse takes one. A bear takes two! The first bare tree loses.
- Push the pad to run and meet them. You throw by yourself.
- Snowball hits one toy hard. Cannon hits a whole group, but softer. Frost does no damage: it slows toys, so everyone gets more throws in.
- Stopping toys charges you up. Spend a full charge on a Big One, which hits and stuns every toy near you, or on a bear sent at the other tree.
- Two Big Ones on the same toys: the second hits three times as hard.
- Toys a teammate's Frost is slowing also take a little more damage. Players run on their team's footpath, which stops short of the other team's end of the road. At a fork, push toward the branch to defend. Teammates wear distinct characters, picked before the start; none is stronger. Both teams face the same waves.
- The game runs until one tree has no presents left: that team loses. There is no round clock (a game still going after five minutes is called: more presents wins, and level is sudden death, where the next present taken decides). Everyone on the winning team earns 1 Party point.

### North Pole Snowboard Cross (just the two, or teams with 4 or more; needs the shared screen)

- Race down the hill on the shared screen: slide your thumb to steer, or tilt your phone.
- Lean into the turns. Lean too far and the board skids and slows.
- Press Jump right at the lip of a jump to fly higher and further.
- Just the two: one race, first over the line wins.
- Teams: everyone rides, heat by heat, two to four riders on the hill at a time. The best riders go through, round by round, to a final of two.
- The team of the rider who wins the final wins the duel. Team-mates can meet in the final!
- The duellists captain the teams, which the app deals; every first-round heat holds both teams. Up to 16 ride. A team one short gets a bot rider. Where a round has a place left over, the fastest rider who lost goes through. Where two heats send their top two on, each heat's winner meets the other heat's runner-up, so the two winners can meet only in the final. Each round rides a new course. Everyone on the winning team earns 1 Party point; gold, silver and bronze earn 3, 2 and 1 more (bronze is the faster losing semi-finalist).

### Sketch-Off (everyone plays; a party game)

- Everyone draws the same prompt on their phone (60 seconds), watched live on the shared screen with no names.
- Then everyone votes for their favourite drawing (never their own). Each vote is a point.
- The best-placed duellist wins the duel, or the best-placed tied bidder wins the tie.

### Whack-an-Elf (everyone plays; a party game)

- Elves pop up on your phone for 20 seconds. Tap them: the faster, the more it scores (1 to 3).
- A golden elf scores double. Three hits in a row is a roll: every hit scores 1 more until an elf gets away.
- Tapping the Grump costs 3.
- The best-placed duellist wins the duel, or the best-placed tied bidder wins the tie.

**Party game prizes.** In both party games the best three scorers earn 3, 2 and 1 Party points, and the best finisher who was not in the tie (or the duel) gets the Elf Bonus: 1 chip from the North Pole Fund. The host can give points only, or no prizes.

### AI Art Critic (just the two)

- The two duellists draw the same prompt. The host picks how in Setup: **on their phones** (90 seconds), or **on real paper** (2 minutes, then each photographs their page from their own phone and sends it). No phone shows the other's drawing until the end.
- On paper, each duellist first says they have a page and a pen. If a photo never comes, the host picks the winner. If the critic stops working, the drawings are kept: the host gives it a new key, tries again, or picks the winner. With a bot in the duel it is on the phones.
- An AI art critic scores both drawings and gives its verdict. The higher score wins.
- If the critic cannot decide (no key, an error, a tie), the host picks the winner.
- With a company's AI as the critic, each duellist is asked on their phone first, before the prompt and the clock, because their drawing goes to that company (their name does not). If one says no, the AI Art Critic duel is off: nobody wins or loses anything for it, and the wheel picks the duel again from the room's other games (if there are none, the host picks the winner). With the local critic, or an AI the server's operator runs on the same machine, nobody is asked: nothing leaves the computer running the game.
- The host brings the critic: their own key for Claude (Anthropic), OpenAI, Google Gemini, OpenRouter, Groq, Together AI or Mistral AI (kept in the server's memory for that game only), one the game's server provides, or a free local critic on the PC running the game.

## 6. Party Score and the standings

- **Party Score** = Party points from the games + 1 for every duel you fight (win or lose) + half a point (a quarter of a point at a table of 13 or more) for every duel you call right. Calls add up fast at a big table (everyone but the two duellists calls every duel), so they are worth less than playing.
- The standings are in Party Score order. Players on the same score share a place (1, 2, 2, 4). The top score is the Party MVP.
- Chips left at the end are worth nothing. Spend them.
- The shared screen says what the Party Score is for when the game starts (the host presses Continue), shows the standings between turns whenever a score has changed, with who climbed and who fell, and marks the leader's seat for the whole game.

## 7. Special actions

### Grump's Gambit

*Why settle when you can steal?*

- Only when nobody bids on your newly opened gift.
- Keep it, or pay the Minimum Cost of another player's gift to the Fund and duel them for it. A Misfit cannot be targeted.
- No pot. Win: you take their gift and they get the one you opened. Lose: nothing changes, and you are out the chips.
- No Reprisal after a Gambit, for either player. That is the risk.

### Reindeer Reprisal

*Because reindeer kick back.*

- After a sealed-bid duel, the loser (Opener or challenger) may strike at once.
- Target any gift except the one just fought over and your own, Misfits included. Pay its Minimum Cost to the Fund.
- A player's gift: you duel them for it, and the usual swap applies. A Misfit: you claim it outright (there is no one to duel), and your own gift, if you have one, goes to the Misfit pile.
- No Reprisal after a yield duel, a Gambit or any Misfit Lottery duel. Skipped if there is nothing you can afford.
- A Reprisal cannot set off another, unless the host lets them chain (up to 2 or 3 deep), or switches Reprisals off.

## 8. The Misfit Lottery

- **When**: every gift is open, some players still have none, and there is a gift on the Misfit pile. If everyone has a gift, it is skipped and the game ends. If the pile is empty, there is nothing to win and the game ends too.
- **Each turn**: the room draws a player from the bag at random. They face the oldest Misfit (first in, first out) and choose a path.
- **Path A, the Steal.** Pay the Minimum Cost of any player's gift and duel them. Win: you take their gift and they take the Misfit. Lose: you take the Misfit.
- **Path B, the Auction.** Everyone else may seal a bid on the Misfit, including others in the bag (up to 4, and no more than they have).
  - **No bids**: you pick any player to duel. Win: the Misfit is yours for free. Lose: the Misfit is still yours, but you pay that player 1 chip (the Misfit Toll), if you have one.
  - **Bids**: the highest bidder pays their bid into the pot (Santa Tax applies) and duels you. You win: the Misfit and the pot. They win: they take the Misfit and the pot. If they had a gift, it comes to you. If they had none, you go back in the bag and try again later.
- No Loser's Dividend and no Reprisal in the Misfit Lottery.
- It goes on until everyone has a gift or the pile is empty. The last player in the bag plays it the same way: there is no free gift.

## 9. Minimum cost

Grump's Gambit, Reindeer Reprisals and Steals cost a Minimum Cost, paid to the Fund. It creates no pot.

**Minimum Cost = 1 + the target gift's Naughty Level** (`minCost`; the host can make the 1 a 0, 2 or 3).

| Naughty Level | Cost |
|---|---|
| 0 | 1 |
| 1 | 2 |
| 2 | 3 |
| 3 | 4 |
| 4 | 5 |
| 5 and up | 6 and up (1 + the level) |

The target gift still goes up 1 Naughty Level after the duel.

## 10. Spectator bets (optional, off by default)

An experiment the host can switch on (`core/scoring.ts`, the pool).

- Each call stakes 1 chip into the duel's pool, if you have a chip.
- The North Pole Fund adds 1 chip, laid at a line from the two duellists' records so far, and the pool gets that duel's Santa Tax.
- The winner's backers share the pool, at most 3 chips back for each chip staked. What is left waits for the next duel's pool.
- If nobody backed the winner, every stake goes back.
- With fewer than 4 spectators, or in a game the spectators play themselves (a team game, or one everyone plays), calls are free. At a table bigger than the game holds, the people sitting it out stake a chip as usual once there are 4 or more of them; the people playing in it call for free.
- A right call still earns its Party points either way.

## 11. Host settings

Set in Setup before the room is made. Setup is three steps in order (Set the scene: where you are playing and how to show the shared screen; Pick your games; House rules), and the game can be created once the host has been through all three. The defaults are the rules above (`core/settings.ts`, `DEFAULTS`).

| Setting | In Setup | Default | Options | What it changes |
|---|---|---|---|---|
| `publicChips` | Show everyone's chip counts | Off | On, off | Every phone and the shared screen show all chip counts, not only your own. |
| `joinApproval` | Ask me before anyone joins | Off | On, off | Each new name waits until the host lets them in. Once the game has started that is always so. |
| `startingChips` | Starting chips | By the number of players | 8, 10, 12, 15, 20 | A fixed number for everyone instead of 10 or 12 by table size. |
| `maxBid` | Highest bid | 4 chips | 3, 4, 5, unlimited | The most one sealed bid can be. |
| `baseCost` | Cost of a challenge | 1 + Naughty | 0, 1, 2 or 3 + Naughty | The Minimum Cost. |
| `style` | Which game? | YuleDuel | YuleDuel; Classic, with duels; Classic | Which game is played: the rules above, or a classic exchange (section 15). |
| `stealLimit` | A gift is frozen after (classic) | 3 steals | 2, 3, 4, never | A gift stolen this often stays where it is. |
| `stealsPerTurn` | Steals in one turn (classic) | 3 | 1, 2, 3, no cap | After this many steals in a turn, the next player robbed has to open a new gift. |
| `finalSwap` | The first player may swap at the end (classic) | On | On, off | Whether the first player drawn gets a last swap once every gift is open. |
| `playOn` | When are you playing? | Now | Now, or a day up to 30 days ahead | A game made ahead of its party: players join early from the link, see what will be played and (apart) enter their gift. The room keeps it until the day, and three days past it if it is never played. |
| `gameLength` | How long should it run? | Automatic | Automatic (about 7.5 minutes a player, 30 to 90), about 45, 60 or 90 minutes, don't add games | What the game aims to last. On course to end well short, the room adds a bonus round between turns (section 16). The host can change it from the console during the game. |
| `autoDraw` | Each turn | The room draws the next name | The room draws, the host presses Draw | Who draws and names the gift, and who ends the game. |
| `giftsAhead` | We're playing on a video call | Off | Off, on (with the video-call switch) | Everyone enters their gift on their phone before the start, and each one is unwrapped on screen when a name is drawn. The switch also asks how everyone sees the shared screen: through one person's shared screen (the games played by watching it are unticked) or on a screen in every home (they stay ticked). |
| `openingFilm` | Start with the how-to-play film | On | On, off | After Start the shared screen plays the three-minute how-to-play film; the host can skip it, and can also play it from the lobby. The full game only. A room made without the setting plays none. |
| `criticDraw` | AI Art Critic: how they draw | On paper when fights are in person, else on the phones | On real paper then a photo, or on their phones | On paper, AI Art Critic is one of the fights in the room. On the phones it comes up only in a yield duel while fights are in person. A room made without the setting draws on the phones. |
| `fightGames` | Fights over a present | In person | In person, or in person and on the phones | What a fight can be. In person: the phones' games are for ties, bonus rounds and yield duels. A room made without the setting allows both. |
| `duelPick` | Who picks the duel | The defender (or a spin) | Always the wheel; off (the duellists agree) | How a duel's game is chosen. |
| `voteWindow` | Calling the winner | Wait up to 30 s | 30 s, 60 s, don't wait | How long a duel waits for the table's calls. |
| `maxReprisalDepth` | Reprisals | One (no chaining) | None, one, chain to 2, chain to 3 | How many Reprisals can follow each other. |
| `spectatorBets` | Spectator bets (experiment) | Off | Off, on | Calls stake a chip into the pool (section 10). |
| `duelGames` | In the room (the ticks) | Six classics (Setup starts with none ticked) | The games Setup lists, and the host's own | The room duels on the list and the wheel. |
| `roomGames` | Add your own game | None | A name, how it is won, works on a video call | The host's notes on their own room duels: the line shown when one comes up, and whether the video-call switch keeps it. |
| `maxWinnerPayout` | Most a duel winner is paid | 2 chips | 1, 2, 3, no tax | The Santa Tax cap. |
| `taxThreshold` | Santa Tax threshold | 2+ chips | 2, 3, 4, never | The pot size at which Santa Tax starts. |
| `loserDividendRule` | Loser Dividend | Defenders only | Everyone who loses, defenders only, nobody | Who gets the +1 chip for losing. |
| `loserDividend` | (fixed) | 1 chip | none | The size of the Loser's Dividend. |
| `duelTableGames` | (not on the Setup screen) | Every game but AI Art Critic | Team games, every game, none | The phone games of a room made without a ticked list. Setup always sends the ticks. |
| `duelAppGames` | On your phones (the ticks) | Every game but AI Art Critic | Any of the ten games | The phone games for duels, and for settling tied bids. |
| `duelAppsGiven` | (set by the ticks) | Off | none | Whether the ticks above are the list (Setup always sends them). |
| `gremlinChallenges` | The Gremlin's challenges | A mix | Math, memory, timing, or the mix | What the Gremlin's holder must do. |
| `readyCheck` | Before a mini-game | Instructions, then everyone is ready | Or start straight away | The how-to-play screen with Ready. |
| `practiceRound` | The first time a game comes up | A practice round first | Or straight in | The 25-second practice. |
| `pace` | Pace | Normal | Normal, relaxed | More time in every game. |
| `partyPrize` | Prizes in whole-table games | Party points + Elf Bonus | Points only, no prizes | What Whack-an-Elf and Sketch-Off pay. |

With AI Art Critic ticked, Setup also asks for the critic: Claude (Anthropic), OpenAI or Google Gemini, or under More services OpenRouter, Groq, Together AI or Mistral AI (each with the host's own key); the local critic on the PC running the game (offered only where the game runs on the host's own computer, never on the public site); or the server's own AI, when its operator has set one up. Setup says which company the drawings go to; OpenRouter passes them on to the model's maker.

## 12. Playing alone, or trying a game

- **Bots.** In the lobby the host can add up to 8 bots (Bot Tinsel, Bot Pepper and friends) to try a game in the Game Lab. They play like a guest who is still learning, and the host sets how well, from beginner (1) to expert (5). Bots leave when the game starts, so a game needs two real people. (A server whose operator sets `JB_FULL_BOTS=1` keeps them for the whole game: they bid, say what they unwrapped, call duels and duel. A duel with a bot in it only offers the phone games, or a coin toss, and a bot is always ready.)
- **Mini-game Cup.** Pair up to eight phones with a shared screen for a cup of rounds. The first phone hosts and picks how many (three unless they change it, one to eight). It needs at least two players; there are no bots in a cup. First, second and third place award 3, 2 and 1 Cup points. Tied places and teammates earn equal points. Highest total wins, with shared places for ties.
- **The Game Lab.** In the lobby the host can try any game with chosen players, mode and duellists. It is practice: nothing is won, and the result stays up until the host plays again or goes back. "Test the AI critic" is there too: two people draw, and the critic judges and is read out, to check the keys, the camera and the voice before the party (on paper, a bot can be the other artist).
- **Play again.** When the game is over, the host can send everyone back to the lobby. Seats and avatars are kept; gifts, chips and scores start again.

## 13. Playing apart

- **Any number of shared screens.** Every shared screen that opens the room's link shows the game live, on the room's clock. On a video call, each home opens its own (the console's "Copy link"), and the call carries faces and voices.
- **Or share one on the call.** It arrives up to a second late, so the games you play by watching the shared screen suffer. Setup's "We're playing on a video call" keeps to the phone games that play through a call and the room duels that work on camera, and sets a relaxed pace (`remotePreset` in `web/src/core/settings.ts`; the ratings are in `web/src/core/minigames/remote.ts`). The console's "Link for a video call" shows the room code large.
- **Joining.** A QR code does not scan through video: read out the room code, or send the join link.
- The player guide is `web/public/play-anywhere.html`: setting up the shared screen, which games play well apart, and gifts when you are apart.

## 14. FAQ

**Do I ever pay chips to defend my gift?** No. Defending is always free. Only the attacker pays.

**What if I run out of chips?** You can't bid or challenge, but you can still defend. Lose as the Defender and you get the Loser's Dividend.

**Can I refuse a gift?** No. If you win it, or get stuck with it, it is yours.

**Does Naughty Level ever go down?** No. It only goes up, except that a gift sent to the Misfit pile goes back to 0.

**Who picks the duel?** The Defender, unless a duellist is under 16 (then they pick; both under 16, the younger). A yield duel spins the wheel. The host can make the wheel always pick.

**In a yield duel, what happens to the Opener?** They give up the gift and step out. The two challengers duel for it. The Opener has no gift, so their name goes back in the bag and they will open another later.

**Can I use a Reindeer Reprisal with 0 chips?** No, you must pay the Minimum Cost. But a losing Defender gets the Loser's Dividend first, which may be just enough for a Naughty 0 gift.

**I won, and the loser already had a gift of their own. What happens to my old gift?** The loser chooses: keep their own gift, or take your old one. Whichever they turn down goes to the Misfit pile. If they do not choose in time, they keep their own.

**In the Misfit Lottery, if I take the Auction and win the Misfit, do I pay anything?** No bids: win the duel and it is free; lose and you pay the Defender you chose 1 chip. With bids, you pay nothing and win the pot as well.

**Does the Misfit Toll go to the Defender?** Yes, the chip goes to the player you chose to duel.

**In the Misfit Lottery, a player with no gift outbid me and won. What do I get?** Nothing this time. Your name goes back in the bag and you will be drawn again.

**What happens to a gift's Naughty Level on the Misfit pile?** It goes back to 0.

**What if a phone game ends in a tie?** Nobody wins by default: the host picks the winner.

**Someone's phone died. Are they out?** No. Bids, Ready and calls are not waited for. In a team game the room plays their part until they are back. The host can press any of their buttons for them.

**Can someone join after the game has started?** Yes, if the host lets them in. A new name waits on their phone until the host presses Let in on the console. The host can also remove a player, in the lobby or between turns; a removed player's gift goes to the Misfit pile.

## 15. The classic games

Setup's first question is which game to play. "YuleDuel" is everything above. The other two are the gift exchange people already know (a white elephant), run by the room (`core/classic.ts`).

**Classic.** No chips, no bids, no duels, no Party Score.

1. The room draws a name. The first player drawn has nothing to steal, so they open a gift and type what it is.
2. Every player drawn after that chooses on their phone: open a new gift, or steal one already open. A steal moves the gift at once.
3. Whoever is robbed chooses in turn: steal from somebody else, or open a new gift. They may not take back the gift just taken from them.
4. The turn ends when somebody opens a new gift. So a game is one turn a player.
5. A gift stolen three times is frozen: it stays where it is (`stealLimit`). A turn holds three steals at most; after the third, the player robbed has to open (`stealsPerTurn`).
6. When every gift is open, the first player drawn may keep their gift or swap it with anyone's that is not frozen (`finalSwap`). Then the game is over.
7. The ending says who takes home what. There are no standings.

**Classic, with duels.** The same turn, but a steal has to be won.

- Choosing a gift to steal starts a duel with its holder, picked and played as any duel is (section 4). No chips are in it.
- The thief wins: the gift is theirs, it counts as one steal, and the player robbed has their go.
- The thief loses: nothing moves, it does not count as a steal, and the thief opens a new gift. The turn is over.
- The last swap is a duel too: won, the two gifts change hands; lost, nothing does.
- Everyone not duelling calls the winner, and Party Score, the standings and the awards are kept as in the full game (section 6). There are no chips, so no pot, no Loser's Dividend and no spectator bets.

Neither classic game has sealed bids, the Naughty Level, Grump's Gambit, the Reindeer Reprisal or the Misfit Lottery. Both play on a video call: the gifts are entered beforehand and unwrapped on screen (section 13).

## 16. Bonus rounds

A table that bids little duels little, and its gifts are gone in half an hour. So the game aims for a length, and when it is on course to end well short of it the room plays a **bonus round** between two turns: one of the host's ticked games, for Party points alone (`core/bonus.ts`).

- **The length.** Automatic unless the host says otherwise: about seven and a half minutes a player, never under 30 minutes or over 90 (8 players: an hour). Setup also offers about 45, 60 or 90 minutes, and "Don't add games".
- **The guess.** Between turns the room works out when the game will end: the time played so far, plus the gifts still wrapped at the pace of the turns so far. If that is short of the length by at least one round, it plays one before the next name is drawn.
- **One at least.** Once half the gifts are open, a game that has had no bonus round gets one, however long it is running (unless bonus rounds are off).
- **When.** Only in the full game, only between turns of the main game, never before the first gift and never during the Misfit Lottery. At most one between two gifts. After a turn that had its duel the room holds off unless the game is well behind.
- **Which game.** Any ticked game the whole table plays: Whack-an-Elf, Sketch-Off, Reindeer Ring Toss, Pass the Gremlin, and from four players the team games (the room picks the two captains). Never a two-player game or AI Art Critic. The same game does not come up twice running.
- **What it pays.** Party points, as that game pays them. Reindeer Ring Toss pays 3, 2 and 1 to the top three. Pass the Gremlin is last one standing: whoever is caught is out, the rest play on with a shorter fuse, and the last three earn 3, 2 and 1 (last place earns nothing at a table of two or three). No gift moves, no chips move, and there is no Elf Bonus chip.
- **Every screen says so.** BONUS ROUND! comes up across the shared screen and every phone, then stays as a band over the instructions: Party points only, no gift at stake.
- **The host** can change the length at any time from the console (or switch bonus rounds off), stop a round that is on (nothing is paid), and ask for one: it starts at once between turns, or as soon as the turn in progress is over.
- With "The host presses Draw" the room adds none by itself; the host's own "Play a bonus round now" still works.
- Neither classic game has bonus rounds.
