// The screens' fixed lines, as rotating pools of plain data (no functions), so a line a player sees
// ten or twenty times a night can change from turn to turn. Whoever shows a pool picks one line (the
// room's seed plus the turn is a good choice, as ui/overheard.ts does, so every screen in the room
// shows the same line for the same moment); the first line of each pool is the one the app showed
// before the pools existed, so a screen that does not rotate can show `[0]`.
//
// A pool's key names its spot; the comment beside it says where that is (file at the time of
// writing), and the line's limit in characters, taken from the layout (button width at 360 px, a
// pill kicker that must not wrap, a headline set huge). For pools with {name}, the limit counts the
// rest of the line; the name is up to 24 characters and the screen fits it (`Fit`).
//
// Placeholders (filled by whoever shows the line), and every line of a pool that takes one uses it:
//   {name}  a player's name, always first in the line: stealTitle, reprisalTitle, yieldTitle.
//   {n}     a bare number, AWARD_BLURBS only. Blurbs never put a noun that must agree with it after
//           {n} when the award can go to a count of 1 ("Duel wins: {n}.", not "{n} duels").
//
// Writing rules: no em dashes, no spaced en dashes, no emoji (the app adds the icons a spot has),
// "..." (three dots) rather than the single ellipsis character, "the shared screen" never "the TV",
// YuleDuel as one word, the Grump and no one else's characters. Family-safe: tease the moment,
// never the person. Every line must still say what is happening: a waiting line says what is
// being waited for; "in the bag" means no gift yet and you may be drawn.
//
// Case: kickers and stickers are written in sentence case; the shared screen's pills and stickers
// set them in capitals (`.tvs-pill` has text-transform; a sticker whose old line was typed in
// capitals, drawnKicker, unwrapSticker and finalKicker, needs `.toUpperCase()` there).

export const SCREEN_LINES = {
  // --- sealed bids (phone: player/BidPanel.tsx) -----------------------------------------------------

  // the bid panel's title, 32 px display type: max 20
  bidTitle: [
    "Bid it. Mean it.",
    "Name your price.",
    "How badly, exactly?",
    "Want it? Prove it.",
    "Put a number on it.",
    "Go on, then.",
    "Go big or sit tight.",
    "Nobody knows. Yet.",
    "Hush. Sealed. Yours.",
    "Poker face on.",
    "Is it worth a fight?",
    "Make it count.",
    "Your move, quietly.",
    "Shh. Bid.",
    "Talk is cheap. Bid.",
    "Covet responsibly.",
    "Desire, in chips.",
    "Every chip counts.",
    "Think. Then bid.",
    "Quiet hand, big bid.",
  ],

  // under "Locked at N." once a bid is sealed, 20 px display type: max 22
  bidLocked: [
    "Don't flinch.",
    "Not a twitch.",
    "Act natural.",
    "Nobody saw a thing.",
    "Breathe normally.",
    "Very sneaky.",
    "Say nothing.",
    "Eyes forward.",
    "Keep it together.",
    "Smile and wait.",
    "Let them wonder.",
    "Hold your nerve.",
    "Cool as a snowman.",
    "Mysterious. Good.",
    "Now we wait.",
    "Interesting choice.",
    "Unreadable. Perfect.",
    "Blink if you must.",
    "Ice in your veins.",
    "Don't look at anyone.",
  ],

  // ADDED: the small line under the sealed bid (today "Everyone else is still sweating. Good.", shown for a
  // bid and for a pass alike), 13 px in 230 px: max 60
  bidLockedSub: [
    "Everyone else is still sweating. Good.",
    "The others are still doing sums. Let them.",
    "Somewhere, someone is overthinking this.",
    "Now watch the others pretend they don't care.",
    "Your secret is safe until the envelope opens.",
    "Watch the faces. Someone is bluffing.",
    "The others are still deciding. Enjoy it.",
    "Somebody is counting their chips twice.",
    "Waiting on the rest. Hum something.",
    "The reveal is coming. Act like you know things.",
    "Try not to smirk. Smirks give it away.",
    "The envelope keeps secrets. You should too.",
    "Changed your mind? You can, until the reveal.",
    "Patience. The bids come out together.",
    "Lean back. Let them squirm.",
    "Some people are still choosing. Rude, honestly.",
    "The suspense is part of the fun. Mostly.",
    "Not a soul knows your number. Lovely.",
    "One by one, the envelopes fill up.",
    "Somebody just changed their mind. Again.",
  ],

  // NEW SPOT: under "Passed." when the player passed (in place of bidLocked), 20 px display type: max 22
  bidPassed: [
    "Wise. Probably.",
    "Saving it for later.",
    "Not this one.",
    "Chips in the pocket.",
    "Restraint. Rare.",
    "Living to bid again.",
    "Strategic. Allegedly.",
    "Watch and learn.",
    "Your chips thank you.",
    "Let others sweat.",
    "Not your style anyway.",
    "The long game.",
    "Let them fight.",
    "Pass with class.",
    "Too cool to bid.",
    "Calm. Collected. Out.",
    "Bigger fish later.",
    "Spectator mode: on.",
    "No regrets. Yet.",
    "A quiet no.",
  ],

  // --- the reveal (shared screen: host/TvScenes.tsx RevealScene; console: host/TurnPanel.tsx 'reveal') ------

  // the pill before the title, capitals, nowrap, beside the headline: max 20
  revealKicker: [
    "Envelope, please",
    "Moment of truth",
    "Cue the drumroll",
    "No more secrets",
    "Let's see them",
    "Brace yourselves",
    "Cards on the table",
    "Here they come",
    "Who went big?",
    "Open the envelopes",
    "No hiding now",
    "Spill the chips",
    "Who wanted it most?",
    "Hold your breath",
    "Show and tell",
    "The numbers are in",
    "And the bids are...",
    "Chips down",
    "Eyes up",
    "Prepare to gasp",
  ],

  // the reveal's headline, two parts: the app tints the part after "|": max 26 (without the "|")
  revealTitle: [
    "The bids,|revealed.",
    "Every bid,|in the open.",
    "Here's what|everyone bid.",
    "The chips|have spoken.",
    "All bids,|on the table.",
    "Who bid|what.",
    "The envelopes,|opened.",
    "Sealed bids,|unsealed.",
    "Now we know|who wants it.",
    "The truth,|in chips.",
    "No secrets|left.",
    "The numbers,|at last.",
    "Brave bids,|braver faces.",
    "Behold:|the bids.",
    "The bids|are out.",
    "Read 'em|and weep.",
    "Want,|measured in chips.",
    "The plot|thickens.",
    "How much|they wanted it.",
    "The bids|see daylight.",
  ],

  // the outcome line when nobody bid (shared screen RevealScene `Outcome`, console details), 3.1 tvu, two
  // lines at most: max 30 (the Misfit auction keeps its own "Nobody bid for the Misfit.")
  noBidsTitle: [
    "Nobody bid.",
    "Not a single bid.",
    "No takers!",
    "Crickets. Nobody bid.",
    "Not one chip on it.",
    "Nobody bid. Awkward.",
    "No bids. The room passed.",
    "No bids. Is it ticking?",
    "Nobody bid. Saving up, are we?",
    "No challengers at all.",
    "No bids. Nobody dared.",
    "Zero bids. Suspicious.",
  ],

  // --- sealed bids on the shared screen (host/TvScenes.tsx BiddingScene; console TurnPanel SealedBids) ------

  // the heading when every bid is in, 5.6 tvu beside the count: max 22
  allBidsIn: [
    "All bids are in!",
    "That's everyone!",
    "All sealed!",
    "Bids in. Nerves out.",
    "Everyone's committed!",
    "Waiting on no one!",
    "All locked in!",
    "The table has bid!",
    "All bids in. Gulp.",
    "100% sealed!",
    "Bids complete!",
    "Ready for the reveal!",
    "The last bid is in!",
    "Not a bid missing!",
    "Thinking time over!",
    "No more dithering!",
    "The bidding is done!",
    "Chips committed!",
  ],

  // the same heading while bids are still coming in (today "Locking in…" with the single ellipsis
  // character, on the shared screen and the console): max 22
  lockingIn: [
    "Locking in...",
    "Bids coming in...",
    "Thinking it over...",
    "Sealing envelopes...",
    "Doing the maths...",
    "Counting chips...",
    "Weighing it up...",
    "Bids trickling in...",
    "Agonising...",
    "Hmm-ing and ah-ing...",
    "Second-guessing...",
    "Still bidding...",
    "Playing it cool...",
    "Envelopes filling...",
    "Bidding in secret...",
    "Wrestling with it...",
    "Waiting on bids...",
    "Hands hovering...",
    "Choosing numbers...",
    "Plotting...",
  ],

  // after "Everyone but {opener} bids." on the gift card (shared screen GiftCard help, console
  // sealed-gift-help), 2.1 tvu, two lines: max 50. Main game only (the Misfit auction has its own line).
  bidHelp: [
    "Highest earns the right to throw hands.",
    "Top bid duels for it.",
    "Biggest bid steps into the ring.",
    "Highest bidder gets to fight for it.",
    "Bid the most, earn the duel.",
    "The top bid takes them on for it.",
    "Outbid the room, then win the duel.",
    "Top bid wins a shot at it.",
    "Highest bid buys a duel, not the gift.",
    "The top bid gets to try their luck.",
    "Highest bid earns a duel. Winner takes the gift.",
    "The biggest bid gets to challenge them.",
    "Want it most? Bid most, then duel.",
    "The boldest bid gets the duel.",
    "Highest bidder rolls up their sleeves.",
    "Top bid duels them. Everyone else calls it.",
    "The highest bid earns a duel. No pressure.",
    "Top the bids, then top them in a duel.",
    "Chips buy a chance: the top bid gets the duel.",
    "Highest bid goes toe to toe with them.",
  ],

  // --- between turns (shared screen host/TvScenes.tsx BetweenScene; console TurnPanel, which adds its own icon) ---

  // the headline when the next name is about to be drawn, 8.5 tvu in 70 tvu: max 22
  betweenTurns: [
    "Ready to draw!",
    "Who's next?",
    "Next name, coming up!",
    "Sack at the ready!",
    "Time for a new name!",
    "Cue the next opener!",
    "Fresh gift time!",
    "Another from the sack!",
    "Reach into the sack!",
    "Draw the next name!",
    "New turn, new gift!",
    "Shake the sack!",
    "Next gift, next fight!",
    "Lucky dip time!",
    "Who will it be?",
    "The draw is on!",
    "Another round!",
    "Unwrap o'clock!",
    "A new name awaits!",
    "Let the sack decide!",
  ],

  // ADDED: the wiggling sticker on the gift box between turns (today "UNWRAP ME", shared screen and
  // console): max 14
  unwrapSticker: [
    "Unwrap me",
    "Open me",
    "Pick me!",
    "Shake me",
    "No peeking",
    "Fragile?",
    "Mystery inside",
    "Maybe socks",
    "Try me",
    "Guess what",
    "Hand-wrapped",
    "Rattles a bit",
    "Probably a mug",
    "This side up",
    "Surprise!",
    "Fight for me",
    "Contents: ???",
    "Not a candle",
    "Worth a duel",
    "Wrapped badly",
  ],

  // the sticker over a player just drawn (shared screen host/TvStage.tsx 'naming'; the console's chip in
  // 'bidding' says it too, beside "{name} opened a gift!", so a line must suit both): max 22
  drawnKicker: [
    "Drawn from the sack",
    "Name pulled",
    "Santa's pick",
    "The sack has spoken",
    "Just drawn",
    "Lucky draw",
    "Picked at random",
    "Plucked from the sack",
    "This turn's opener",
    "Drawn by fate",
    "Hand in, name out",
    "It's their turn",
    "In the spotlight",
    "Random, but fair",
    "Called up",
    "Rummaged up",
    "Hot off the sack",
    "Their moment",
    "Sack says: them",
    "Fortune's favourite",
  ],

  // --- the phone between turns (player/StatusCard.tsx Idle, OpenerWaiting, NameYourGift, DuelReady) ------

  // no gift yet, may be drawn: the card's title, 20 px: max 28
  inTheBag: [
    "You're in the bag!",
    "Still in the sack!",
    "Your name's in the sack!",
    "No gift yet. Any minute!",
    "Next could be you!",
    "In the sack, no gift yet!",
    "Giftless, for now!",
    "Your turn is coming!",
    "Still waiting to open one!",
    "You're in the draw!",
    "Empty-handed, for now!",
    "Your name could come up!",
    "Not drawn yet!",
    "Your gift's still out there!",
    "Waiting on the sack!",
    "Watch for your name!",
    "The sack hasn't picked you!",
    "Still to unwrap one!",
    "Ready when the sack is!",
    "Gift pending!",
  ],

  // under it (today "Waiting to be drawn to open a gift...", not "Waiting to be drawn…"), 14 px: max 60
  inTheBagSub: [
    "Waiting to be drawn to open a gift...",
    "When your name comes out of the sack, you open a gift.",
    "Any turn now, the sack could pick you.",
    "Keep your phone handy: you could be drawn next.",
    "When you're drawn, you pick a gift and unwrap it.",
    "Waiting for the sack to call your name...",
    "Your name is still in the sack. Fingers crossed.",
    "Not drawn yet. Watch the shared screen for your name.",
    "Each turn draws one name. Yours is still in there.",
    "Sit tight: the sack hasn't picked you yet.",
    "Your moment is coming. The sack decides when.",
    "Drawn soon, gift soon.",
    "Still waiting to be drawn. Practise your surprised face.",
    "Waiting to be drawn. Pick a favourite gift from afar.",
    "Waiting to be drawn. Your phone will tell you.",
    "Your turn will come. The sack is fair, if slow.",
    "Waiting to be drawn. No peeking at the presents.",
    "Waiting to be drawn. Meanwhile, bid on what others open.",
    "Waiting your turn to unwrap. The sack is shuffling...",
    "Waiting to be drawn. Then the bidding is all about you.",
  ],

  // holding a gift: the card's title, 20 px: max 28
  haveGift: [
    "You have a gift!",
    "Gift in hand!",
    "Got one!",
    "It's yours. For now.",
    "Gift acquired!",
    "Yours, all yours!",
    "Guard it well!",
    "One gift, one owner: you!",
    "You're holding a gift!",
    "Proud owner of a gift!",
    "Look who has a gift!",
    "You've got the goods!",
    "A gift to defend!",
    "Finders keepers? Maybe.",
    "Gift-bearer!",
    "Mission: keep it!",
    "Gifted!",
    "Present and correct!",
    "Gift in your corner!",
    "Sorted: one gift!",
  ],

  // under it: someone may still challenge you for it, 14 px: max 70
  haveGiftSub: [
    "Watch the shared screen: someone might challenge you!",
    "Keep an eye on the shared screen. Your gift is fair game.",
    "Others can still challenge you for it. Stay alert!",
    "A Gambit or a Reprisal could come your way. Watch the shared screen.",
    "Someone may come for it. Defending costs you nothing.",
    "It's yours until someone challenges you and wins.",
    "Stay sharp: a challenger could pick your gift.",
    "Hold it proudly. Someone might fancy it.",
    "Watch out: envious eyes are on your gift.",
    "The party is long. Your gift may not stay put.",
    "Look casual. Others may be plotting.",
    "Gifts change hands here. Watch the shared screen.",
    "Smile, but keep an eye on the shared screen.",
    "Stay ready to defend it. Watch the shared screen.",
    "Nobody's safe at a gift exchange. Watch the shared screen.",
    "Someone might want it more than you. Stay alert!",
    "Enjoy it, and watch for challengers on the shared screen.",
    "A challenger could appear at any turn.",
    "Guard it with your best innocent face. Challenges can come any turn.",
    "You might get challenged for it. Practise your defending face.",
  ],

  // you were drawn: name the gift you unwrapped (the card says what to do under it), 20 px: max 28
  youWereDrawn: [
    "You were drawn!",
    "Your name came out!",
    "The sack picked you!",
    "It's your turn!",
    "You're up!",
    "Your turn to unwrap!",
    "Out of the sack: you!",
    "All eyes on you!",
  ],

  // the opener while the others bid on their gift, under "You opened "{gift}"!", 14 px: max 60
  waitingForBids: [
    "Waiting for others to bid...",
    "The others are bidding. Look innocent.",
    "Bids are coming in. Smile.",
    "The table is deciding if they want it...",
    "Waiting on the bids. Hold it like you love it.",
    "Everyone else is bidding on it now...",
    "Waiting to see who wants it...",
    "The others are placing secret bids...",
    "Waiting for the bids. If nobody bids, it stays with you.",
    "The room is putting a price on your gift...",
    "Waiting for bids. Don't let them see you care.",
    "They're bidding. You're sitting pretty.",
    "Bids are being sealed...",
    "Waiting on bids. The suspense is on you.",
    "You can't bid on it. Everyone else can...",
    "Waiting for bids. Somebody is doing sums.",
    "The others are sizing it up...",
    "Waiting for bids. Talk it up, or play it down.",
    "Bids are open. Describe it lovingly.",
    "Waiting for bids. Polish it a little.",
  ],

  // a duelist once both have pressed Ready (StatusCard DuelReady), 14 px: max 40
  duelStart: [
    "Here we go!",
    "Both ready. Let's go!",
    "It's on!",
    "Ready, set, duel!",
    "Gloves off!",
    "And... go!",
    "Let's settle this!",
    "No backing out now!",
    "Showtime!",
    "Duel starting...",
    "May the best player win!",
    "Both ready. Fight nice!",
  ],

  // --- the duel's verdict on a duelist's phone (player/VerdictModal.tsx) ------------------------------

  // the winner's headline, 56 px display, about 8 letters a line: max 12, no word over 8 letters
  verdictWin: [
    "Spoils!",
    "Victory!",
    "Yours!",
    "Nailed it!",
    "Winner!",
    "Triumph!",
    "Champion!",
    "Glory!",
    "Score!",
    "Sweet!",
    "Ta-da!",
    "Mine now!",
    "Huzzah!",
    "Bravo!",
    "Smashed it!",
    "Hooray!",
    "Jackpot!",
    "Sleighed it!",
    "Legend!",
    "Too good!",
  ],

  // the loser's headline, the same size: max 12, no word over 8 letters
  verdictLose: [
    "Ouch.",
    "Oof.",
    "Drat.",
    "Rats.",
    "Nooo.",
    "Not today.",
    "So close.",
    "Bah.",
    "Next time.",
    "Blast.",
    "Well then.",
    "Gutted.",
    "Welp.",
    "Shucks.",
    "Humbug.",
    "Oh dear.",
    "Plot twist.",
    "Unlucky.",
    "Alas.",
    "Hmph.",
  ],

  // the chip under the winner's headline, cheeky but kind, a 12 px pill on one line: max 36
  verdictWinChip: [
    "Cry about it.",
    "Too easy. (Kidding. Mostly.)",
    "Take a bow.",
    "Act humble. Go on, try.",
    "Gloat responsibly.",
    "Wave to your fans.",
    "Pretend it was hard.",
    "Smile for the room.",
    "Victory lap optional.",
    "That's how it's done.",
    "Let them have the next one.",
    "Remember this feeling.",
    "Hold it up high.",
    "Humble brag allowed.",
    "Not bad. Not bad at all.",
    "Wear it with pride.",
    "They'll be back. Enjoy it.",
    "Bask in it. Briefly.",
    "Was there ever any doubt?",
    "Mic drop. (Gently.)",
  ],

  // the chip under the loser's headline when a Reindeer Reprisal follows (`reprisalAllowed` in core/rules.ts
  // and the Reprisal has a target the loser can afford, as core/duel.ts decides): max 36. The loser may be the
  // challenger (who had no gift), so no line says "your gift was taken".
  verdictLoseChip: [
    "Lose with grace? Never. Kick back.",
    "Strike back. You've earned it.",
    "Revenge is on the menu.",
    "It's not over yet.",
    "Dust off. Hit back.",
    "Pick a target. Make it count.",
    "Down, not out.",
    "Time for a Reindeer Reprisal.",
    "Get even. Pick a gift.",
    "One more swing at it.",
    "Plenty of other gifts. Go get one.",
    "Grudge unlocked.",
    "Shake it off. Then strike.",
    "The reindeer have your back.",
    "A comeback is one tap away.",
    "Antlers out. Hit back.",
    "The party isn't done with you.",
    "Payback time. Choose wisely.",
    "Sulk later. Strike now.",
    "Your Reprisal awaits.",
  ],

  // ADDED: the same chip when no Reprisal follows (a yield duel, a Misfit duel, a Gambit, a tiebreak, the
  // Reprisal depth reached, or no target / none affordable). Today the modal shows the Reprisal line for
  // every loss, which promises a Reprisal that never comes: max 36
  verdictLoseNoReprisal: [
    "Lose with grace. Just this once.",
    "Shake it off.",
    "Chin up. Next turn.",
    "Brave try.",
    "Good fight, though.",
    "You'll get the next one.",
    "Applause for effort.",
    "Graceful in defeat. Look at you.",
    "Win some, lose some.",
    "Hold your head high.",
    "Comeback loading...",
    "Bow out with style.",
    "Character building.",
    "That one stung. Onward.",
    "Rematch? Later.",
    "It happens to the best.",
    "Smile anyway.",
    "Shake hands. Be the bigger elf.",
    "Noted. Moving on.",
  ],

  // --- a mini-game's ending on a phone (ui/CeremonyCard.tsx MINE), a 30 px pill ---------------------

  // you won: max 18
  gameWon: [
    "You won!",
    "You did it!",
    "You're the champ!",
    "Top marks!",
    "You crushed it!",
    "That's a win!",
    "Big win!",
    "Unstoppable!",
    "Winning!",
    "Well played!",
    "You're on fire!",
    "What a win!",
    "Gold star!",
    "You took it!",
    "Hero of the hour!",
    "Masterful!",
    "Way to go!",
    "Victorious!",
    "Elf-level skill!",
    "All yours!",
  ],

  // you lost: max 18
  gameLost: [
    "Not this time.",
    "Close one!",
    "Next one's yours!",
    "Not your round.",
    "Good effort!",
    "Almost had it!",
    "Fun, though!",
    "Brave attempt!",
    "Ah, well.",
    "Better luck soon!",
    "Fought well!",
    "Valiant try!",
    "That stung!",
    "Respectable!",
    "They got this one.",
    "Good game!",
    "You'll be back!",
    "Lost with style!",
    "Not quite!",
  ],

  // you were not caught / not the loser (mine 'safe'): max 18
  gameMadeIt: [
    "You made it!",
    "Safe!",
    "Survived!",
    "Still standing!",
    "All clear!",
    "Off the hook!",
    "Dodged it!",
    "In one piece!",
    "Made it through!",
    "Narrow escape!",
    "Unscathed!",
    "Clean getaway!",
  ],

  // no winner (mine 'level'; also the headline core/minigames/ceremony.ts gives a tie): max 18
  tooClose: [
    "Too close to call!",
    "Honours even!",
    "A tie!",
    "Neck and neck!",
    "No clear winner!",
    "All square!",
    "Even stevens!",
    "Photo finish!",
    "Deadlock!",
    "Can't split them!",
    "Dead heat!",
    "Stalemate!",
  ],

  // --- after a practice round (ui/Briefing.tsx, b.real) --------------------------------------------

  // the title (the app puts the game's icon before it), 30 px on a phone, may take two lines: max 20
  nowForReal: [
    "Now for real!",
    "This one counts!",
    "For real this time!",
    "Practice is over!",
    "Here's the real one!",
    "The real deal!",
    "Warm-up's done!",
    "Eyes on the prize!",
    "Real stakes now!",
    "This is it!",
    "No more do-overs!",
    "Now it matters!",
  ],

  // the kicker above it, 14 px capitals in a pill: max 24
  thatWasPractice: [
    "That was practice",
    "Practice over",
    "Warm-up complete",
    "Just the rehearsal",
    "That one didn't count",
    "Nothing lost there",
    "Training wheels off",
    "The trial run's done",
    "Practice makes ready",
    "Fingers warmed up",
    "Limbered up",
    "Okay, you've got it",
  ],

  // --- the lobby ------------------------------------------------------------------------------------

  // the shared screen's roster before anyone joins (host/TvScenes.tsx LobbyScene): max 40
  lobbyWaitingTv: [
    "Waiting for the first phone...",
    "First to scan gets bragging rights...",
    "Who will join first?",
    "The first phone in sets the tone...",
    "The room is empty. For now.",
    "Waiting for a brave first player...",
    "Seats are open. Scan to join...",
    "No one yet. Point a phone at the code...",
  ],

  // the phone's lineup when it is empty (player/StatusCard.tsx Lobby). Note: the lineup lists every
  // player including this one, so today the line almost never shows: max 30
  lobbyJustYou: [
    "Just you so far...",
    "Holding the fort alone...",
    "You're first! Others soon...",
    "A party of one, for now...",
    "Waiting for company...",
    "Just you. Others on the way...",
    "Nobody else yet...",
    "Solo for now...",
  ],

  // the phone's lobby, under the lineup: max 50
  lobbyWaitingHost: [
    "Waiting for the host to start...",
    "The host starts the game when everyone's in...",
    "Waiting on the host. Stretch your bidding finger.",
    "Waiting for the host to kick things off...",
    "All set. The host will start soon...",
    "Waiting for the host's go...",
    "The host has the big button. Waiting...",
    "Waiting for the host. Eye up the gift pile...",
  ],

  // three beats (the phone's lobby, player/StatusCard.tsx; the console's lobby hero, host/TurnPanel.tsx): max 48
  lobbyTagline: [
    "High stakes. Low blows. Questionable gifts.",
    "Sealed bids. Open grudges. Wrapped surprises.",
    "Big bids. Bold duels. Baffling presents.",
    "Secret bids. Public duels. Suspicious socks.",
    "Bid sweetly. Duel fiercely. Regift freely.",
    "Chips down. Gloves off. Bows on.",
    "Wrapped up. Fought over. Taken home.",
    "Small chips. Big feelings. Odd gifts.",
  ],

  // --- AI Art Critic on the shared screen (host/TvScenes.tsx DrawOffScene) ------------------------------

  // a moment before the Draw Off has its state (a SpotScene title): max 40
  drawOffSharpening: [
    "Sharpening the pencils...",
    "Laying out the paper...",
    "Waking up the AI Art Critic...",
    "Dusting off the easel...",
    "Mixing the paints...",
    "Setting up the gallery...",
    "The critic is polishing its monocle...",
    "Clearing the canvas...",
  ],

  // while the critic judges: what it is doing now, in this order, each with one of the lines below after it
  // (pick.ts `criticLine`; the shared screen, the console and the phone): max 40
  drawOffStages: [
    "The critic is reviewing...",
    "The critic is contemplating...",
    "The critic is critiquing...",
  ],

  // ...and what comes between and after those, for as long as the wait lasts: max 40
  drawOffJudging: [
    "The AI Art Critic is judging...",
    "The critic is studying every line...",
    "The AI Art Critic is squinting...",
    "The critic hmms thoughtfully...",
    "The AI Art Critic is forming opinions...",
    "The critic is choosing its words...",
    "The AI Art Critic tilts its head...",
    "The critic is comparing masterpieces...",
    "The AI Art Critic is deep in thought...",
    "One critic, two drawings, a decision...",
    "The critic is looking for meaning...",
    "The critic is weighing it all up...",
  ],

  // --- one player deciding on the shared screen (host/TvStage.tsx) ----------------------------------

  // Misfit Lottery, Path A: picking a gift to steal ('endgame_steal_select'): max 30 besides {name}
  stealTitle: [
    "{name} is stealing!",
    "{name} is on the prowl!",
    "{name} is gift shopping!",
    "{name} is going for it!",
    "{name} picks a target!",
    "{name} is coming for a gift!",
    "{name} eyes the loot!",
    "{name} sizes up the gifts!",
    "{name} is making a move!",
    "{name} is plotting a heist!",
    "{name} takes aim at a gift!",
  ],

  // a Reindeer Reprisal: the loser may challenge another gift, or let it go ('reprisal'): max 30 besides {name}
  reprisalTitle: [
    "{name} may strike back!",
    "{name} wants revenge!",
    "{name} won't take that lying down!",
    "{name} is out for payback!",
    "{name} gets a comeback chance!",
    "{name} lowers the antlers!",
    "{name} isn't done yet!",
    "{name} has a score to settle!",
    "{name} plots a Reprisal!",
    "{name} may kick back!",
    "{name} gets a second swing!",
    "{name} eyes a new target!",
  ],

  // the opener yields: the top two duel each other ('yield_pending', under "THE OPENER YIELDS"): max 30 besides {name}
  yieldTitle: [
    "{name} steps aside",
    "{name} lets them fight it out",
    "{name} sits this one out",
    "{name} lets them settle it",
    "{name} bows out",
    "{name} grabs the popcorn",
    "{name} passes the fight on",
    "{name} yields the floor",
    "{name} leaves it to these two",
    "{name} watches from the side",
    "{name} steps out of the ring",
    "{name} chooses peace",
  ],

  // --- the end of the night (shared screen host/TvScenes.tsx EndedScene; console TurnPanel finalTally) -----

  // the big sticker: max 20
  finalKicker: [
    "Final verdict",
    "Game over",
    "The final word",
    "Case closed",
    "Final tally",
    "Party's end",
    "The standings",
    "And that's that",
  ],

  // the shared screen's headline (the console's is "Who got what."): max 26
  finalTitle: [
    "That's the party!",
    "What a party!",
    "Every gift found a home!",
    "The dust has settled!",
    "Truce declared!",
    "The sack is empty!",
    "Until next year!",
    "Duels done, gifts home!",
  ],

  // under it (the shared screen; the phone's Final card and the console say it with "!"): max 56
  thanks: [
    "Thanks for playing YuleDuel.",
    "Thanks for playing. Same time next year?",
    "Thanks for playing YuleDuel. No hard feelings.",
    "Thanks for playing! Be kind to the new owners.",
    "Thanks for playing YuleDuel. Hug your gift.",
    "Thanks for playing YuleDuel. Regift wisely.",
    "Thanks for playing YuleDuel. Grudges expire at midnight.",
    "YuleDuel thanks you. So does your gift.",
  ],

  // --- the site and the connection ------------------------------------------------------------------

  // the 404 page's heading (web/public/404.html, today "This page is not here"; a static page under the
  // CSP, so rotating it needs a script file of its own): max 32
  notFound: [
    "This page is not here",
    "This page got re-gifted",
    "Lost in the wrapping paper",
    "Nothing under this tree",
    "This page is missing",
    "This page wandered off",
    "Not in Santa's sack",
    "No page, just tissue paper",
  ],

  // the strip while a screen has lost the room (ui/ConnectionBanner.tsx, once loaded; "Connecting to the
  // game..." before that stays as it is). Calm and clear: every line says it is reconnecting and that taps
  // still count: max 80
  reconnecting: [
    "Reconnecting... anything you tap now goes through once you are back.",
    "Reconnecting... your taps are saved and go through when you are back.",
    "Lost the room for a moment. Reconnecting... your taps will still count.",
    "Reconnecting... hang on, anything you tap now is kept.",
    "Finding the room again... taps made now go through once you are back.",
    "Reconnecting... no need to tap twice, it all goes through when you are back.",
    "One moment, reconnecting... what you tap now is not lost.",
    "Reconnecting to the room... keep going, your taps are queued.",
  ],
} as const satisfies Record<string, readonly string[]>;

export type ScreenSpot = keyof typeof SCREEN_LINES;

/** The end-of-night awards (core/recap.ts `AwardId`): four blurbs each, the fact plainly, then a wink.
 *  {n} is the number the award is about:
 *    duel_champ    duels won (1 or more)         crystal_ball  duels called right (2 or more)
 *    party_star    Party points from the games (1 or more)
 *    naughty_list  no number (the gift with the highest naughty level)
 *    brawler       duels fought (2 or more)      big_spender   no number (fewest chips left, may be 0)
 *    good_sport    duels lost (2 or more)        silent_night  no number (the only one with no duel)
 *    deep_pockets  chips left (1 or more)
 *  A count that can be 1 is never followed by a noun ("Duel wins: {n}."). */
export const AWARD_BLURBS: Record<string, readonly string[]> = {
  duel_champ: [
    "Duel wins: {n}. Undefeated in spirit, too.",
    "Most duels won ({n}). The ring misses them already.",
    "Top of the duel table with {n}. Gloves retired, for now.",
    "{n} in the win column. Nobody else came close.",
  ],
  crystal_ball: [
    "Called {n} duels right. Suspiciously right.",
    "{n} correct calls. Should we be worried?",
    "Picked the winner {n} times. Fortune-telling booth opens next year.",
    "{n} duels predicted. The crystal ball says: told you so.",
  ],
  party_star: [
    "Party points from the mini-games: {n}. Pure party energy.",
    "Most Party points of the party: {n}. Bring them to every party.",
    "Top scorer in the party games, with {n}. Confetti follows them around.",
    "Party point tally: {n}. Somebody stretched before coming.",
  ],
  naughty_list: [
    "Took home the most fought-over gift. Worth every duel.",
    "Went home with the gift everyone wanted. Watch your back.",
    "Holds the naughtiest gift in the room. Santa has notes.",
    "Their gift has the most duels behind it. Wear it proudly.",
  ],
  brawler: [
    "Fought {n} duels. Rested zero.",
    "{n} duels fought. Somebody loves a scrap.",
    "Stepped into the ring {n} times. Practically lives there.",
    "In {n} duels. Never far from the action.",
  ],
  big_spender: [
    "Fewest chips left at the table. Every chip went to work.",
    "Left the fewest chips behind. Chips are for spending, after all.",
    "Emptied the stocking further than anyone. No regrets.",
    "Ended with the fewest chips. Bid now, think later.",
  ],
  good_sport: [
    "Lost {n} duels and kept on smiling.",
    "{n} duels lost, zero sulks.",
    "Came back after {n} losing duels. Grit, wrapped in tinsel.",
    "Lost {n} duels, won the room's respect.",
  ],
  silent_night: [
    "Not one duel all game. Peaceful, or plotting?",
    "Fought no duels at all. A master of quiet.",
    "The only one with zero duels. Calm as a snowfall.",
    "Sat out every duel. Somebody had to keep the peace.",
  ],
  deep_pockets: [
    "Most chips left: {n}. They win nothing, but they look lovely.",
    "Chips left: {n}, the most at the table. Saving for next year?",
    "Kept the most chips: {n}. Thrifty, or just shy?",
    "Biggest stack at the end: {n}. Count them twice.",
  ],
};

/** A bonus round's line under the words BONUS ROUND, on the shared screen and the phones (ui/BonusBanner.tsx), another each round: max 40. */
export const BONUS_CHEEK = [
  "No gift. No chips. Just bragging rights.",
  "All of the glory. None of the socks.",
  "Your gifts are safe. Your pride isn't.",
  "Free points. Terms and elbows apply.",
] as const;
