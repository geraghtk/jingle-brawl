// How each game plays when the party is apart, on a video call. One table for every kind of game (the six
// runtime games, the two party games, AI Art Critic and the room duels by name), because the question is the
// same for all of them: where do the players' eyes have to be? A definition's `compatibility.environments`
// cannot answer it: every game lists 'remote' there, and it says nothing of a shared screen seen late
// through a call. Setup's remote preset and the Play anywhere guide (web/public/play-anywhere.html, held to
// this table by ui/guide.test.ts) both read it.

/**
 * - `fine`: plays through one shared call (everything that matters is on the phone, or nothing is in a hurry).
 * - `own-screen`: you react to what the shared screen shows, so a call's 0.3 to 1 s of delay spoils it;
 *   fine when each home opens its own shared screen (that one runs live, on the room's clock).
 * - `room`: needs the players in the same room (a room duel you cannot do on camera).
 */
export type RemoteFitness = 'fine' | 'own-screen' | 'room';

export interface RemoteGame { id: string; label: string; remote: RemoteFitness; why: string }

/** Every in-app game, in the order the rules pages list them. */
export const REMOTE_GAMES: RemoteGame[] = [
  { id: 'pass_the_gremlin', label: 'Pass the Gremlin', remote: 'fine', why: 'Everything happens on the phones.' },
  { id: 'reindeer_ring_toss', label: 'Reindeer Ring Toss', remote: 'own-screen', why: 'You aim by watching your rings land on the shared screen; through a call you see them land late.' },
  { id: 'gift_conveyor', label: 'Some Assembly Required', remote: 'fine', why: 'Your phone shows your own station; the shared screen only keeps score.' },
  { id: 'nutcracker_knockout', label: 'Nutcracker Knockout', remote: 'own-screen', why: 'You block and dodge what you see coming on the shared screen.' },
  { id: 'mecha_santa', label: 'Mecha Santa Mayhem', remote: 'own-screen', why: 'Each press is timed to the robot on the shared screen.' },
  { id: 'elf_tower_wars', label: 'Elf Snowball Chaos', remote: 'own-screen', why: 'You run to meet the toys you see coming down the street on the shared screen.' },
  { id: 'north_pole_snowboard_cross', label: 'North Pole Snowboard Cross', remote: 'own-screen', why: 'You steer by watching your rider on the shared screen.' },
  { id: 'sketch_off', label: 'Sketch-Off', remote: 'fine', why: 'You draw and vote on your phone.' },
  { id: 'whack_elf', label: 'Whack-an-Elf', remote: 'fine', why: 'The elves pop up on your own phone.' },
  { id: 'draw_off', label: 'AI Art Critic', remote: 'fine', why: 'The two duellists draw on their phones, or on paper.' },
];

/** A duel played in the room, as Setup lists it: how it is won (said when it comes up), and whether a camera can
 *  show it and the host can judge it. */
export interface RoomGame { name: string; remote: RemoteFitness; why: string; how: string }

/** The room duels Setup ticks by default. */
export const ROOM_GAMES: RoomGame[] = [
  { name: 'Rock, Paper, Scissors', remote: 'fine', why: 'Both hands go up to the camera on "shoot".', how: 'Best of three.' },
  { name: 'Thumb War', remote: 'room', why: 'Two hands have to hold each other.', how: 'Pin the other thumb for a count of three.' },
  { name: 'Staring Contest', remote: 'fine', why: 'Stare into the camera.', how: 'First to blink or laugh loses.' },
  { name: 'Odds & Evens', remote: 'fine', why: 'Fingers up to the camera on the count.', how: 'Throw fingers. An odd or even total wins.' },
  { name: 'Arm Wrestle', remote: 'room', why: 'Two arms have to meet.', how: 'Elbows down. First hand to the table loses.' },
  { name: 'Rhyme Battle', remote: 'fine', why: 'All talking.', how: 'Trade rhyming lines. First to stall loses.' },
];
/** More room duels Setup offers, unticked. */
export const MORE_ROOM_GAMES: RoomGame[] = [
  { name: 'Tongue Twister', remote: 'fine', why: 'All talking.', how: 'First to fluff the twister loses.' },
  { name: 'Dance-Off', remote: 'fine', why: 'Dance at the camera.', how: 'Ten seconds each. The loudest cheer wins.' },
  { name: 'Trivia Showdown', remote: 'fine', why: 'All talking.', how: 'The host asks. First right answer wins.' },
  { name: 'Paper Plane Throw', remote: 'room', why: 'Two planes have to fly in the same room.', how: 'One sheet each. The longest flight wins.' },
];

/** The room duels that work on camera. */
/** Ideas for more games in the room, by type: props, a minute, and a room that watches. None is on unless the
 *  host ticks it. `need` is what has to be in the house; `how` shows under the game's name when it comes up. */
export type RoomIdeaKind = 'minute' | 'toss' | 'steady' | 'race' | 'daft';
/** `tested`: one the owner has played at a party with a thing that has to be bought (Setup lists these apart, as
 *  "Party tested"); `shop`: where to get that thing (a link a host can follow; nothing is sold here). */
export interface RoomIdea extends RoomGame { kind: RoomIdeaKind; need: string; tested?: boolean; shop?: { label: string; url: string } }
export const ROOM_IDEA_KINDS: { kind: RoomIdeaKind; label: string; pattern: string }[] = [
  { kind: 'minute', label: 'One-minute challenges', pattern: 'A silly task against the clock.' },
  { kind: 'toss', label: 'Toss and aim', pattern: 'Take turns. Most hits wins.' },
  { kind: 'steady', label: 'Steady hands', pattern: 'Whoever brings it down loses.' },
  { kind: 'race', label: 'Same thing, race', pattern: 'The same task each. First done wins.' },
  { kind: 'daft', label: 'Daft and physical', pattern: 'Something tied on, and the room laughing.' },
];
export const ROOM_IDEAS: RoomIdea[] = [
  { kind: 'minute', name: 'Cup Stack', need: 'Six plastic cups each', remote: 'fine', why: 'Each stacks at their own camera, with their own cups.', how: 'Stack a pyramid, then unstack it. Fastest wins.' },
  { kind: 'minute', name: 'Cookie Face', need: 'A biscuit each', remote: 'fine', why: 'Faces to the camera.', how: 'Forehead to mouth, no hands. First to eat it wins.' },
  { kind: 'minute', name: 'Candy Cane Hook', need: 'A pile of candy canes', remote: 'room', why: 'One pile of canes between the two.', how: 'One cane in your teeth. Most canes hooked in a minute wins.' },
  { kind: 'minute', name: 'Wrap It', need: 'Two boxes, paper, tape and mittens', remote: 'room', why: 'The room has to see both parcels.', how: 'Wrap a box wearing mittens. The room picks the neater one.' },
  { kind: 'toss', name: 'Antler Ring Toss', need: 'Inflatable antlers and rings', tested: true, shop: { label: 'Get the antlers', url: 'https://www.amazon.com/dp/B07YR3ZZSF' }, remote: 'room', why: 'Somebody has to wear the antlers.', how: 'Five rings each at the antlers. Most ringed wins.' },
  { kind: 'steady', name: 'Magnetic Soccer', need: 'A magnetic soccer set', tested: true, shop: { label: 'Get the game', url: 'https://www.amazon.com/dp/B0HF3N9F2B' }, remote: 'room', why: 'One ring of rope and one set of magnets between the two.', how: 'Place magnets in the ring. First out of magnets wins.' },
  { kind: 'daft', name: 'Robot Rumble', need: 'Two fighting robots', tested: true, shop: { label: 'Get the robots', url: 'https://www.amazon.com/dp/B0DJF61QPN' }, remote: 'room', why: 'The two robots fight in one ring.', how: 'A robot each. Pop the other one. Best of three.' },
  { kind: 'minute', name: 'One-Minute Challenge', need: 'A box of challenge cards', tested: true, shop: { label: 'Get the cards', url: 'https://www.amazon.com/dp/B095J8X1VF' }, remote: 'room', why: 'One box of cards and bits between the two.', how: 'Draw a card. Both do it. Best at it wins.' },
  { kind: 'toss', name: 'Sock in the Stocking', need: 'Rolled socks and a stocking or a bucket', remote: 'room', why: 'One target between the two.', how: 'Five throws each. Most in wins.' },
  { kind: 'toss', name: 'Snowball in a Cup', need: 'Ping-pong balls and a cup', remote: 'room', why: 'One cup between the two.', how: 'Five bounces each. Most in the cup wins.' },
  { kind: 'steady', name: 'Speed Block Tower', need: 'A tower of stacking blocks', remote: 'room', why: 'One tower between the two.', how: 'Five seconds a turn to pull a block. Topple it and you lose.' },
  { kind: 'steady', name: 'Wobbly Tower', need: 'Blocks and something that rocks', remote: 'room', why: 'One tower between the two.', how: 'Take turns adding a block. Knock it over and you lose.' },
  { kind: 'steady', name: 'Balance Tower', need: 'A balance stacking game', tested: true, shop: { label: 'Get the game', url: 'https://www.amazon.com/dp/B0H94MMMPD' }, remote: 'room', why: 'One tower between the two.', how: 'Draw a card, add that block. Topple it and you lose.' },
  { kind: 'steady', name: 'Card House', need: 'A pack of cards each', remote: 'fine', why: 'Each builds at their own camera.', how: 'One minute. The taller house still standing wins.' },
  { kind: 'race', name: 'Tiny Puzzle Race', need: 'Two small puzzles the same', remote: 'room', why: 'Both need the same puzzle.', how: 'The same puzzle each. First to finish wins.' },
  { kind: 'race', name: 'Untangle the Lights', need: 'Two tangled strings of lights', remote: 'room', why: 'Both need a tangle as bad as the other.', how: 'First to lay theirs out straight wins.' },
  { kind: 'race', name: 'Sweet Sort', need: 'A bowl of mixed sweets each', remote: 'fine', why: 'Each sorts at their own camera.', how: 'Sort them by colour. First with tidy piles wins.' },
  { kind: 'daft', name: 'Tail Hook', need: 'A tail on a belt and rings on the floor', remote: 'room', why: 'The room has to see it to believe it.', how: 'Hook rings off the floor with your tail. Most in a minute wins.' },
  { kind: 'daft', name: 'Snowman Roll', need: 'Two rolls of paper and two helpers', remote: 'room', why: 'Each needs a helper to wrap.', how: 'Wrap your helper as a snowman. The room picks the best.' },
];

/** Things a house may have, as Setup asks for them ("What have you got handy?"), and the room games each needs: a
 *  game is ticked once everything it needs is. */
export const HANDY: { id: string; label: string }[] = [
  { id: 'paper', label: 'Paper' }, { id: 'cups', label: 'Plastic cups' }, { id: 'balls', label: 'Ping-pong balls' },
  { id: 'socks', label: 'Socks' }, { id: 'cards', label: 'Two packs of cards' }, { id: 'blocks', label: 'Building blocks' },
  { id: 'biscuits', label: 'Cookies' }, { id: 'sweets', label: 'Mixed sweets' }, { id: 'canes', label: 'Candy canes' },
  { id: 'wrap', label: 'Wrapping paper and tape' }, { id: 'lights', label: 'String lights' }, { id: 'rolls', label: 'Toilet rolls' },
];
export const HANDY_GAMES: Record<string, string[]> = {
  'Paper Plane Throw': ['paper'], 'Cup Stack': ['cups'], 'Snowball in a Cup': ['cups', 'balls'], 'Sock in the Stocking': ['socks'],
  'Card House': ['cards'], 'Speed Block Tower': ['blocks'], 'Wobbly Tower': ['blocks'], 'Cookie Face': ['biscuits'],
  'Sweet Sort': ['sweets'], 'Candy Cane Hook': ['canes'], 'Wrap It': ['wrap'], 'Untangle the Lights': ['lights'], 'Snowman Roll': ['rolls'],
};
/** The room games that can be played with these things. */
export const gamesWith = (things: string[]): string[] => Object.keys(HANDY_GAMES).filter((g) => HANDY_GAMES[g].every((x) => things.includes(x)));

export const ON_CAMERA_ROOM_GAMES: string[] = ROOM_GAMES.filter((g) => g.remote === 'fine').map((g) => g.name);

/** How an in-app game plays apart; undefined for an id nobody has rated (a new game: see docs/MINIGAMES.md). */
export function remoteFitness(gameId: string): RemoteFitness | undefined {
  return REMOTE_GAMES.find((g) => g.id === gameId)?.remote;
}

const key = (name: string) => name.trim().toLowerCase();
/** One of Setup's own room duels by name (however the host typed it). */
export const roomSample = (name: string): RoomGame | undefined => [...ROOM_GAMES, ...MORE_ROOM_GAMES, ...ROOM_IDEAS].find((g) => key(g.name) === key(name));
/** How a room duel plays apart, by its name. A host's own game says so itself (`own`: settings.roomGames, where
 *  `call: false` means the same room only); undefined for one nobody has said anything about. */
export function roomGameFitness(name: string, own?: { name: string; call?: boolean }[] | null): RemoteFitness | undefined {
  const mine = (own || []).find((g) => key(g.name) === key(name));
  if (mine?.call != null) return mine.call ? 'fine' : 'room';
  return roomSample(name)?.remote;
}

/** An in-app game's name, for the preset's summary. */
export const remoteLabel = (gameId: string) => REMOTE_GAMES.find((g) => g.id === gameId)?.label ?? gameId;
