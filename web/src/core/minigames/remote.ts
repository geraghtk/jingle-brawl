// How each game plays when the party is apart, on a video call. One table for every kind of game (the six
// runtime games, the two party games, AI Draw Off and the room duels by name), because the question is the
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
  { id: 'gift_conveyor', label: 'The Great Gift Conveyor', remote: 'fine', why: 'Your phone shows your own station; the shared screen only keeps score.' },
  { id: 'nutcracker_knockout', label: 'Nutcracker Knockout', remote: 'own-screen', why: 'You block and dodge what you see coming on the shared screen.' },
  { id: 'mecha_santa', label: 'Mecha Santa Mayhem', remote: 'own-screen', why: 'Each press is timed to the robot on the shared screen.' },
  { id: 'elf_tower_wars', label: 'Elf Tower Wars', remote: 'own-screen', why: 'The snowball, shield and avalanche are timed to the march on the shared screen.' },
  { id: 'sketch_off', label: 'Sketch-Off', remote: 'fine', why: 'You draw and vote on your phone.' },
  { id: 'whack_elf', label: 'Whack-an-Elf', remote: 'fine', why: 'The elves pop up on your own phone.' },
  { id: 'draw_off', label: 'AI Draw Off', remote: 'fine', why: 'The two duellists draw on their phones.' },
];

/** The room duels Setup offers by default, and which of them a camera can show and the host can judge. */
export const ROOM_GAMES: { name: string; remote: RemoteFitness; why: string }[] = [
  { name: 'Rock, Paper, Scissors', remote: 'fine', why: 'Both hands go up to the camera on "shoot".' },
  { name: 'Thumb War', remote: 'room', why: 'Two hands have to hold each other.' },
  { name: 'Staring Contest', remote: 'fine', why: 'Stare into the camera.' },
  { name: 'Odds & Evens', remote: 'fine', why: 'Fingers up to the camera on the count.' },
  { name: 'Arm Wrestle', remote: 'room', why: 'Two arms have to meet.' },
  { name: 'Rhyme Battle', remote: 'fine', why: 'All talking.' },
];

/** The room duels that work on camera. */
export const ON_CAMERA_ROOM_GAMES: string[] = ROOM_GAMES.filter((g) => g.remote === 'fine').map((g) => g.name);

/** How an in-app game plays apart; undefined for an id nobody has rated (a new game: see docs/MINIGAMES.md). */
export function remoteFitness(gameId: string): RemoteFitness | undefined {
  return REMOTE_GAMES.find((g) => g.id === gameId)?.remote;
}

const key = (name: string) => name.trim().toLowerCase();
/** How a room duel plays apart, by its name as the host typed it; undefined for one of the host's own. */
export function roomGameFitness(name: string): RemoteFitness | undefined {
  return ROOM_GAMES.find((g) => key(g.name) === key(name))?.remote;
}

/** An in-app game's name, for the preset's summary. */
export const remoteLabel = (gameId: string) => REMOTE_GAMES.find((g) => g.id === gameId)?.label ?? gameId;
