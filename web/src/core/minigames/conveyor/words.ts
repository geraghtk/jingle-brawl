// The Great Gift Conveyor's words, in one place so they can be changed without touching the game: the toy
// kinds, the piece each kind has at each station, and the tables a creature's name is made from. Pure (the
// server compiles it, and the screens read the same words). No em dashes: players read all of it.
//
// A creature's name (creatureName) is made from what it was meant to be and what went on it by mistake:
//   every piece wrong                    "A Bear, Allegedly"        ALLEGEDLY[meant]
//   the wrong pieces are of two or more kinds          MUDDLE[meant]   "The Train Wreck"
//   one kind got in, and it got the top  TITLE[that kind] + " the " + KIND_WORD[meant]   "Sir Beep the Bear"
//   one kind got in, the top is right    "The " + ADJECTIVE[that kind] + " " + NICKNAME[meant]   "The Huggable Express"
import type { ToyKind } from './conveyor';

/** A kind in a word: the tag on the toy ("BEAR"), and a button's "Bear head". */
export const KIND_NAMES: Record<ToyKind, string> = { bear: 'Bear', robot: 'Robot', train: 'Train', car: 'Car' };

/** The piece each kind has at each station, in belt order (base, body, sides, top). */
export const PIECE_NAMES: Record<ToyKind, readonly [string, string, string, string]> = {
  bear: ['legs', 'tummy', 'arms', 'head'],
  robot: ['tracks', 'chassis', 'claws', 'head'],
  train: ['wheels', 'boiler', 'pistons', 'funnel'],
  car: ['wheels', 'body', 'doors', 'roof'],
};

/** A station's sign (the stations never change: what fits there depends on the toy). */
export const STATION_NAMES = ['Base', 'Body', 'Sides', 'Top'] as const;

// --- a creature's name ---------------------------------------------------------------------------------

/** Who it was meant to be, after "the": "Sir Beep the Bear". */
export const KIND_WORD: Record<ToyKind, string> = { bear: 'Bear', robot: 'Robot', train: 'Train', car: 'Car' };
/** What it was meant to be, after an adjective: "The Huggable Express". */
export const NICKNAME: Record<ToyKind, string> = { bear: 'Teddy', robot: 'Bot', train: 'Express', car: 'Roadster' };
/** The kind that got its top on: a title. */
export const TITLE: Record<ToyKind, string> = { bear: 'Cuddles', robot: 'Sir Beep', train: 'Lord Choo', car: 'Captain Honk' };
/** The kind that got a piece on below the top: an adjective. */
export const ADJECTIVE: Record<ToyKind, string> = { bear: 'Huggable', robot: 'Clanky', train: 'Puffing', car: 'Zooming' };
/** Pieces of two or more other kinds on it. */
export const MUDDLE: Record<ToyKind, string> = { bear: 'The Muddled Teddy', robot: 'The Robot Jumble', train: 'The Train Wreck', car: 'The Car Pile-Up' };
/** Not one piece of what it was meant to be. */
export const ALLEGEDLY: Record<ToyKind, string> = { bear: 'A Bear, Allegedly', robot: 'A Robot, Allegedly', train: 'A Train, Allegedly', car: 'A Car, Allegedly' };
