// Some Assembly Required's words, in one place so they can be changed without touching the game: the toy kinds, the
// parts each is made of, and the tables a silly toy's name is made from. Pure (the server compiles it, and the
// screens read the same words). No em dashes: players read all of it.
//
// A silly toy's name (sillyName) is made from what it was meant to be and what went on it by mistake:
//   every part wrong                                   "A Bear, Allegedly"        ALLEGEDLY[meant]
//   the wrong parts are of two or more kinds           "The Train Wreck"          MUDDLE[meant]
//   one kind got in, and it got the top                "Sir Beep the Bear"        TITLE[that kind] + " the " + KIND_NAMES[meant]
//   one kind got in, the top is right                  "The Huggable Express"     "The " + ADJECTIVE[that kind] + " " + NICKNAME[meant]

export const KINDS = ['bear', 'robot', 'train', 'car'] as const;
export type ToyKind = (typeof KINDS)[number];

/** A kind in a word, on the order ("Bear"). */
export const KIND_NAMES: Record<ToyKind, string> = { bear: 'Bear', robot: 'Robot', train: 'Train', car: 'Car' };

/** The parts of each kind: base, body, top. */
export const PART_NAMES: Record<ToyKind, readonly [string, string, string]> = {
  bear: ['legs', 'tummy', 'head'],
  robot: ['tracks', 'chest', 'head'],
  train: ['plough', 'boiler', 'funnel'],
  car: ['wheels', 'body', 'roof'],
};

const NICKNAME: Record<ToyKind, string> = { bear: 'Teddy', robot: 'Bot', train: 'Express', car: 'Roadster' };
const TITLE: Record<ToyKind, string> = { bear: 'Cuddles', robot: 'Sir Beep', train: 'Lord Choo', car: 'Captain Honk' };
const ADJECTIVE: Record<ToyKind, string> = { bear: 'Huggable', robot: 'Clanky', train: 'Puffing', car: 'Zooming' };
const MUDDLE: Record<ToyKind, string> = { bear: 'The Muddled Teddy', robot: 'The Robot Jumble', train: 'The Train Wreck', car: 'The Car Pile-Up' };
const ALLEGEDLY: Record<ToyKind, string> = { bear: 'A Bear, Allegedly', robot: 'A Robot, Allegedly', train: 'A Train, Allegedly', car: 'A Car, Allegedly' };

/** What a toy is called when it was meant to be `meant` and got `fitted` (the kind of its base, body and top). */
export function sillyName(meant: number, fitted: readonly [number, number, number]): string {
  const m = KINDS[meant] ?? KINDS[0], wrong = [0, 1, 2].filter((k) => fitted[k] !== meant && KINDS[fitted[k]]);
  if (!wrong.length) return KIND_NAMES[m];
  if (wrong.length === 3) return ALLEGEDLY[m];
  const kinds = [...new Set(wrong.map((k) => fitted[k]))];
  if (kinds.length > 1) return MUDDLE[m];
  const got = KINDS[kinds[0]];
  return wrong.includes(2) ? `${TITLE[got]} the ${KIND_NAMES[m]}` : `The ${ADJECTIVE[got]} ${NICKNAME[m]}`;
}
