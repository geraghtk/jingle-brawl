// How names and counts read in words, shared by the rules' event text and every screen. Pure: no DOM, no React.
import type { Game, PlayerId } from './types';

/** The player's name, or `fallback` when there is no such player (or they have no name). Each caller keeps its own fallback. */
export function nameOf(game: Game, id: PlayerId | null | undefined, fallback = 'Someone'): string {
  return (id && game.players?.[id]?.name) || fallback;
}

/** `n chip` for one, `n chips` otherwise. */
export function chipWord(n: number): string {
  return `${n} chip${n === 1 ? '' : 's'}`;
}

/** A gift's name in a sentence: "the Fuzzy socks", but "A hand-knitted jumper" keeps the article it came with. */
export const theGift = (name: string) => (/^(a|an|the|some|my|our)\s/i.test(name.trim()) ? name.trim() : `the ${name.trim()}`);

/** "Alice", "Alice and Bob", "Alice, Bob and Cara". */
export function nameList(names: string[]): string {
  if (names.length <= 1) return names[0] || '';
  return `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}`;
}
