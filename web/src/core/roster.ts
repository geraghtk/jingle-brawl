// Who plays a mini-game that holds fewer people than the table has. The people it is about (the duelists, the
// tied bidders) always play; the other places go to whoever has sat out the most games so far tonight, people
// before bots, so over a night everyone plays about as often. Everyone else watches, and can back a duelist.
import type { Tx } from './tx';
import type { Game, PlayerId } from './types';

/** A steady number for a string (FNV-1a): ties are split by it, so a pick needs no dice and replays the same. */
function mix(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}

/** The people at the table whose phones are here, plus `must` (they play whatever their phone is doing). */
export function atTable(game: Game, must: PlayerId[]): PlayerId[] {
  return [...new Set([...must, ...Object.keys(game.players || {}).filter((id) => game.players![id].connected !== false)])];
}

/** The players of a game that holds `max`: null when the whole table fits (or the game has no limit). */
export function fairRoster(game: Game, must: PlayerId[], max: number | undefined): PlayerId[] | null {
  const table = atTable(game, must);
  if (!max || table.length <= max) return null;
  const sat = game.satOut || {};
  const salt = `${Object.values(sat).reduce((a, b) => a + b, 0)}|${game.currentTurn?.giftId ?? game.currentTurn?.misfitId ?? ''}`;
  const bot = (id: PlayerId) => (game.players?.[id]?.isBot ? 1 : 0);
  const rest = table.filter((id) => !must.includes(id))
    .sort((a, b) => bot(a) - bot(b) || (sat[b] || 0) - (sat[a] || 0) || mix(a + salt) - mix(b + salt) || (a < b ? -1 : 1));
  return [...must, ...rest.slice(0, Math.max(0, max - must.length))];
}

/** A game with a roster is starting: everyone at the table who is not on it has sat one more out. */
export function recordSatOut(tx: Tx, roster: PlayerId[]): void {
  for (const id of atTable(tx.game, [])) if (!roster.includes(id)) tx.set(`satOut/${id}`, (tx.game.satOut?.[id] || 0) + 1);
}
