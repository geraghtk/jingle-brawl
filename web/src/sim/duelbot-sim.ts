// One person against the room's own bot in a game for two (the Game Lab, Try a Duel): a simulated person in one
// corner, and in the other the bot, played by the room's own rule (core/bots.ts `botMove`: it keeps the person's pace).
import { rng as makeRng } from '../core/rng';
import { apply, NOW, table } from '../core/testkit';
import { Tx } from '../core/tx';
import { arenaOf, startArena } from '../core/minigames/runtime';
import { playArena } from './arena-sim';
import type { Person } from './arena-sim';

export interface DuelBotRow { person: number; none: number; secs: number; botPresses: number }

export function duelBotGame(gameId: string, seed: number, who: Person) {
  let g = table(2);
  g.players!.p2 = { ...g.players!.p2, isBot: true };
  g.currentTurn = { phase: 'duel', challengerId: 'p1', defenderId: 'p2', pot: 2 };
  const r = makeRng(seed), dice = makeRng((seed * 2654435761) >>> 0 || 1);
  const tx = new Tx(g);
  const started = startArena(tx, gameId, { mode: 'direct_duel', participants: ['p1', 'p2'], duelists: ['p1', 'p2'] }, { now: NOW, rng: r });
  if (started.error) throw new Error(started.error);
  g = apply(g, tx.plan());
  const played = playArena(g, { ids: ['p1'], people: { p1: who }, teamOf: () => null, rng: r, who: dice, bots: ['p2'] });
  const a = arenaOf(played.game)!, res = a.result, w = res?.status === 'resolved' ? res.duel?.winningDuelistId : null;
  return { person: w === 'p1', none: !w, ms: played.now - NOW, ratio: (a.pressed?.p2 || 0) / Math.max(1, a.pressed?.p1 || 0) };
}
/** `n` games: how often the person wins, how often nobody does, the median length, and the bot's presses to the person's. */
export function duelBotRun(gameId: string, who: Person, n = 150): DuelBotRow {
  const all = Array.from({ length: n }, (_, i) => duelBotGame(gameId, i + 1, who));
  const secs = all.map((x) => x.ms / 1000).sort((x, y) => x - y)[Math.floor(n / 2)];
  return { person: all.filter((x) => x.person).length / n, none: all.filter((x) => x.none).length / n, secs, botPresses: all.reduce((s, x) => s + x.ratio, 0) / n };
}
export const duelBotLine = (label: string, r: DuelBotRow) => `${label.padEnd(40)} the person wins ${Math.round(r.person * 100)}%  no winner ${Math.round(r.none * 100)}% | ${Math.round(r.secs)} s | the bot presses ${r.botPresses.toFixed(2)} of the person's`;
