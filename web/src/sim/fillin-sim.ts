// A short team with its bot against a full team of people, in any team game: simulated people on both teams, and on
// the short team the room's own bot, played by the room's own rule (core/bots.ts `botMove`).
import { rng as makeRng } from '../core/rng';
import { apply, NOW, table } from '../core/testkit';
import { Tx } from '../core/tx';
import { assignTeams } from '../core/minigames/engines/teams';
import { arenaOf, startArena } from '../core/minigames/runtime';
import type { PlayerId } from '../core/types';
import { PEOPLE, playArena, TABLES } from './arena-sim';
import type { Person } from './arena-sim';

export type FillRow = { short: number; games: number; none: number; secs: number; botShare: number };
export type Who = (place: number) => Person;

/** One game: `people` a side on the full team, one fewer and the bot on the other (`shortIsA`). True when the short team won. */
export function fillGame(gameId: string, full: number, shortIsA: boolean, seed: number, who: Who, missing = full - 1) {
  const sizes: [number, number] = shortIsA ? [full - 1, full] : [full, full - 1];
  let g = table(sizes[0] + sizes[1]);
  g.currentTurn = { phase: 'duel', challengerId: 'p1', defenderId: 'p2', pot: 2 };
  const ids = Object.keys(g.players!), rest = ids.slice(2);
  const teams: [PlayerId[], PlayerId[]] = [['p1', ...rest.slice(0, sizes[0] - 1)], ['p2', ...rest.slice(sizes[0] - 1)]];
  const teamOf = (id: PlayerId): 0 | 1 => (teams[0].includes(id) ? 0 : 1);
  // both teams are the same people in the same places, but for the one the short team is missing: `missing`, a
  // different place each game, so the bot stands in for everyone at the table in turn (and not always the child)
  const shortTeam = shortIsA ? 0 : 1;
  const placeOf = (id: PlayerId) => { const t = teamOf(id), i = teams[t].indexOf(id); return t === shortTeam && i >= missing ? i + 1 : i; };
  const people = Object.fromEntries(ids.map((id) => [id, who(placeOf(id))]));
  const config = { teams: { ...assignTeams(['p1', 'p2'], ids, makeRng(1)), teams: [{ teamId: 'A', captainId: 'p1', memberIds: teams[0] }, { teamId: 'B', captainId: 'p2', memberIds: teams[1] }] } };
  const r = makeRng(seed), dice = makeRng((seed * 2654435761) >>> 0 || 1);
  const tx = new Tx(g);
  const cap = shortIsA ? 'p1' : 'p2';
  const started = startArena(tx, gameId, { mode: 'captain_teams', participants: ids, duelists: ['p1', 'p2'], config, fill: cap }, { now: NOW, rng: r });
  if (started.error) throw new Error(started.error);
  g = apply(g, tx.plan());
  const bot = arenaOf(g)!.fill!.bot!.id;
  const played = playArena(g, { ids, people, teamOf, rng: r, who: dice, bots: [bot] });
  const a = arenaOf(played.game)!, res = a.result, w = res?.status === 'resolved' ? res.duel?.winningDuelistId : null;
  const total = ids.reduce((s, id) => s + (a.pressed?.[id] || 0), 0) / ids.length;
  return { shortWon: w === cap, none: !w, ms: played.now - NOW, botShare: total ? (a.pressed?.[bot] || 0) / total : 0 };
}
/** `n` games, the short team at either end by turns. */
export function fillRun(gameId: string, full: number, who: Who, n = 150): FillRow {
  const N = n;
  const all = Array.from({ length: N }, (_, i) => fillGame(gameId, full, i % 2 === 0, i + 1, who, Math.floor(i / 2) % full));
  const secs = all.map((x) => x.ms / 1000).sort((x, y) => x - y)[Math.floor(N / 2)];
  return { short: all.filter((x) => x.shortWon).length / N, games: N, none: all.filter((x) => x.none).length / N, secs, botShare: all.reduce((s, x) => s + x.botShare, 0) / N };
}
export const atTable = (name: keyof typeof TABLES): Who => (place) => PEOPLE[TABLES[name][place % TABLES[name].length]];
export const fillLine = (label: string, r: FillRow) => `${label.padEnd(44)} short team wins ${Math.round(r.short * 100)}%  host ${Math.round(r.none * 100)}% | ${Math.round(r.secs)} s | the bot presses ${r.botShare.toFixed(2)} of a person's share`;
