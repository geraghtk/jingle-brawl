// Mecha Santa Mayhem, played by the shared simulator (arena-sim.ts): people with different reaction times and slip
// rates do their jobs through the game's own offers, late and sometimes wrong. Mecha's own measures: how long a race
// takes, how often it reaches the bell, whether the better team wins, and what a weak player costs in each job.
//   npm run analyze:mecha [-- --races 300]   (mecha-report.ts)
import { free } from '../core/minigames/engines/walker';
import { onDuty } from '../core/minigames/mecha/mecha';
import type { MechaAction, MechaState } from '../core/minigames/mecha/mecha';
import { simGame } from './arena-sim';

/** A person: how long they take to press once there is something to press (ms), and how often they press the wrong thing. */
export interface Hands { react: number; slip: number }
export interface Race { winner: 'A' | 'B' | null; reason: string; ms: number; finished: boolean; distance: [number, number]; slips: [number, number] }

/** A slip: the wrong way on the balance; a leg stepping where it should jump. */
const slipped = (o: MechaAction): MechaAction => (o.kind === 'lean' ? { kind: 'lean', dir: o.dir === 1 ? -1 : 1 } : o.kind === 'jump' ? { kind: 'step', leg: o.leg } : o);

/** One race: `teams[0]` are team A's people in seat order (captain first), `teams[1]` team B's. */
export function race(teams: [Hands[], Hands[]], seed: number, config: Record<string, unknown> = {}): Race {
  const hands: Record<string, Hands> = {};
  // an eager leg: the hand that has just stepped sometimes goes again (a stumble); decided once each time the robot moves on
  const eager = new Map<string, boolean>();
  const g = simGame({
    gameId: 'mecha_santa', mode: 'captain_teams', players: [teams[0].length, teams[1].length], seed, config,
    people: (_seat, id, team, place) => { hands[id] = teams[team!][place]; return { react: hands[id].react, spread: 1 }; },
    choose: (offers, id, team, at) => {
      const slip = hands[id].slip;
      if (offers.length) return (offers as MechaAction[]).map((o) => (at.rng() < slip ? slipped(o) : o));
      const t = (at.state as MechaState).teams[team!], w = t.walker;
      if (w.last < 0 || onDuty(t, w.last) !== id || !free(w, at.now)) return [];
      const key = `${id}|${w.n}`;
      if (!eager.has(key)) eager.set(key, at.rng() < slip * 0.5);
      return eager.get(key) ? [{ kind: 'step', leg: w.last }] : [];
    },
  });
  const m = g.metrics as { distance?: { A: number; B: number }; slips?: { A: number; B: number } };
  return {
    winner: g.winner, reason: g.reason, ms: g.ms, finished: g.reason === 'first over the line',
    distance: [m.distance?.A ?? 0, m.distance?.B ?? 0], slips: [m.slips?.A ?? 0, m.slips?.B ?? 0],
  };
}

const team = (size: number, h: Hands): Hands[] => Array.from({ length: size }, () => ({ ...h }));
export const QUICK: Hands = { react: 300, slip: 0.03 }, AVERAGE: Hands = { react: 550, slip: 0.08 }, SLOW: Hands = { react: 900, slip: 0.15 };

export function report(races = 300, config: Record<string, unknown> = {}): string {
  const lines: string[] = ['# Mecha Santa Mayhem: simulated races', ''];
  const run = (label: string, a: Hands[], b: Hands[]) => {
    const out = Array.from({ length: races }, (_, i) => race([a, b], i + 1, config));
    const secs = out.map((o) => o.ms / 1000).sort((x, y) => x - y);
    const pct = (k: number) => `${Math.round((k / races) * 100)}%`;
    const avg = (f: (o: Race) => number) => (out.reduce((s, o) => s + f(o), 0) / races).toFixed(1);
    lines.push(`| ${label} | ${pct(out.filter((o) => o.winner === 'A').length)} | ${pct(out.filter((o) => o.winner === 'B').length)} | ${pct(out.filter((o) => !o.winner).length)} | ${pct(out.filter((o) => o.finished).length)} | ${secs[Math.floor(races / 2)].toFixed(0)} s | ${secs[Math.floor(races * 0.1)].toFixed(0)} to ${secs[Math.floor(races * 0.9)].toFixed(0)} s | ${avg((o) => o.slips[0])} / ${avg((o) => o.slips[1])} | ${avg((o) => Math.abs(o.distance[0] - o.distance[1]))} |`);
  };
  lines.push('| teams (A v B) | A wins | B wins | host decides | over the line | median length | 8 in 10 between | tumbles A / B | gap at the end |', '|---|---|---|---|---|---|---|---|---|');
  run('average 4 v average 4', team(4, AVERAGE), team(4, AVERAGE));
  run('quick 4 v average 4', team(4, QUICK), team(4, AVERAGE));
  run('average 4 v slow 4', team(4, AVERAGE), team(4, SLOW));
  run('slow 4 v slow 4', team(4, SLOW), team(4, SLOW));
  run('quick 4 v quick 4', team(4, QUICK), team(4, QUICK));
  run('average 2 v average 2', team(2, AVERAGE), team(2, AVERAGE));
  run('average 2 v average 3', team(2, AVERAGE), team(3, AVERAGE));
  run('average 4 v average 5', team(4, AVERAGE), team(5, AVERAGE));
  run('average 3 v average 4', team(3, AVERAGE), team(4, AVERAGE));
  lines.push('', 'One weak player (slow) on an otherwise average team of four, by job:', '', '| the slow one is | A (with them) wins | median length |', '|---|---|---|');
  // seat order: the captain is the left leg, then right leg, balance, arms
  ['the left leg', 'the right leg', 'the balance', 'the arms'].forEach((job, k) => {
    const a = team(4, AVERAGE); a[k] = { ...SLOW };
    const out = Array.from({ length: races }, (_, i) => race([a, team(4, AVERAGE)], i + 1, config));
    const secs = out.map((o) => o.ms / 1000).sort((x, y) => x - y);
    lines.push(`| ${job} | ${Math.round((out.filter((o) => o.winner === 'A').length / races) * 100)}% | ${secs[Math.floor(races / 2)].toFixed(0)} s |`);
  });
  return lines.join('\n');
}
