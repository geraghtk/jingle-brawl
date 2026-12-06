// Elf Tower Wars, played by the shared simulator (arena-sim.ts): people with different reaction times do their bit
// through the game's own offers (all-rounders, or hands with a habit: toys, towers, the workshop). Its own measures:
// how long a battle takes, how often a workshop falls before the bell, whether the quicker team wins, and whether
// attack or defence is the better buy. The toy study (towers-toys.ts) plays its battles through `battle` too.
//   npm run analyze:towers [-- --battles 200]   (towers-report.ts)
import type { MatchCtx } from '../core/minigames/contracts';
import { arenaOf } from '../core/minigames/runtime';
import { handOffers } from '../core/minigames/towers/towers';
import type { Leaning, TowerState } from '../core/minigames/towers/towers';
import { simGame } from './arena-sim';
import type { SimStep } from './arena-sim';

/** A person: how long they take to press once there is something to press (ms); `lean`: what they mostly spend their energy on (else their place on the team picks). */
export interface Hands { react: number; lean?: Leaning }
export interface Battle { winner: 'A' | 'B' | null; reason: string; ms: number; fell: boolean; rounds: number; health: [number, number]; sent: [number, number]; towers: [number, number] }

/** One battle: `teams[0]` are team A's people in seat order (captain first), `teams[1]` team B's. `watch` is told of every change. */
export function battle(teams: [Hands[], Hands[]], seed: number, config: Record<string, unknown> = {}, watch?: (step: SimStep) => void): Battle {
  const hands: Record<string, Hands> = {};
  const g = simGame({
    gameId: 'elf_tower_wars', mode: 'captain_teams', players: [teams[0].length, teams[1].length], seed, config, watch, maxMs: 900_000,
    people: (_seat, id, team, place) => { hands[id] = teams[team!][place]; return { react: hands[id].react, spread: 1 }; },
    // a habit: what a hand that mostly does one thing would press (the game's own simulated hand, leaning)
    choose: (offers, id, _team, at) => {
      const lean = hands[id].lean;
      if (!lean) return offers;
      const a = arenaOf(at.game)!;
      const ctx: MatchCtx = { instanceId: a.instanceId, mode: a.mode, participants: a.participants, duelists: a.duelists, now: at.now, rng: at.rng, connected: (pid) => at.game.players?.[pid]?.connected !== false };
      return handOffers(ctx, at.state as TowerState, id, lean);
    },
  });
  const s = g.state as TowerState, f = s.field;
  return {
    winner: g.winner, reason: g.reason, ms: g.ms, fell: /fell/.test(g.reason), rounds: s.round,
    health: [f.sides[0].hp, f.sides[1].hp], sent: [f.sides[0].sent, f.sides[1].sent], towers: [f.sides[0].towers.length, f.sides[1].towers.length],
  };
}

const team = (size: number, h: Hands): Hands[] => Array.from({ length: size }, () => ({ ...h }));
export const QUICK: Hands = { react: 350 }, AVERAGE: Hands = { react: 700 }, SLOW: Hands = { react: 1300 };
/** A team of hands with these habits, one each. */
export const of = (...leans: Leaning[]): Hands[] => leans.map((lean) => ({ ...AVERAGE, lean }));

export function report(battles = 200, config: Record<string, unknown> = {}): string {
  const lines: string[] = ['# Elf Tower Wars: simulated battles', '',
    '| teams (A v B) | A wins | B wins | host decides | a workshop fell | median length | health left A / B | toys sent A / B | towers A / B |', '|---|---|---|---|---|---|---|---|---|'];
  const run = (label: string, a: Hands[], b: Hands[]) => {
    const out = Array.from({ length: battles }, (_, i) => battle([a, b], i + 1, config));
    const secs = out.map((o) => o.ms / 1000).sort((x, y) => x - y);
    const pct = (k: number) => `${Math.round((k / battles) * 100)}%`;
    const avg = (f: (o: Battle) => number) => (out.reduce((s, o) => s + f(o), 0) / battles).toFixed(1);
    lines.push(`| ${label} | ${pct(out.filter((o) => o.winner === 'A').length)} | ${pct(out.filter((o) => o.winner === 'B').length)} | ${pct(out.filter((o) => !o.winner).length)} | ${pct(out.filter((o) => o.fell).length)} | ${secs[Math.floor(battles / 2)].toFixed(0)} s | ${avg((o) => o.health[0])} / ${avg((o) => o.health[1])} | ${avg((o) => o.sent[0])} / ${avg((o) => o.sent[1])} | ${avg((o) => o.towers[0])} / ${avg((o) => o.towers[1])} |`);
  };
  run('average 3 v average 3', team(3, AVERAGE), team(3, AVERAGE));
  run('quick 3 v average 3', team(3, QUICK), team(3, AVERAGE));
  run('average 3 v slow 3', team(3, AVERAGE), team(3, SLOW));
  run('average 2 v average 2', team(2, AVERAGE), team(2, AVERAGE));
  // (uneven teams earn the same energy in all; the simulated hands split saving and sending by head count, so
  // these two rows show a different mix of habits as much as a different size)
  run('average 2 v average 3', team(2, AVERAGE), team(3, AVERAGE));
  run('average 3 v average 4', team(3, AVERAGE), team(4, AVERAGE));
  // habits: everyone can do everything, so is one way of spending the energy simply the best?
  const mixed = of('send', 'build', 'defend');
  run('A all toys (a rush) v a mixed team', of('send', 'send', 'send'), mixed);
  run('A no toys (towers and defence) v mixed', of('build', 'defend', 'defend'), mixed);
  run('A toys and towers, no defender v mixed', of('send', 'build', 'send'), mixed);
  run('A toys and defence, no builder v mixed', of('send', 'defend', 'send'), mixed);
  run('A two builders v mixed', of('send', 'build', 'build'), mixed);
  run('2 (toys, towers) v 3 mixed', of('send', 'build'), mixed);
  run('4 (toys, towers, defence, toys) v 3 mixed', of('send', 'build', 'defend', 'send'), mixed);
  return lines.join('\n');
}
