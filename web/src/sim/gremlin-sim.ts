// Pass the Gremlin, played by the shared simulator (arena-sim.ts): people with different speeds and accuracy hold,
// solve and pass it, and the server's deadline dooms someone. The Gremlin's own measures: who ends up doomed (is it
// fair by skill?), how often it is passed, how often a problem is solved first time, how often a party round needs
// the sudden death, the bystanders caught and their Party points, and what happens when every bystander gangs up
// on one duelist.
//   npm run analyze:gremlin [-- --rounds 3000 --players 6]   (gremlin-report.ts)
import type { MatchMode } from '../core/minigames/contracts';
import type { GremlinState } from '../core/minigames/gremlin/gremlin';
import { CHALLENGES } from '../core/minigames/gremlin/challenges';
import { simGame } from './arena-sim';
import type { Person } from './arena-sim';

/** speed: 0 slow to 1 fast; accuracy: the chance an answer is right. */
export interface Hands { speed: number; accuracy: number }
export interface RoundStats { loser: string; passes: number; solves: number; misses: number; suddenDeath: boolean; ms: number; stalled: boolean; winner?: string; out: string[]; rewards: Record<string, number> }
/** How the table passes: as offered (the default), or every bystander at one duelist when they can (`gangUpOn`). */
export interface Table { gangUpOn?: string }

type Action = { kind: string; value?: unknown; to?: string };

/** A person with these hands: a few seconds to solve, quicker the faster they are. */
export const personOf = (h: Hands): Person => { const react = 1950 + (1 - h.speed) * 4000; return { react, spread: 1500 / react }; };

/** One round: each holder thinks (by their speed), answers (right by their accuracy), then passes. */
export function round(mode: MatchMode, hands: Hands[], seed: number, how: Table = {}): RoundStats {
  const wrong = new WeakSet<object>();
  let passes = 0, solves = 0, misses = 0, suddenDeath = false;
  const g = simGame({
    gameId: 'pass_the_gremlin', mode, players: hands.length, seed,
    people: (seat) => personOf(hands[seat]),
    // a way of playing: an answer is wrong by the hand's accuracy; a ganging bystander passes only to its mark
    choose: (offers, id, _team, at) => (offers as Action[]).map((o): Action => {
      const s = at.state as GremlinState;
      if (o.kind === 'answer' && at.rng() >= hands[Number(id.slice(1)) - 1].accuracy) { const miss = { kind: 'answer', value: CHALLENGES[s.challenge.kind].miss(s.challenge, at.now) }; wrong.add(miss); return miss; }
      return o;
    }).filter((o, _i, all) => !how.gangUpOn || id === 'p1' || id === 'p2' || !all.some((x) => x.kind === 'pass' && x.to === how.gangUpOn) || (o.kind === 'pass' && o.to === how.gangUpOn)),
    watch: (step) => {
      const a = step.action as Action | undefined;
      if (!a) { suddenDeath ||= (step.before as GremlinState).stage === 'sudden_death_intro'; return; }
      if (a.kind === 'answer') { if (wrong.has(a)) misses++; else solves++; } else passes++;
    },
  });
  return {
    loser: g.losers[0] ?? '?', passes, solves, misses, suddenDeath, ms: g.ms, stalled: !g.ended, winner: g.winner === 'A' ? 'p1' : g.winner === 'B' ? 'p2' : undefined,
    out: (g.state as GremlinState).out || [], rewards: g.rewards,
  };
}

export function report(rounds = 3000, players = 6): string {
  const hands: Hands[] = Array.from({ length: players }, (_, i) => ({ speed: i / Math.max(1, players - 1), accuracy: 0.7 + 0.25 * (i / Math.max(1, players - 1)) }));
  const lines: string[] = ['# Pass the Gremlin: simulated rounds', ''];
  for (const mode of ['free_for_all', 'party_with_duelists', 'direct_duel'] as MatchMode[]) {
    const n = mode === 'direct_duel' ? 2 : players;
    const out = Array.from({ length: rounds }, (_, i) => round(mode, hands.slice(0, n), i + 1));
    const doomed: Record<string, number> = {};
    for (const o of out) doomed[o.loser] = (doomed[o.loser] || 0) + 1;
    const avg = (f: (o: RoundStats) => number) => (out.reduce((s, o) => s + f(o), 0) / out.length).toFixed(1);
    lines.push(`## ${mode.replace(/_/g, ' ')} (${n} players, ${rounds} rounds)`, '');
    lines.push('| player | speed | accuracy | doomed |', '|---|---|---|---|');
    for (let i = 1; i <= n; i++) lines.push(`| p${i} | ${hands[i - 1].speed.toFixed(2)} | ${hands[i - 1].accuracy.toFixed(2)} | ${(((doomed[`p${i}`] || 0) / rounds) * 100).toFixed(1)}% |`);
    lines.push('', `passes per round ${avg((o) => o.passes)} · problems solved first time ${((out.reduce((s, o) => s + o.solves, 0) / Math.max(1, out.reduce((s, o) => s + o.solves + o.misses, 0))) * 100).toFixed(0)}% · round ${avg((o) => o.ms / 1000)} s · stalls ${out.filter((o) => o.stalled).length}`);
    if (mode === 'party_with_duelists') {
      lines.push(`sudden death ${((out.filter((o) => o.suddenDeath).length / rounds) * 100).toFixed(0)}% · a duelist always won: ${out.every((o) => o.winner === 'p1' || o.winner === 'p2')}`);
      const secs = out.map((o) => o.ms / 1000).sort((a, b) => a - b);
      const share = (k: number) => `${((out.filter((o) => o.out.length === k).length / rounds) * 100).toFixed(0)}%`;
      lines.push(`bystanders caught: none ${share(0)} · one ${share(1)} · two ${share(2)} · game length: median ${secs[Math.floor(rounds / 2)].toFixed(0)} s, 9 in 10 under ${secs[Math.floor(rounds * 0.9)].toFixed(0)} s, longest ${secs[rounds - 1].toFixed(0)} s`);
      lines.push('', '| bystander | Party points a game |', '|---|---|');
      for (let i = 3; i <= n; i++) lines.push(`| p${i} | ${(out.reduce((s, o) => s + (o.rewards[`p${i}`] || 0), 0) / rounds).toFixed(2)} |`);
      // the same two duelists, equally able; then every bystander passes to p1 whenever they can
      const even = hands.slice(0, n).map((h, i) => (i < 2 ? { speed: 0.5, accuracy: 0.85 } : h));
      const lost = (how: Table) => (Array.from({ length: rounds }, (_, i) => round(mode, even, i + 1, how)).filter((o) => o.loser === 'p1').length / rounds * 100).toFixed(0);
      lines.push('', `two equal duelists: p1 loses ${lost({})}% of duels · when every bystander passes to p1: ${lost({ gangUpOn: 'p1' })}%`);
    }
    lines.push('');
  }
  return lines.join('\n');
}
