// The two Elf Tower Wars prototypes, hundreds of games through the real runtime, played by the shared simulator
// (arena-sim.ts): every player presses what the game's own offers() says a simulated hand would, after a person's
// reaction time. Measures who wins by side, how long a game takes and how it ends, the presents left, what was
// bought (sends, levels) and which launcher did the hurting.
//   npm run analyze:towerproto [-- --games 200]   (towerproto-report.ts)
import type { ProtoState } from '../core/minigames/towerproto/towerproto';
import { simGame } from './arena-sim';
import type { Person } from './arena-sim';

export type ProtoId = 'tower_race' | 'tower_clash';
export interface ProtoGame {
  winner: 'A' | 'B' | null; reason: string; ms: number; ended: boolean;
  presents: [number, number]; sends: [number, number]; levels: [number, number]; waves: number;
  /** Hurt done, both teams together, by what did it. */
  dealt: Record<string, number>;
  /** The village map the game was on (the one field: 0 is the first, the others have forks). */
  map: number;
}

/** What a team mostly spends its coins on: `send` never levels up, `level` never sends (absent: as offers() says). */
export type Lean = 'send' | 'level' | undefined;
export interface ProtoHow {
  /** How long everyone takes to press, in ms (700), or each team's own (team A's, team B's). */
  react?: number; reactBy?: [number, number];
  /** How well everyone plays, 1 to 5 (the bots' skill). */
  skill?: number;
  /** The people at the table, instead of `react` and `skill`: a table's name (arena-sim.ts TABLES). */
  people?: 'steady' | 'family' | 'friends' | 'gamers' | 'kids';
  config?: Record<string, unknown>; lean?: [Lean, Lean];
}

/** One game: `sizes` players a side. */
export function protoGame(gameId: ProtoId, sizes: [number, number], seed: number, o: ProtoHow = {}): ProtoGame {
  const person = (team: 0 | 1 | null): Person => ({ react: o.reactBy?.[team ?? 0] ?? o.react ?? 700, spread: 1, ...(o.skill != null ? { skill: o.skill } : {}) });
  const g = simGame({
    gameId, mode: 'captain_teams', players: sizes, seed, config: o.config,
    people: o.people ?? ((_seat, _id, team) => person(team)),
    choose: o.lean ? (offers, _id, team) => { const lean = o.lean![team ?? 0]; return (offers as { kind: string }[]).filter((x) => !(lean === 'send' && x.kind === 'level') && !(lean === 'level' && x.kind === 'send')); } : undefined,
  });
  const s = g.state as ProtoState, [x, y] = s.field.sides;
  const dealt: Record<string, number> = {};
  for (const side of [x, y]) for (const [k, n] of Object.entries(side.dealt || {})) dealt[k] = (dealt[k] || 0) + n;
  return {
    winner: g.winner, reason: g.reason, ms: g.ms, ended: g.ended,
    presents: [Math.max(0, x.lives), Math.max(0, y.lives)], sends: [x.sent, y.sent], levels: [x.levels, y.levels], waves: s.field.wave, dealt, map: s.cfg.rules.map ?? 0,
  };
}

/** How a game ended, in a word. */
export const endingOf = (reason: string) => (/no presents|emptied/.test(reason) ? 'a tree emptied' : /at the bell/.test(reason) ? 'the bell' : /stopped more|level after/.test(reason) ? 'called off' : /sudden death/.test(reason) ? 'sudden death' : reason);

export const MATCHES: [string, [number, number]][] = [['2 v 2', [2, 2]], ['3 v 3', [3, 3]], ['4 v 4', [4, 4]], ['3 v 4', [3, 4]]];

export function report(games = 200, config: Record<string, unknown> = {}): string {
  const lines: string[] = ['# Elf Tower Wars prototypes: simulated games', ''];
  for (const [gameId, name] of [['tower_race', 'two paths (tower_race)'], ['tower_clash', 'one field (tower_clash)']] as const) {
    lines.push(`## ${name}`, '',
      '| teams (A v B) | A wins | B wins | host decides | median length | ends: tree emptied / bell / sudden death / called off | presents left A / B | sends A / B | levels A / B | hurt by: snowball / cannon / big / melee |', '|---|---|---|---|---|---|---|---|---|---|');
    // (the last row: is one way of spending the coins simply the best? Team A never levels up, team B never buys toys)
    const rows: [string, [number, number], [Lean, Lean] | undefined][] = [...MATCHES.map(([label, sizes]): [string, [number, number], undefined] => [label, sizes, undefined]), ['3 v 3: A only buys toys, B only levels up', [3, 3], ['send', 'level']]];
    for (const [label, sizes, lean] of rows) {
      const out = Array.from({ length: games }, (_, i) => protoGame(gameId, sizes, i + 1, { config, lean }));
      const secs = out.map((x) => x.ms / 1000).sort((x, y) => x - y);
      const pct = (k: number) => `${Math.round((k / games) * 100)}%`;
      const avg = (f: (x: ProtoGame) => number) => (out.reduce((s, x) => s + f(x), 0) / games).toFixed(1);
      const how = (w: string) => pct(out.filter((x) => endingOf(x.reason) === w).length);
      const all = out.reduce((s, x) => s + Object.values(x.dealt).reduce((m, n) => m + n, 0), 0) || 1;
      const by = (k: string) => pct((out.reduce((s, x) => s + (x.dealt[k] || 0), 0) / all) * games);
      lines.push(`| ${label} | ${pct(out.filter((x) => x.winner === 'A').length)} | ${pct(out.filter((x) => x.winner === 'B').length)} | ${pct(out.filter((x) => !x.winner).length)} | ${secs[Math.floor(games / 2)].toFixed(0)} s | ${how('a tree emptied')} / ${how('the bell')} / ${how('sudden death')} / ${how('called off')} | ${avg((x) => x.presents[0])} / ${avg((x) => x.presents[1])} | ${avg((x) => x.sends[0])} / ${avg((x) => x.sends[1])} | ${avg((x) => x.levels[0])} / ${avg((x) => x.levels[1])} | ${by('snowball')} / ${by('cannon')} / ${by('big')} / ${by('melee')} |`);
    }
    lines.push('');
  }
  return lines.join('\n');
}
