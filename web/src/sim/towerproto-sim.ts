// Elf Snowball Chaos, hundreds of games through the real runtime, played by the shared simulator (arena-sim.ts):
// every player presses what the game's own offers() says a simulated hand would, after a person's reaction time.
// Measures who wins by side, how long a game takes and how it ends, the presents left, what charges were spent on (Big
// Ones, bears) and which launcher did the hurting.
//   npm run analyze:towers [-- --games 200]   (towerproto-report.ts)
import { CLASH_PATHS } from '../core/minigames/engines/paths';
import type { ProtoState } from '../core/minigames/towerproto/towerproto';
import { simGame } from './arena-sim';
import type { Person } from './arena-sim';

export const GAME_ID = 'elf_tower_wars';
export interface ProtoGame {
  winner: 'A' | 'B' | null; reason: string; ms: number; ended: boolean;
  presents: [number, number]; sends: [number, number]; bigs: [number, number]; pairs: [number, number]; waves: number;
  /** When each present went, in seconds, both trees together. */
  thefts: number[];
  /** Hurt done, both teams together, by what did it. */
  dealt: Record<string, number>;
  /** The village map the game was on (0 is the first, the others have forks). */
  map: number;
}

export interface ProtoHow {
  /** How long everyone takes to press, in ms (700), or each team's own (team A's, team B's). */
  react?: number; reactBy?: [number, number];
  /** How well everyone plays, 1 to 5 (the bots' skill). */
  skill?: number;
  /** The people at the table, instead of `react` and `skill`: a table's name (arena-sim.ts TABLES). */
  people?: 'steady' | 'family' | 'friends' | 'gamers' | 'kids';
  config?: Record<string, unknown>;
}

/** One game: `sizes` players a side. */
export function protoGame(sizes: [number, number], seed: number, o: ProtoHow = {}): ProtoGame {
  const person = (team: 0 | 1 | null): Person => ({ react: o.reactBy?.[team ?? 0] ?? o.react ?? 700, spread: 1, ...(o.skill != null ? { skill: o.skill } : {}) });
  const thefts: number[] = [];
  let had = CLASH_PATHS.lives * 2;
  const g = simGame({
    gameId: GAME_ID, mode: 'captain_teams', players: sizes, seed, config: o.config,
    people: o.people ?? ((_seat, _id, team) => person(team)),
    watch: ({ after }) => {
      const now = after as ProtoState | null, left = now?.field?.sides.reduce((n, s) => n + Math.max(0, s.lives), 0) ?? had;
      for (; had > left; had--) thefts.push((now!.field.asOf - now!.startedAt) / 1000);
    },
  });
  const s = g.state as ProtoState, [x, y] = s.field.sides;
  const dealt: Record<string, number> = {};
  for (const side of [x, y]) for (const [k, n] of Object.entries(side.dealt || {})) dealt[k] = (dealt[k] || 0) + n;
  return {
    winner: g.winner, reason: g.reason, ms: g.ms, ended: g.ended,
    presents: [Math.max(0, x.lives), Math.max(0, y.lives)], sends: [x.sent, y.sent], bigs: [x.bigs, y.bigs], pairs: [x.pairs, y.pairs], thefts, waves: s.field.wave, dealt, map: s.cfg.rules.map ?? 0,
  };
}

/** How a game ended, in a word. */
export const endingOf = (reason: string) => (/no presents|emptied/.test(reason) ? 'a tree emptied' : /at the bell/.test(reason) ? 'the bell' : /stopped more|level after/.test(reason) ? 'called off' : /sudden death/.test(reason) ? 'sudden death' : reason);

export const MATCHES: [string, [number, number]][] = [['2 v 2', [2, 2]], ['3 v 3', [3, 3]], ['4 v 4', [4, 4]], ['3 v 4', [3, 4]]];

export function report(games = 200, config: Record<string, unknown> = {}): string {
  const lines: string[] = ['# Elf Snowball Chaos: simulated games', '',
    '| teams (A v B) | A wins | B wins | host decides | median length | ends: tree emptied / bell / sudden death / called off | presents left A / B | hurt by: snowball / cannon / melee |', '|---|---|---|---|---|---|---|---|'];
  for (const [label, sizes] of MATCHES) {
    const out = Array.from({ length: games }, (_, i) => protoGame(sizes, i + 1, { config }));
    const secs = out.map((x) => x.ms / 1000).sort((x, y) => x - y);
    const pct = (k: number) => `${Math.round((k / games) * 100)}%`;
    const avg = (f: (x: ProtoGame) => number) => (out.reduce((s, x) => s + f(x), 0) / games).toFixed(1);
    const how = (w: string) => pct(out.filter((x) => endingOf(x.reason) === w).length);
    const all = out.reduce((s, x) => s + Object.values(x.dealt).reduce((m, n) => m + n, 0), 0) || 1;
    const by = (k: string) => pct((out.reduce((s, x) => s + (x.dealt[k] || 0), 0) / all) * games);
    lines.push(`| ${label} | ${pct(out.filter((x) => x.winner === 'A').length)} | ${pct(out.filter((x) => x.winner === 'B').length)} | ${pct(out.filter((x) => !x.winner).length)} | ${secs[Math.floor(games / 2)].toFixed(0)} s | ${how('a tree emptied')} / ${how('the bell')} / ${how('sudden death')} / ${how('called off')} | ${avg((x) => x.presents[0])} / ${avg((x) => x.presents[1])} | ${by('snowball')} / ${by('cannon')} / ${by('melee')} |`);
  }
  lines.push('');
  return lines.join('\n');
}
