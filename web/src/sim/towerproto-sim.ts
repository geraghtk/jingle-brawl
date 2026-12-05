// The two Elf Tower Wars prototypes, hundreds of games through the real runtime: every player presses what
// the game's own offers() says a simulated hand would, after a person's reaction time. Measures who wins
// by side, how long a game takes and how it ends, the presents left, what was bought (sends, levels) and
// which launcher did the hurting.
//   npm run analyze:towerproto [-- --games 200]   (towerproto-report.ts)
import { rng as makeRng } from '../core/rng';
import type { Rng } from '../core/rng';
import { apply, NOW, table } from '../core/testkit';
import { Tx } from '../core/tx';
import { assignTeams } from '../core/minigames/engines/teams';
import { arenaAct, arenaDeadline, arenaOf, arenaOffers, startArena } from '../core/minigames/runtime';
import type { ProtoState } from '../core/minigames/towerproto/towerproto';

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

/** One game: `sizes` players a side, each pressing `react` ms (give or take) after there is something to press. */
export function protoGame(gameId: ProtoId, sizes: [number, number], seed: number, o: { react?: number; skill?: number; config?: Record<string, unknown>; lean?: [Lean, Lean] } = {}): ProtoGame {
  const r: Rng = makeRng(seed), react = o.react ?? 700;
  let g = table(sizes[0] + sizes[1]);
  if (o.skill != null) g.botSkill = o.skill;
  g.currentTurn = { phase: 'duel', challengerId: 'p1', defenderId: 'p2', pot: 2 };
  const ids = Object.keys(g.players!), rest = ids.slice(2);
  const a = ['p1', ...rest.slice(0, sizes[0] - 1)], b = ['p2', ...rest.slice(sizes[0] - 1)];
  const deal = { ...assignTeams(['p1', 'p2'], ids, makeRng(1)), teams: [{ teamId: 'A', captainId: 'p1', memberIds: a }, { teamId: 'B', captainId: 'p2', memberIds: b }] };
  const tx = new Tx(g);
  const started = startArena(tx, gameId, { mode: 'captain_teams', participants: ids, duelists: ['p1', 'p2'], config: { teams: deal, ...(o.config || {}) } }, { now: NOW, rng: r });
  if (started.error) throw new Error(started.error);
  g = apply(g, tx.plan());
  const ctx = (now: number) => ({ now, rng: r });
  const pressAt: Record<string, number> = {};
  let now = NOW;
  for (; now < NOW + 600_000 && !arenaOf(g)!.result; now += 100) {
    for (let i = 0; i < 50 && !arenaOf(g)!.result; i++) {
      const d = [...arenaOf(g)!.deadlines].sort((x, y) => x.at - y.at)[0];
      if (!d || d.at > now) break;
      g = apply(g, arenaDeadline(g, d.id, ctx(d.at)));
    }
    if (arenaOf(g)!.result) break;
    for (const id of ids) {
      if (pressAt[id] != null && now < pressAt[id]) continue;        // (still reacting: it looks again when its hand lands)
      const lean = o.lean?.[a.includes(id) ? 0 : 1];
      const os = (arenaOffers(g, id, now, r) as { kind: string }[]).filter((x) => !(lean === 'send' && x.kind === 'level') && !(lean === 'level' && x.kind === 'send'));
      if (!os.length) { delete pressAt[id]; continue; }
      if (pressAt[id] == null) { pressAt[id] = now + react * (0.5 + r()); continue; }
      if (now < pressAt[id]) continue;
      delete pressAt[id];
      const plan = arenaAct(g, id, { action: os[Math.floor(r() * os.length)] }, ctx(now));
      if (!plan.error) g = apply(g, plan);
    }
  }
  const res = arenaOf(g)!.result, s = arenaOf(g)!.state as ProtoState, [x, y] = s.field.sides;
  const dealt: Record<string, number> = {};
  for (const side of [x, y]) for (const [k, n] of Object.entries(side.dealt || {})) dealt[k] = (dealt[k] || 0) + n;
  return {
    winner: res?.status === 'resolved' ? (res.duel?.winningDuelistId === 'p1' ? 'A' : 'B') : null, reason: res?.reason || 'never ended', ms: now - NOW, ended: !!res,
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
