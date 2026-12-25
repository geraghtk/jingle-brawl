// The balance of Elf Snowball Chaos as numbers: many simulated games of one kind, summed up. The
// `*.balance.ts` files beside this hold what those numbers must stay within; `npm run test:balance` runs them
// (minutes, so they are not part of the unit suite). Every game is played from a fixed seed, so the same rules
// give the same numbers every time: a band is passed or it is not, never by luck.
import { endingOf, protoGame } from './towerproto-sim';
import type { ProtoGame } from './towerproto-sim';

export interface Played {
  games: number;
  /** Shares of the games, 0 to 1: won by team A, by team B, left to the host. */
  a: number; b: number; none: number;
  /** How the games ended, as shares: a tree emptied, the bell, sudden death, called off. */
  emptied: number; bell: number; sudden: number; calledOff: number;
  /** Presents left a team at the end, on average, and the median length in seconds. */
  presents: [number, number]; secs: number;
  /** The share of all the hurt done by each thing (a launcher's name, `big`, `melee`). */
  hurt: Record<string, number>;
  /** Bears sent and Big Ones fired a game, by team, and how many of those landed on toys a teammate's had stunned. */
  sends: [number, number]; bigs: [number, number]; pairs: number;
  /** When the first and the sixth present went, in seconds (medians). */
  first: number; sixth: number;
  all: ProtoGame[];
}
export interface How { react?: number; reactBy?: [number, number]; skill?: number; people?: 'steady' | 'family' | 'friends' | 'gamers' | 'kids'; map?: number; rules?: Record<string, unknown>; from?: number }

/** `n` games with `sizes` a side, from seeds `from`, `from + 1`, ... */
export function play(sizes: [number, number], n: number, how: How = {}): Played {
  const config = how.map != null || how.rules ? { rules: { ...(how.rules || {}), ...(how.map != null ? { map: how.map } : {}) } } : undefined;
  const all = Array.from({ length: n }, (_, i) => protoGame(sizes, (how.from ?? 1) + i, { react: how.react, reactBy: how.reactBy, skill: how.skill, people: how.people, config }));
  const share = (f: (g: ProtoGame) => boolean) => all.filter(f).length / n, avg = (f: (g: ProtoGame) => number) => all.reduce((s, g) => s + f(g), 0) / n;
  const total = all.reduce((s, g) => s + Object.values(g.dealt).reduce((m, x) => m + x, 0), 0) || 1;
  const hurt: Record<string, number> = {};
  for (const g of all) for (const [k, x] of Object.entries(g.dealt)) hurt[k] = (hurt[k] || 0) + x / total;
  const secs = all.map((g) => g.ms / 1000).sort((x, y) => x - y)[Math.floor(n / 2)];
  const went = (k: number) => all.map((g) => g.thefts[k] ?? Infinity).sort((x, y) => x - y)[Math.floor(n / 2)];
  const ends = (w: string) => share((g) => endingOf(g.reason) === w);
  return {
    games: n, a: share((g) => g.winner === 'A'), b: share((g) => g.winner === 'B'), none: share((g) => !g.winner),
    emptied: ends('a tree emptied'), bell: ends('the bell'), sudden: ends('sudden death'), calledOff: ends('called off'),
    presents: [avg((g) => g.presents[0]), avg((g) => g.presents[1])], secs, hurt,
    sends: [avg((g) => g.sends[0]), avg((g) => g.sends[1])], bigs: [avg((g) => g.bigs[0]), avg((g) => g.bigs[1])], pairs: avg((g) => g.pairs[0] + g.pairs[1]), first: went(0), sixth: went(5), all,
  };
}

const pc = (x: number) => `${Math.round(x * 100)}%`;
/** One line a set of games, for the run's log: what was played and what came of it. */
export function line(label: string, r: Played): string {
  const hurt = Object.entries(r.hurt).sort((x, y) => y[1] - x[1]).map(([k, x]) => `${k} ${pc(x)}`).join(', ');
  return `${label.padEnd(44)} A ${pc(r.a).padStart(4)}  B ${pc(r.b).padStart(4)}  host ${pc(r.none)} | tree ${pc(r.emptied)} bell ${pc(r.bell)} sudden ${pc(r.sudden)} | presents ${r.presents[0].toFixed(1)}/${r.presents[1].toFixed(1)} | ${r.secs.toFixed(0)} s | ${hurt}`;
}
/** Say a set of games in the run's log (a failing band is then read against the numbers beside it). */
export function say(label: string, r: Played): Played { console.log(line(label, r)); return r; }
