// Toys against towers, one at a time: a toy (or a pack) walks past one elf's post through the real engine, and
// this says how much of it is left. Nothing here is a game: no waves, no coins, no other team. It is the table
// behind "what stops what", for the tests that pin it (towerproto-matchups.test.ts) and for
// `npm run analyze:towers -- --matchups`.
import { advance, bigShot, bigTarget, CLASH_PATHS, newPaths, toughAt } from '../core/minigames/engines/paths';
import type { PathField, PathParams, PathUnit } from '../core/minigames/engines/paths';

/** The game's rules with the posts spread along the whole line, as far apart as the table was first measured
 *  with: one elf's post, and the one beside it where a frost launcher stands, 0.11 apart. Nothing walks at the
 *  other team here, so nothing meets. */
export const MATCHUP_RULES: PathParams = { ...CLASH_PATHS, posts: Array.from({ length: 8 }, (_, k) => Math.round((0.12 + 0.11 * k) * 1000) / 1000) };

/** Who is throwing: one launcher at a level, perhaps firing the Big One whenever it is charged, perhaps with a
 *  level-1 frost launcher on the next post along (the toy reaches the frost first). */
export interface Setup { weapon: 'snowball' | 'cannon'; level: number; big?: boolean; frost?: boolean }
export interface Pass {
  /** How many of the toys were stopped, of how many. */
  stopped: number; of: number;
  /** The share of all their health that was taken off, 0 to 1. */
  taken: number;
  /** How long from the first toy coming into reach until the last was stopped or had gone by, in seconds. */
  secs: number;
}
/** What walks by: a soldier, the four mice of a swarm, a bear. */
export const PACKS: Record<string, { kind: string; count: number }> = { soldier: { kind: 'soldier', count: 1 }, mice: { kind: 'mouse', count: 4 }, bear: { kind: 'brute', count: 1 } };
export const SETUPS: Record<string, Omit<Setup, 'level'>> = {
  snowball: { weapon: 'snowball' }, cannon: { weapon: 'cannon' },
  'snowball + Big One': { weapon: 'snowball', big: true }, 'cannon + Big One': { weapon: 'cannon', big: true },
  'snowball, frost next door': { weapon: 'snowball', frost: true }, 'cannon, frost next door': { weapon: 'cannon', frost: true },
};
export const WAVES = [1, 3, 5, 8];
export const LEVELS = [1, 2, 3];

const NOW = 1_000_000, POST = 4;

/** `pack` of wave `wave` walks past `setup` at a table of `aSide` a side (2: the toys are as sturdy as their kind). */
export function pass(pack: keyof typeof PACKS | string, setup: Setup, wave: number, aSide = 2, rules: PathParams = MATCHUP_RULES): Pass {
  const p: PathParams = { ...rules, crowd: aSide };
  const { kind, count } = PACKS[pack], k = p.units[kind], hp = k.hp * toughAt(wave, p);
  let f: PathField = { ...newPaths(NOW, p, 7, [setup.frost ? ['a', 'f'] : ['a'], ['x']]), nextWaveAt: NOW + 1e9 };
  // (side 0's elf on a post in the middle of its path; the frost one post nearer the toys; power 1: a team of its own size)
  f = { ...f, sides: [{ ...f.sides[0], power: 1 }, f.sides[1]], shooters: f.shooters.filter((s) => s.side === 0).map((s) => (s.id === 'a' ? { ...s, post: POST, weapon: setup.weapon, level: setup.level } : { ...s, post: POST - 1, weapon: 'frost', level: 1 })) };
  const from = Math.min(p.posts[POST], setup.frost ? p.posts[POST - 1] : 1) - p.range * (setup.big ? p.bigReach : 1) - 0.005;
  const units: PathUnit[] = Array.from({ length: count }, (_, i) => ({ id: `u${i + 1}`, foe: 0, kind, pos: from - i * k.gap, hp, max: hp, v: k.speed }));
  f = { ...f, units };
  const gone = p.posts[POST] + p.range * (setup.big ? p.bigReach : 1) + 0.005;
  let now = NOW, secs = 0;
  for (; now < NOW + 120_000; ) {
    now += p.stepMs;
    f = advance(f, now, p);
    if (setup.big) { const s = f.shooters.find((x) => x.id === 'a')!; if (now >= (s.bigAt || 0) && bigTarget(f, s, p)) { const d = bigShot(f, 'a', now, p); if (d.field) f = d.field; } }
    secs = (now - NOW) / 1000;
    if (!f.units.length || f.units.every((u) => u.pos > gone)) break;
  }
  const left = f.units.reduce((n, u) => n + Math.max(0, u.hp), 0);
  return { stopped: count - f.units.length, of: count, taken: 1 - left / (hp * count), secs };
}

/** One cell as it is written in the table: `3/4` toys stopped, or the share of health taken when none was. */
export const cell = (r: Pass) => (r.stopped === r.of ? (r.of > 1 ? `all ${r.of}` : 'stops it') : r.stopped ? `${r.stopped} of ${r.of}` : `${Math.round(r.taken * 100)}%`);

/** The whole table as text: for each pack and setup, a row a level, a column a wave. */
export function matchupTable(aSide = 2, rules: PathParams = MATCHUP_RULES): string {
  const lines: string[] = [`Toys against one tower, at a table of ${aSide} a side. Columns: wave ${WAVES.join(', ')}.`];
  for (const pack of Object.keys(PACKS)) {
    lines.push('', `${pack}:`);
    for (const [name, s] of Object.entries(SETUPS)) for (const level of LEVELS) {
      lines.push(`  ${`${name}, level ${level}`.padEnd(36)}${WAVES.map((w) => cell(pass(pack, { ...s, level }, w, aSide, rules)).padEnd(11)).join('').trimEnd()}`);
    }
  }
  return lines.join('\n');
}
