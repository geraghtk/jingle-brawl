// Toys against defenders, one at a time: a toy (or a pack) walks past one runner standing still, through the real engine,
// and this says how much of it is left. Nothing here is a game: no waves, no other team. It is the table behind "what
// stops what", for the tests that pin it (towerproto-matchups.test.ts) and for `npm run analyze:towers -- --matchups`.
import { advance, bigShot, bigTargets, CLASH_PATHS, fullOf, newPaths, toughAt } from '../core/minigames/engines/paths';
import type { PathField, PathParams, PathUnit } from '../core/minigames/engines/paths';

/** Who is throwing: one launcher, perhaps with a full charge for one Big One (`big`: 2, a teammate has one too, and
 *  fires it half a second after), perhaps with a teammate's frost beside it. */
export interface Setup { weapon: 'snowball' | 'cannon'; big?: 1 | 2; frost?: boolean }
export interface Pass {
  /** How many of the toys were stopped, of how many. */
  stopped: number; of: number;
  /** The share of all their health that was taken off, 0 to 1. */
  taken: number;
  /** How long from the first toy coming into reach until the last was stopped or had gone by, in seconds. */
  secs: number;
}
/** What walks by: a soldier, a wave's three mice, a bear. */
export const PACKS: Record<string, { kind: string; count: number }> = { soldier: { kind: 'soldier', count: 1 }, mice: { kind: 'mouse', count: 3 }, bear: { kind: 'brute', count: 1 } };
export const SETUPS: Record<string, Setup> = {
  snowball: { weapon: 'snowball' }, cannon: { weapon: 'cannon' },
  'snowball, frost beside it': { weapon: 'snowball', frost: true }, 'cannon, frost beside it': { weapon: 'cannon', frost: true },
  'snowball + Big One': { weapon: 'snowball', big: 1 }, 'snowball + two together': { weapon: 'snowball', big: 2 },
};
export const WAVES = [1, 6, 12, 18];

const NOW = 1_000_000, HERE = 0.6;

/** `pack` of wave `wave` walks past `setup` at a table of `aSide` a side (2: the toys are as sturdy as their kind). */
export function pass(pack: string, setup: Setup, wave: number, aSide = 2, rules: PathParams = CLASH_PATHS): Pass {
  const p: PathParams = { ...rules, crowd: aSide };
  const { kind, count } = PACKS[pack], k = p.units[kind], hp = k.hp * toughAt(wave, p);
  let f: PathField = { ...newPaths(NOW, p, 7, [['a', 'f'], ['x', 'y']]), nextWaveAt: NOW + 1e9, wave };
  // (the teammate stands beside it with the frost, or out of reach of everything until it is wanted)
  f = { ...f, shooters: f.shooters.filter((s) => s.side === 0).map((s) => (s.id === 'a' ? { ...s, pos: HERE, weapon: setup.weapon, charge: fullOf(p) } : { ...s, pos: setup.frost ? HERE : 0.95, weapon: 'frost', charge: fullOf(p) })) };
  const from = HERE - p.range * p.bigReach - 0.005, gone = HERE + p.range * p.bigReach + 0.005;
  f = { ...f, units: Array.from({ length: count }, (_, i): PathUnit => ({ id: `u${i + 1}`, foe: 0, kind, pos: from - i * k.gap, hp, max: hp, v: k.speed })) };
  let now = NOW, secs = 0, fired = 0;
  const fire = (who: string) => { const d = bigShot(f, who, now, p); if (d.field) { f = d.field; return true; } return false; };
  for (; now < NOW + 120_000; ) {
    now += p.stepMs;
    f = advance(f, now, p);
    // (fired when the whole pack is in reach)
    if (setup.big && !fired && f.units.length && bigTargets(f, f.shooters.find((x) => x.id === 'a')!, p).length === f.units.length && fire('a')) fired = now;
    if (setup.big === 2 && fired && now === fired + 500) { f = { ...f, shooters: f.shooters.map((s) => (s.id === 'f' ? { ...s, pos: HERE, idleUntil: NOW + 1e9 } : s)) }; fire('f'); }
    secs = (now - NOW) / 1000;
    if (!f.units.length || f.units.every((u) => u.pos > gone)) break;
  }
  const left = f.units.reduce((n, u) => n + Math.max(0, u.hp), 0);
  return { stopped: count - f.units.length, of: count, taken: 1 - left / (hp * count), secs };
}

/** One cell as it is written in the table: `3/4` toys stopped, or the share of health taken when none was. */
export const cell = (r: Pass) => (r.stopped === r.of ? (r.of > 1 ? `all ${r.of}` : 'stops it') : r.stopped ? `${r.stopped} of ${r.of}` : `${Math.round(r.taken * 100)}%`);

/** The whole table as text: for each pack and setup, a column a wave. */
export function matchupTable(aSide = 2, rules: PathParams = CLASH_PATHS): string {
  const lines: string[] = [`Toys passing a stationary defender, at a table of ${aSide} a side. Columns: wave ${WAVES.join(', ')}.`];
  for (const pack of Object.keys(PACKS)) {
    lines.push('', `${pack}:`);
    for (const [name, s] of Object.entries(SETUPS)) {
      lines.push(`  ${name.padEnd(36)}${WAVES.map((w) => cell(pass(pack, s, w, aSide, rules)).padEnd(11)).join('').trimEnd()}`);
    }
  }
  return lines.join('\n');
}
