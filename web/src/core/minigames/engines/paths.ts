// A path defence (theme-free: toys and elves, ants and sprinklers). One path runs between the two sides' bases;
// every player is a runner on it, throwing by themselves at what is in range. Waves never stop and each is
// sturdier; a unit that gets to a base takes lives from it. Each wave both sides' units set out from their own base
// at the other; units of opposite sides that meet bump, one against one: they stand and knock each other about for a
// moment (`bumpMs`), then step round each other and walk on. A unit bumps once; after that it keeps to its own side
// of the path and walks past everything coming the other way.
// Stopping units charges everyone on the side that stopped them (and so does losing a life). A full charge is spent
// one of two ways: the Big One, a blow to everything near the runner that also stuns it (a second runner's Big One on
// a stunned unit hits `pair` times as hard), or a unit of one's own, sent at the other side at once.
// The path may fork (`forks`): for a stretch there are two branches, and each unit takes one or the other by chance
// (from the seed). On different branches units do not meet, and a runner on one branch reaches only that one.
// A unit is described from the side it walks at: `foe` is that side, `pos` how far it has got (0 where it set out, 1
// that side's base). A runner's place is on the same line its foes walk (`alongOf` turns it into a place on the one
// path, from side 0's base to side 1's).
// A fixed-step simulation advanced lazily to `now`: the same steps in the same order whoever asks and however often,
// nothing sent per frame (a screen glides each unit on from `asOf` at its speed, `unitAt`). Nothing here draws a
// random number: the waves follow from `seed`. Versioned: a result says which rules made it.

export const PATHS_VERSION = '7';

export interface PathUnitKind { hp: number; speed: number; /** How far behind the one in front it sets out. */ gap: number; /** Lives it takes when it arrives. */ leak: number; /** What stopping one adds to the charge of everyone who stopped it. */ charge: number; /** Hurt a second to a unit it has met. */ melee: number }
export interface PathWeapon { dps: number; /** Hurts every unit within this of its target too. */ splash?: number; /** Units in range walk at this share of their speed. */ slow?: number; /** Units it slows are hurt this many times as much by everyone's throws. */ chill?: number }
/** A line of a wave: `base` of a kind from wave `from` (to wave `until`, when it has one), `grow` more each wave after;
 *  only every `every`th wave, or with a `chance` (decided by the seed). */
export interface WaveLine { kind: string; from: number; until?: number; base: number; grow?: number; every?: number; chance?: number }
export interface PathFork { from: number; to: number }
export interface PathParams {
  version: string;
  stepMs: number;
  lives: number;
  /** Where a side's runners may start along the line its foes walk (0 to 1), in order: on its own half. */
  starts: number[];
  range: number;
  /** How far from home a runner may go: the nearest place to the other base, on the line its foes walk (0: all the way). */
  front?: number;
  /** How far along the path a runner gets in a second. */
  run: number;
  weapons: Record<string, PathWeapon>;
  units: Record<string, PathUnitKind>;
  wave: WaveLine[];
  waveMs: number; firstWaveMs: number;
  /** Units get this much sturdier with each wave. */
  toughen: number;
  /** How many runners the bigger side has: units are this much sturdier (over two), so a wave is as hard for four
   *  as for two (twice the hands on twice the health; more units instead made a crowd easy and a pair hopeless). */
  crowd: number;
  /** A full charge, for a side of two (a bigger crowd's fills that much more slowly: there are more of them to spend
   *  it), and what each life lost adds to it. */
  full: number; comeback: number;
  /** The Big One: hurt to a unit of the first wave (it grows as they do), how far it reaches (in ranges), how long
   *  it stuns, and how many times as hard a second runner's hits a unit still stunned. */
  big: number; bigReach: number; stunMs: number; pair: number;
  /** What a full charge sends: so many of a kind, each this many times as sturdy and as quick as a wave's. */
  send: { kind: string; count: number; tough: number; quick: number };
  switchMs: number;
  meleeReach: number;
  /** How long two units that have met stand and knock each other about before they step round each other. */
  bumpMs: number;
  /** A smaller side hits harder and charges faster: this share of the way to the bigger side's size over its own (1: all of it). */
  evenUp: number;
  /** The stretches where the path runs as two branches, as places along it from side 0's base (0) to side 1's
   *  (1). The set is the same from either end: with [a, b] there is [1 - b, 1 - a]. */
  forks?: PathFork[];
  /** Which picture of the path the screens draw (the rules do not read it). */
  map?: number;
}

/** The rules. */
export const CLASH_PATHS: PathParams = {
  version: PATHS_VERSION, stepMs: 100, lives: 10, range: 0.1, run: 0.16, front: 0.34,
  starts: Array.from({ length: 8 }, (_, k) => Math.round((0.57 + 0.05 * k) * 1000) / 1000),
  weapons: { snowball: { dps: 5 }, cannon: { dps: 3, splash: 0.05 }, frost: { dps: 0, slow: 0.5, chill: 1.1 } },
  units: { soldier: { hp: 13, speed: 0.05, gap: 0.06, leak: 1, charge: 1, melee: 1.5 }, mouse: { hp: 5.8, speed: 0.065, gap: 0.02, leak: 1, charge: 0.5, melee: 1 }, brute: { hp: 54, speed: 0.03, gap: 0.08, leak: 2, charge: 4, melee: 3 } },
  // small waves close together, nearly as sturdy at the start as at the end, so presents go one at a time and not all in a
  // last rush. A bear takes two people to stop (towerproto-matchups.ts); a sent one is
  // softer than a wave's and only a little quicker, so the other team sees it coming
  wave: [{ kind: 'soldier', from: 1, base: 2, grow: 0.05 }, { kind: 'mouse', from: 1, base: 3, chance: 0.4 }, { kind: 'brute', from: 3, base: 1, every: 4 }],
  waveMs: 6000, firstWaveMs: 6000, toughen: 0.005, crowd: 2,
  full: 10, comeback: 1.5, big: 15, bigReach: 1.2, stunMs: 2000, pair: 3, send: { kind: 'brute', count: 1, tough: 0.6, quick: 1.4 },
  switchMs: 400, meleeReach: 0.03, bumpMs: 900, evenUp: 1,
};

export interface PathUnit {
  id: string; /** The side it walks at. */ foe: number; kind: string; pos: number; hp: number; max: number; v: number;
  /** Who sent it (not part of a wave): stopping it charges nobody, else every one sent would pay for the next. */ by?: string;
  /** The unit it has bumped into and when they part. */ vs?: string; until?: number;
  /** It has had its bump: it keeps to its own side of the path and walks past every unit it meets from now on. */ done?: true;
  /** In reach of a slowing weapon as the last step was made. */ cold?: true;
  /** Stunned by a Big One until then, and whose it was. */ stun?: number; stunBy?: string;
}
export interface Shooter {
  id: string; side: number;
  pos: number; goal?: number; via?: number; lane?: number; goalLane?: number;
  character: string; chosen?: boolean;
  weapon: string;
  /** It does not throw until then (a switch). */ idleUntil: number;
  /** How far its charge has got (`fullOf` is all of it). */ charge: number;
}
export const DEFENDERS = ['elf', 'snowman', 'penguin', 'reindeer', 'gingerbread', 'polar_bear'] as const;
export const defenderName = (kind: string) => kind === 'polar_bear' ? 'Polar bear' : kind.charAt(0).toUpperCase() + kind.slice(1);
/** A runner's picture, in its side's colour (0 red, 1 green). */
export const defenderArt = (kind: string, side: number) => `/art/village/defenders/${kind}-${side === 1 ? 'green' : 'red'}.png`;
/** Which branch a runner is on, as `branchOf` says it. */
export function runnerBranch(s: Shooter, p: Pick<PathParams, 'forks'>) {
  const k = forkAt(p, alongOf(s.side, s.pos));
  return k < 0 ? -1 : 2 * k + (s.lane ?? 0);
}

/** Change branch by running to a shared junction. All distances use the enemy toy's direction. */
export function directRunner(s: Shooter, p: PathParams, to: number, lane: number): Shooter {
  const goal = Math.max(p.front ?? 0, to);
  const pos = s.pos, fork = runnerBranch(s, p);
  const turn = fork >= 0 && forkAt(p, alongOf(s.side, goal)) === Math.floor(fork / 2) && lane !== fork % 2;
  let via: number | undefined;
  if (turn) {
    const f = p.forks![Math.floor(fork / 2)], a = alongOf(s.side, f.from), b = alongOf(s.side, f.to);
    via = Math.abs(pos - a) + Math.abs(goal - a) <= Math.abs(pos - b) + Math.abs(goal - b) ? a : b;
  }
  const next = { ...s, goal, goalLane: lane };
  delete next.via;
  if (via != null) next.via = via;
  if (fork < 0) next.lane = lane;
  return next;
}

export function walkRunner(s: Shooter, p: PathParams, ms: number) {
  if (s.goal == null) return;
  const pos = s.pos, to = s.via ?? s.goal, dist = Math.min(Math.abs(to - pos), (ms * p.run) / 1000);
  s.pos = dist >= Math.abs(to - pos) ? to : pos + Math.sign(to - pos) * dist;
  if (s.via != null && s.pos === s.via) { delete s.via; s.lane = s.goalLane ?? 0; }
  if (forkAt(p, alongOf(s.side, s.pos)) < 0) s.lane = s.goalLane ?? 0;
  if (s.via == null && s.pos === s.goal) delete s.goal;
}
export interface PathSide {
  lives: number;
  /** Runners hit this much harder and charge this much faster (a smaller team: bigger team's size over its own). */
  power: number;
  members: string[];
  /** Who is here (the shared screen dims the rest). */
  active: string[];
  stopped: number; leaked: number; sent: number;
  /** Big Ones fired, and how many of them landed on a unit a teammate's had stunned. */
  bigs: number; pairs: number;
  /** Hurt done for this side, by what did it (a weapon's name, `big`, `melee`). */
  dealt: Record<string, number>;
}
export type PathEventKind = 'wave' | 'died' | 'leak' | 'switch' | 'big' | 'sent';
export interface PathEvent { n: number; at: number; kind: PathEventKind; side: number; who?: string; what?: string; pos?: number; /** The branch it happened on, where the path forks. */ lane?: number; /** A Big One that landed on a unit a teammate's had stunned. */ pair?: true }
export interface PathField {
  asOf: number;
  seed: number;
  /** Waves so far, and when the next sets out. */
  wave: number; nextWaveAt: number;
  units: PathUnit[];
  sides: [PathSide, PathSide];
  shooters: Shooter[];
  events: PathEvent[];
  n: number; ids: number;
}
const KEEP_EVENTS = 24;

const hash01 = (seed: number, n: number, k: number) => {
  let h = ((seed | 0) ^ Math.imul(n + 1, 0x9e3779b1) ^ Math.imul(k + 1, 0x85ebca6b)) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x45d9f3b) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x45d9f3b) >>> 0;
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};
/** What wave `n` (from 1) is made of, in the order it walks: the same for both sides, from the seed alone. */
export function waveOf(seed: number, n: number, p: PathParams): string[] {
  const out: string[] = [];
  p.wave.forEach((line, k) => {
    if (n < line.from || (line.until != null && n > line.until) || !p.units[line.kind]) return;
    if (line.every && n % line.every !== 0) return;
    if (line.chance != null && hash01(seed, n, k) >= line.chance) return;
    const count = Math.max(1, Math.round(line.base + (line.grow || 0) * (n - line.from)));
    for (let i = 0; i < count; i++) out.push(line.kind);
  });
  return out;
}
/** Four defenders cannot all be at every toy: a crowd's toys are a little less than in proportion. */
export const CROWDED = 0.85;
/** How much sturdier than its kind a unit of wave `n` is (each wave more, and more for a crowd: `crowd`). */
export const toughAt = (n: number, p: PathParams) => (1 + p.toughen * Math.max(0, n - 1)) * Math.max(1, p.crowd / 2) ** CROWDED;
/** What fills a charge at this table. */
export const fullOf = (p: Pick<PathParams, 'full' | 'crowd'>) => p.full * Math.max(1, p.crowd / 2);
/** How full a runner's charge is, 0 to 1. */
export const chargeOf = (s: Pick<Shooter, 'charge'>, p: Pick<PathParams, 'full' | 'crowd'>) => Math.min(1, (s.charge || 0) / fullOf(p));
export const charged = (s: Pick<Shooter, 'charge'>, p: Pick<PathParams, 'full' | 'crowd'>) => chargeOf(s, p) >= 1 - 1e-9;
/** Is a unit still stunned? */
export const stunned = (u: Pick<PathUnit, 'stun'>, at: number) => (u.stun || 0) > at;
/** How much of its health a unit has left, 0 to 1. */
export const healthOf = (u: Pick<PathUnit, 'hp' | 'max'>) => Math.max(0, Math.min(1, u.hp / (u.max || 1)));
/** Where a unit is at `now` (a screen's glide between the room's steps). */
export const unitAt = (u: Pick<PathUnit, 'pos' | 'v'>, asOf: number, now: number) => Math.min(1, u.pos + (u.v * Math.max(0, now - asOf)) / 1000);
/** How far along the path, from side 0's base to side 1's, something `pos` along the line walked at `foe` is. */
export const alongOf = (foe: number, pos: number) => (foe === 1 ? pos : 1 - pos);
/** Which fork a place along the path is on, or -1 (the path is one there). */
export const forkAt = (p: Pick<PathParams, 'forks'>, along: number): number => (p.forks ? p.forks.findIndex((k) => along > k.from && along < k.to) : -1);
/** The branch a unit takes at fork `k`: by chance, from the seed and the unit alone, so it is the same whoever asks. */
export const unitLane = (seed: number, id: string, k: number): number => (hash01(seed, Number(id.replace(/\D/g, '')) || 0, 40 + k) < 0.5 ? 0 : 1);
/** Where a unit is across the path: -1 where the path is one, else its fork and branch as one number (fork * 2 + branch). */
export function branchOf(f: Pick<PathField, 'seed'>, u: Pick<PathUnit, 'id' | 'foe' | 'pos'>, p: Pick<PathParams, 'forks'>, pos = u.pos): number {
  const k = forkAt(p, alongOf(u.foe, Math.max(0, pos)));
  return k < 0 ? -1 : k * 2 + unitLane(f.seed, u.id, k);
}
/** Can two things across the path from each other touch: both where it is one, or on the same branch? */
export const together = (a: number, b: number) => a < 0 || b < 0 || a === b;

const newSide = (p: PathParams, members: string[] = [], power = 1): PathSide =>
  ({ lives: p.lives, power, members, active: members, stopped: 0, leaked: 0, sent: 0, bigs: 0, pairs: 0, dealt: {} });
/** Where `n` runners start: spread along their own half. */
export const startPlaces = (n: number, p: PathParams): number[] =>
  Array.from({ length: n }, (_, i) => p.starts[Math.min(p.starts.length - 1, Math.floor(((i + 0.5) * p.starts.length) / Math.max(1, n)))]);
/** How much harder a side of `own` hits when the bigger side has `big` (`evenUp`). */
export const smallPower = (big: number, own: number, p: Pick<PathParams, 'evenUp'>) => 1 + (p.evenUp ?? 1) * (big / Math.max(1, own) - 1);
/** A new field: two sides and their members, each on their own half with the first weapon. */
export function newPaths(now: number, p: PathParams, seed: number, members: [string[], string[]]): PathField {
  const big = Math.max(1, members[0].length, members[1].length);
  const first = Object.keys(p.weapons)[0];
  const shooters = members.flatMap((ms, side) => { const at = startPlaces(ms.length, p); return ms.map((id, i): Shooter => ({ id, side, pos: at[i], character: DEFENDERS[i % DEFENDERS.length], weapon: first, idleUntil: 0, charge: 0 })); });
  return {
    asOf: now, seed: seed | 0, wave: 0, nextWaveAt: now + p.firstWaveMs, units: [], shooters, events: [], n: 0, ids: 0,
    sides: [newSide(p, members[0], smallPower(big, members[0].length, p)), newSide(p, members[1], smallPower(big, members[1].length, p))],
  };
}

/** A stored field loses its empty lists and maps: put them back. */
export function wholePaths(f: PathField, p: PathParams): PathField {
  const side = (s: PathSide | undefined): PathSide => ({ ...newSide(p), ...s, members: s?.members || [], active: s?.active || [], dealt: s?.dealt || {} });
  return { ...f, wave: f.wave || 0, units: f.units || [], shooters: f.shooters || [], events: f.events || [], n: f.n || 0, ids: f.ids || 0, sides: [side(f.sides?.[0]), side(f.sides?.[1])] };
}
/** Every time in the field moved on by `ms` (the game was paused that long). */
export function shiftPaths(field: PathField, ms: number, p: PathParams): PathField {
  const f = wholePaths(field, p);
  return { ...f, asOf: f.asOf + ms, nextWaveAt: f.nextWaveAt + ms, units: f.units.map((u) => ({ ...u, ...(u.until ? { until: u.until + ms } : {}), ...(u.stun ? { stun: u.stun + ms } : {}) })), events: f.events.map((e) => ({ ...e, at: e.at + ms })), shooters: f.shooters.map((s) => ({ ...s, idleUntil: s.idleUntil ? s.idleUntil + ms : 0 })) };
}
/** A copy that may be changed in place. */
function open(field: PathField, p: PathParams): PathField {
  const f = wholePaths(field, p);
  return { ...f, units: f.units.map((u) => ({ ...u })), shooters: f.shooters.map((s) => ({ ...s })), events: [...f.events],
    sides: f.sides.map((s) => ({ ...s, dealt: { ...s.dealt } })) as [PathSide, PathSide] };
}

function say(f: PathField, e: Omit<PathEvent, 'n'>) { f.n += 1; f.events = [...f.events, { ...e, n: f.n }].slice(-KEEP_EVENTS); }
/** Everyone on a side charges by `amount`, up to full. */
function chargeUp(f: PathField, side: number, amount: number, p: PathParams) {
  for (const s of f.shooters) if (s.side === side) s.charge = Math.min(fullOf(p), (s.charge || 0) + amount * f.sides[side].power);
}
const tally = (s: PathSide, what: string, hurt: number) => { s.dealt[what] = (s.dealt[what] || 0) + hurt; };
const inPlay = (u: PathUnit, side: number) => u.foe === side && u.hp > 0 && u.pos >= 0;
/** The foes of `side` within `reach` of `at` on its line and not on another branch than `branch`, the furthest along first. */
const inReach = (f: PathField, side: number, at: number, reach: number, branch: number, p: PathParams) =>
  f.units.filter((u) => inPlay(u, side) && Math.abs(u.pos - at) <= reach + 1e-9 && together(branch, branchOf(f, u, p))).sort((a, b) => b.pos - a.pos || (a.id < b.id ? -1 : 1));
/** Everything a runner has in range, the furthest along first. */
export const targetsOf = (f: PathField, s: Shooter, p: PathParams): PathUnit[] => inReach(f, s.side, s.pos, p.range, runnerBranch(s, p), p);
/** The unit a runner is throwing at: the furthest along in range. */
export const aimOf = (f: PathField, s: Shooter, p: PathParams): PathUnit | null => targetsOf(f, s, p)[0] || null;
/** Everything a runner's Big One would land on. */
export const bigTargets = (f: PathField, s: Shooter, p: PathParams): PathUnit[] => inReach(f, s.side, s.pos, p.range * p.bigReach, runnerBranch(s, p), p);
/** Is a runner throwing at `at` (not in the middle of a switch)? */
export const throwing = (s: Pick<Shooter, 'idleUntil'>, at: number) => at > (s.idleUntil || 0);

/** The next wave sets out, at both sides alike. */
function spawn(f: PathField, at: number, p: PathParams) {
  f.wave += 1;
  const kinds = waveOf(f.seed, f.wave, p);
  for (const foe of [0, 1]) {
    let back = 0;
    kinds.forEach((kind, i) => { if (i) back += p.units[kind].gap; setOut(f, foe, kind, -back, p); });
  }
  f.nextWaveAt += p.waveMs;
  say(f, { at, kind: 'wave', side: 0, what: String(f.wave) });
}
function setOut(f: PathField, foe: number, kind: string, pos: number, p: PathParams, by?: string) {
  const k = p.units[kind], hp = k.hp * toughAt(f.wave, p) * (by ? p.send.tough : 1);
  f.ids += 1;
  f.units.push({ id: `u${f.ids}`, foe, kind, pos, hp, max: hp, v: k.speed * (by ? p.send.quick : 1), ...(by ? { by } : {}) });
}
/** A unit is down: the side it walked at stopped it, and is charged by it. */
function fell(f: PathField, u: PathUnit, at: number, p: PathParams) {
  f.sides[u.foe].stopped += 1;
  if (!u.by) chargeUp(f, u.foe, p.units[u.kind].charge, p);
  const b = branchOf(f, u, p);
  say(f, { at, kind: 'died', side: u.foe, what: u.kind, pos: u.pos, ...(b >= 0 ? { lane: b % 2 } : {}) });
}

/** How far apart two units of opposite sides are along the path (0: side by side). */
export const gapOf = (u: Pick<PathUnit, 'pos'>, v: Pick<PathUnit, 'pos'>) => Math.abs(1 - u.pos - v.pos);
/** Bumps that are over: each of the two has had its bump (`done`) and is free. A unit bumps once: after it, it
 *  keeps to its own side of the path and walks past whatever comes the other way, so a wave gets through a wave
 *  instead of every unit stopping for every unit it meets. */
function part(f: PathField, at: number) {
  const byId = new Map(f.units.map((u) => [u.id, u]));
  for (const u of f.units) {
    const v = u.vs ? byId.get(u.vs) : undefined;
    if (u.vs && (!v || (v.vs !== u.id && !v.done) || at >= (u.until || 0))) { u.done = true; delete u.vs; delete u.until; }
  }
}
/** Who is bumping whom: each unit at most one of the other side's, and once only. A bump lasts `bumpMs` (`vs`,
 *  `until`); a unit that has not had its bump is paired, the furthest along first, with the nearest unit it has
 *  met that has not had one either. A sturdier unit hits as much harder, so two of a kind come out of it the same. */
export function pairs(f: Pick<PathField, 'units' | 'seed'>, p: PathParams): Map<PathUnit, PathUnit> {
  const fight = new Map<PathUnit, PathUnit>();
  const byId = new Map(f.units.map((u) => [u.id, u]));
  for (const u of f.units) { const v = u.vs ? byId.get(u.vs) : undefined; if (v && v.vs === u.id && v.foe !== u.foe) fight.set(u, v); }
  const theirs = f.units.filter((u) => u.foe === 0);
  for (const u of f.units.filter((x) => x.foe === 1 && !fight.has(x) && !x.done).sort((a, b) => b.pos - a.pos)) {
    let best: PathUnit | null = null, near = Infinity;
    for (const v of theirs) { if (fight.has(v) || v.done || !together(branchOf(f, u, p), branchOf(f, v, p))) continue; const gap = gapOf(u, v); if (gap <= p.meleeReach && gap < near) { best = v; near = gap; } }
    if (best) { fight.set(u, best); fight.set(best, u); }
  }
  return fight;
}

/** One step, `dt` ms long, ending at `at`. */
function step(f: PathField, dt: number, at: number, p: PathParams) {
  for (const s of f.shooters) walkRunner(s, p, dt);
  while (at >= f.nextWaveAt) spawn(f, f.nextWaveAt, p);
  // units of opposite sides that have met bump, one against one (from where everyone stood as the step
  // began), stand a moment knocking each other about, then step round each other; whoever has nobody to bump walks on
  part(f, at);
  const fight = pairs(f, p);
  for (const u of f.units) { const v = fight.get(u); if (v) { if (u.vs !== v.id) u.until = at + p.bumpMs; u.vs = v.id; } else { delete u.vs; delete u.until; } }
  for (const [u, v] of fight) { const hurt = (p.units[u.kind].melee * (u.max / p.units[u.kind].hp) * dt) / 1000; v.hp -= hurt; tally(f.sides[v.foe], 'melee', hurt); }
  // speeds (a slowing weapon in range halves it; a unit in a bump or stunned stands), then everyone walks
  const chill = new Map<PathUnit, number>();
  const slow = new Map<PathUnit, number>();
  for (const s of f.shooters) {
    const w = p.weapons[s.weapon];
    if (w?.slow == null || !throwing(s, at)) continue;
    for (const u of targetsOf(f, s, p)) { slow.set(u, Math.min(slow.get(u) ?? 1, w.slow)); chill.set(u, Math.max(chill.get(u) ?? 1, w.chill ?? 1)); }
  }
  for (const u of f.units) {
    if (slow.has(u)) u.cold = true; else delete u.cold;
    if (u.stun && !stunned(u, at)) { delete u.stun; delete u.stunBy; }
    u.v = fight.has(u) || u.stun ? 0 : p.units[u.kind].speed * (u.by ? p.send.quick : 1) * (slow.get(u) ?? 1);
    u.pos = Math.min(1, u.pos + (u.v * dt) / 1000);
  }
  // every runner who is not busy hurts what it is aiming at
  for (const s of f.shooters) {
    const w = p.weapons[s.weapon];
    if (!w?.dps || !throwing(s, at)) continue;
    const u = aimOf(f, s, p);
    if (!u) continue;
    const side = f.sides[s.side];
    for (const v of w.splash ? f.units.filter((x) => inPlay(x, s.side) && Math.abs(x.pos - u.pos) <= w.splash! && together(branchOf(f, x, p), branchOf(f, u, p))) : [u]) {
      const hurt = (w.dps * side.power * (chill.get(v) ?? 1) * dt) / 1000;
      v.hp -= hurt; tally(side, s.weapon, hurt);
    }
  }
  // the fallen, then the arrived (in the order they set out)
  const left: PathUnit[] = [];
  for (const u of f.units) {
    if (u.hp <= 0) { fell(f, u, at, p); continue; }
    if (u.pos < 1) { left.push(u); continue; }
    const s = f.sides[u.foe], took = p.units[u.kind].leak;
    s.lives -= took; s.leaked += took;
    chargeUp(f, u.foe, took * p.comeback, p);
    say(f, { at, kind: 'leak', side: u.foe, what: u.kind });
  }
  f.units = left;
}

/** Is it decided: a side with no lives left, or (in sudden death) one life apart? */
export const decided = (f: Pick<PathField, 'sides'>, sudden = false) => f.sides[0].lives <= 0 || f.sides[1].lives <= 0 || (sudden && f.sides[0].lives !== f.sides[1].lives);
/** The field brought up to `now`, in whole steps (what is left over waits for the next call). It stops the moment
 *  it is decided. */
export function advance(field: PathField, now: number, p: PathParams, o: { sudden?: boolean } = {}): PathField {
  const f = open(field, p);
  for (let turns = 0; turns < 12_000 && f.asOf + p.stepMs <= now; turns++) {
    if (decided(f, o.sudden)) break;
    f.asOf += p.stepMs;
    step(f, p.stepMs, f.asOf, p);
  }
  return f;
}
/** Is anything on a path (the room keeps waking while there is)? */
export const busy = (f: Pick<PathField, 'units'>) => (f.units || []).length > 0;

export type Did = { field: PathField; error?: undefined } | { field?: undefined; error: string };
const find = (f: PathField, who: string) => f.shooters.find((s) => s.id === who);

/** Change weapon. It does not throw while it changes. */
export function switchWeapon(field: PathField, who: string, now: number, p: PathParams, to: string): Did {
  const f = open(field, p), s = find(f, who);
  if (!s) return { error: 'Not on the path' };
  if (!p.weapons[to]) return { error: 'No such launcher' };
  if (to === s.weapon) return { error: 'Already in your hands' };
  s.weapon = to;
  s.idleUntil = Math.max(s.idleUntil || 0, now + p.switchMs);
  say(f, { at: now, kind: 'switch', side: s.side, who, what: s.weapon });
  return { field: f };
}
/** Spend a full charge on the Big One: everything near the runner is hurt and stunned, and what a teammate's had
 *  already stunned is hurt `pair` times as much. With nothing near it is refused, and the charge is kept. */
export function bigShot(field: PathField, who: string, now: number, p: PathParams): Did {
  const f = open(field, p), s = find(f, who);
  if (!s) return { error: 'Not on the path' };
  if (!charged(s, p)) return { error: 'Still charging' };
  const hit = bigTargets(f, s, p);
  if (!hit.length) return { error: 'No toys near you' };
  s.charge = 0;
  const side = f.sides[s.side], blow = p.big * toughAt(f.wave, p), lane = runnerBranch(s, p);
  let pair = false;
  for (const u of hit) {
    const second = stunned(u, now) && u.stunBy !== who, hurt = blow * (second ? p.pair : 1);
    pair ||= second;
    u.hp -= hurt; u.stun = now + p.stunMs; u.stunBy = who; u.v = 0;
    tally(side, 'big', hurt);
  }
  side.bigs += 1;
  if (pair) side.pairs += 1;
  say(f, { at: now, kind: 'big', side: s.side, who, pos: s.pos, ...(lane >= 0 ? { lane: lane % 2 } : {}), ...(pair ? { pair: true as const } : {}) });
  for (const u of hit) if (u.hp <= 0) fell(f, u, now, p);
  f.units = f.units.filter((u) => u.hp > 0);
  return { field: f };
}
/** Spend a full charge on a unit of one's own: it sets out at the other side at once. */
export function sendUnit(field: PathField, who: string, now: number, p: PathParams): Did {
  const f = open(field, p), s = find(f, who);
  if (!s) return { error: 'Not on the path' };
  if (!charged(s, p)) return { error: 'Still charging' };
  s.charge = 0;
  for (let i = 0; i < p.send.count; i++) setOut(f, 1 - s.side, p.send.kind, 0 - i * p.units[p.send.kind].gap, p, who);
  f.sides[s.side].sent += 1;
  say(f, { at: now, kind: 'sent', side: s.side, who, what: p.send.kind });
  return { field: f };
}
