// A path defence (theme-free: toys and elves, ants and sprinklers). Units walk a path at a side's base;
// every player is a shooter standing on a post beside the path, throwing by themselves at what is in
// range. Waves never stop and each is sturdier; a unit that gets to the base takes lives from it.
// Two layouts share every rule:
//   race   each side has its own path. Both get the same wave at the same moment; a side's shooters
//          stand beside its own path. Units a side pays for join the wave on the other side's path.
//   clash  one path between the two bases. Each wave both sides' units set out from their own base at
//          the other; units of opposite sides that meet stand and fight, one against one. A side's shooters stand along
//          its own half. Units a side pays for join its own wave.
// In both a unit is described the same way: `foe` is the side it walks at, `pos` how far it has got
// (0 where it set out, 1 that side's base), and a side's posts are places on that 0 to 1 line.
// Like the lane battle (lanes.ts) this is a fixed-step simulation advanced lazily to `now`: the same
// steps in the same order whoever asks and however often, nothing sent per frame (a screen glides each
// unit on from `asOf` at its speed, `unitAt`). Nothing here draws a random number: the waves follow
// from `seed`. Versioned: a result says which rules made it.

export const PATHS_VERSION = '1';

export type PathLayout = 'race' | 'clash';
export interface PathUnitKind { hp: number; speed: number; /** How far behind the one in front it sets out. */ gap: number; /** Lives it takes when it arrives. */ leak: number; bounty: number; /** Hurt a second to a unit it has met (clash). */ melee: number }
export interface PathWeapon { dps: number; /** Hurts every unit within this of its target too. */ splash?: number; /** Units in range walk at this share of their speed. */ slow?: number }
export interface PathSend { unit: string; count: number; cost: number }
/** One line of a wave's recipe: `base` units of `kind` from wave `from` on, `grow` more each wave after; only every
 *  `every`th wave, or with a `chance` (decided by the seed). */
export interface WaveLine { kind: string; from: number; base: number; grow?: number; every?: number; chance?: number }
export interface PathParams {
  version: string;
  layout: PathLayout;
  stepMs: number;
  lives: number;
  /** Where a side's posts stand along the line its foes walk (0 to 1), in order. */
  posts: number[];
  range: number;
  /** In the order a shooter cycles through them. */
  weapons: Record<string, PathWeapon>;
  units: Record<string, PathUnitKind>;
  sends: Record<string, PathSend>;
  wave: WaveLine[];
  waveMs: number; firstWaveMs: number;
  /** Units get this much sturdier with each wave; and every unit is `sturdy` times its kind's health to begin with. */
  toughen: number; sturdy: number;
  /** How many shooters the bigger side has: units are this much sturdier (over two), so a wave is as hard for four
   *  as for two (twice the hands on twice the health; more units instead made a crowd easy and a pair hopeless). */
  crowd: number;
  /** Each level is this much more hurt (a slowing weapon: that much more reach); the cost of level 2, 3, ... */
  levelUp: number; levelCosts: number[];
  /** The charged shot: hurt for each level, how far it reaches (in ranges), how long it charges. */
  big: number; bigReach: number; bigMs: number;
  hopMs: number; switchMs: number;
  /** What a shooter starts with, and what each member earns a wave. */
  purse: number; trickle: number;
  meleeReach: number;
  /** How many paid-for groups may wait for one wave, a side. */
  maxQueue: number;
  /** A smaller side hits harder: this share of the way to the bigger side's size over its own (1: all of it). */
  evenUp: number;
}

const BASE: Omit<PathParams, 'layout' | 'posts'> = {
  version: PATHS_VERSION, stepMs: 100, lives: 10, range: 0.1,
  weapons: { snowball: { dps: 5 }, cannon: { dps: 3, splash: 0.05 }, frost: { dps: 0, slow: 0.5 } },
  units: { soldier: { hp: 12, speed: 0.05, gap: 0.06, leak: 1, bounty: 2, melee: 1.5 }, mouse: { hp: 5, speed: 0.065, gap: 0.02, leak: 1, bounty: 1, melee: 1 }, brute: { hp: 40, speed: 0.03, gap: 0.08, leak: 3, bounty: 5, melee: 3 } },
  sends: { swarm: { unit: 'mouse', count: 4, cost: 6 }, brute: { unit: 'brute', count: 1, cost: 9 } },
  wave: [{ kind: 'soldier', from: 1, base: 2, grow: 0.34 }, { kind: 'mouse', from: 3, base: 4, chance: 0.5 }, { kind: 'brute', from: 4, base: 1, every: 4 }],
  waveMs: 9000, firstWaveMs: 2000, toughen: 0.25, sturdy: 1, crowd: 2,
  levelUp: 0.5, levelCosts: [10, 18], big: 12, bigReach: 1.5, bigMs: 6000, hopMs: 1000, switchMs: 1500,
  purse: 4, trickle: 2, meleeReach: 0.03, maxQueue: 6, evenUp: 1,
};
/** Eight posts spread along each side's own path. */
export const RACE_PATHS: PathParams = { ...BASE, layout: 'race', posts: Array.from({ length: 8 }, (_, k) => Math.round((0.12 + 0.11 * k) * 1000) / 1000) };
/** Eight posts along each side's own half of the one path. The first reaches the middle, where the two waves meet. */
export const CLASH_PATHS: PathParams = { ...BASE, layout: 'clash', posts: Array.from({ length: 8 }, (_, k) => Math.round((0.57 + 0.05 * k) * 1000) / 1000) };

export interface PathUnit { id: string; /** The side it walks at. */ foe: number; kind: string; pos: number; hp: number; max: number; v: number; /** A shooter has hit it: stopping it pays its bounty (one that only ever fought other units pays nothing). */ shot?: true; /** Paid for by a player, not part of the wave: it pays no bounty (else every purchase would fund the next). */ sent?: true; /** The unit it is fighting (clash). */ vs?: string }
export interface Shooter { id: string; side: number; post: number; weapon: string; level: number; /** It does not throw until then (a hop, a switch). */ idleUntil: number; /** When the charged shot is ready again. */ bigAt: number }
export interface PathSide {
  lives: number;
  /** Shooters hit this much harder (a smaller team: bigger team's size over its own). */
  power: number;
  members: string[];
  /** Who is here to be paid (a dropped phone's share goes to the rest). */
  active: string[];
  purses: Record<string, number>;
  stopped: number; leaked: number; sent: number; levels: number;
  /** Hurt done for this side, by what did it (a weapon's name, `big`, `melee`). */
  dealt: Record<string, number>;
}
export interface PathQueued { /** The side they will walk at. */ foe: number; send: string; by: string }
export type PathEventKind = 'wave' | 'died' | 'leak' | 'hop' | 'switch' | 'big' | 'miss' | 'sent' | 'level';
export interface PathEvent { n: number; at: number; kind: PathEventKind; side: number; who?: string; what?: string; pos?: number }
export interface PathField {
  asOf: number;
  seed: number;
  /** Waves so far, and when the next sets out. */
  wave: number; nextWaveAt: number;
  units: PathUnit[];
  sides: [PathSide, PathSide];
  shooters: Shooter[];
  queue: PathQueued[];
  events: PathEvent[];
  n: number; ids: number;
}
const KEEP_EVENTS = 16;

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
    if (n < line.from || !p.units[line.kind]) return;
    if (line.every && n % line.every !== 0) return;
    if (line.chance != null && hash01(seed, n, k) >= line.chance) return;
    const count = Math.max(1, Math.round(line.base + (line.grow || 0) * (n - line.from)));
    for (let i = 0; i < count; i++) out.push(line.kind);
  });
  return out;
}
/** How much sturdier than its kind a unit of wave `n` is (each wave more, and more for a crowd: `crowd`). */
export const toughAt = (n: number, p: PathParams) => (1 + p.toughen * Math.max(0, n - 1)) * Math.max(1, p.crowd / 2) * (p.sturdy || 1);
export const maxLevel = (p: PathParams) => p.levelCosts.length + 1;
/** How much harder than level 1 a shooter hits. */
export const powerOf = (s: Pick<Shooter, 'level'>, p: PathParams) => 1 + p.levelUp * ((s.level || 1) - 1);
/** How far a shooter reaches along the path (a slowing weapon reaches further for its level). */
export const reachOf = (s: Pick<Shooter, 'level' | 'weapon'>, p: PathParams) => p.range * (p.weapons[s.weapon]?.dps ? 1 : powerOf(s, p));
/** How much of its health a unit has left, 0 to 1. */
export const healthOf = (u: Pick<PathUnit, 'hp' | 'max'>) => Math.max(0, Math.min(1, u.hp / (u.max || 1)));
/** Where a unit is at `now` (a screen's glide between the room's steps). */
export const unitAt = (u: Pick<PathUnit, 'pos' | 'v'>, asOf: number, now: number) => Math.min(1, u.pos + (u.v * Math.max(0, now - asOf)) / 1000);
/** Where something that is `pos` along the line walked at `foe` is drawn: which path, and how far along it
 *  (race: that side's own path, from its far end; clash: the one path, from side 0's base to side 1's). */
export const placeOf = (foe: number, pos: number, p: Pick<PathParams, 'layout'>): { path: number; along: number } =>
  (p.layout === 'race' ? { path: foe, along: pos } : { path: 0, along: foe === 1 ? pos : 1 - pos });
/** Where `side`'s post `k` is drawn. */
export const postPlace = (side: number, k: number, p: Pick<PathParams, 'layout' | 'posts'>) => placeOf(side, p.posts[k] ?? 0, p);

const newSide = (p: PathParams, members: string[] = [], power = 1): PathSide =>
  ({ lives: p.lives, power, members, active: members, purses: Object.fromEntries(members.map((m) => [m, p.purse])), stopped: 0, leaked: 0, sent: 0, levels: 0, dealt: {} });
/** The posts `n` shooters start on: spread along the path. */
export const startPosts = (n: number, p: PathParams): number[] => {
  const taken: number[] = [];
  for (let i = 0; i < n; i++) {
    let k = Math.min(p.posts.length - 1, Math.floor(((i + 0.5) * p.posts.length) / Math.max(1, n)));
    while (taken.includes(k)) k = (k + 1) % p.posts.length;
    taken.push(k);
  }
  return taken;
};
/** How much harder a side of `own` hits when the bigger side has `big` (`evenUp`). */
export const smallPower = (big: number, own: number, p: Pick<PathParams, 'evenUp'>) => 1 + (p.evenUp ?? 1) * (big / Math.max(1, own) - 1);
/** A new field: two sides and their members, each on a post with the first weapon. A smaller side hits harder. */
export function newPaths(now: number, p: PathParams, seed: number, members: [string[], string[]]): PathField {
  const big = Math.max(1, members[0].length, members[1].length);
  const first = Object.keys(p.weapons)[0];
  const shooters = members.flatMap((ms, side) => { const posts = startPosts(ms.length, p); return ms.slice(0, p.posts.length).map((id, i): Shooter => ({ id, side, post: posts[i], weapon: first, level: 1, idleUntil: 0, bigAt: 0 })); });
  return {
    asOf: now, seed: seed | 0, wave: 0, nextWaveAt: now + p.firstWaveMs, units: [], shooters, queue: [], events: [], n: 0, ids: 0,
    sides: [newSide(p, members[0], smallPower(big, members[0].length, p)), newSide(p, members[1], smallPower(big, members[1].length, p))],
  };
}

/** A stored field loses its empty lists and maps: put them back. */
export function wholePaths(f: PathField, p: PathParams): PathField {
  const side = (s: PathSide | undefined): PathSide => ({ ...newSide(p), ...s, members: s?.members || [], active: s?.active || [], purses: s?.purses || {}, dealt: s?.dealt || {} });
  return { ...f, wave: f.wave || 0, units: f.units || [], shooters: f.shooters || [], queue: f.queue || [], events: f.events || [], n: f.n || 0, ids: f.ids || 0, sides: [side(f.sides?.[0]), side(f.sides?.[1])] };
}
/** Every time in the field moved on by `ms` (the game was paused that long). */
export function shiftPaths(field: PathField, ms: number, p: PathParams): PathField {
  const f = wholePaths(field, p), later = (t: number) => (t ? t + ms : t);
  return { ...f, asOf: f.asOf + ms, nextWaveAt: f.nextWaveAt + ms, events: f.events.map((e) => ({ ...e, at: e.at + ms })), shooters: f.shooters.map((s) => ({ ...s, idleUntil: later(s.idleUntil), bigAt: later(s.bigAt) })) };
}
/** A copy that may be changed in place. */
function open(field: PathField, p: PathParams): PathField {
  const f = wholePaths(field, p);
  return { ...f, units: f.units.map((u) => ({ ...u })), shooters: f.shooters.map((s) => ({ ...s })), queue: [...f.queue], events: [...f.events],
    sides: f.sides.map((s) => ({ ...s, purses: { ...s.purses }, dealt: { ...s.dealt } })) as [PathSide, PathSide] };
}

function say(f: PathField, e: Omit<PathEvent, 'n'>) { f.n += 1; f.events = [...f.events, { ...e, n: f.n }].slice(-KEEP_EVENTS); }
/** `amount` shared evenly among the members of a side who are here (nobody: among them all). */
function pay(s: PathSide, amount: number) {
  const here = s.active.length ? s.active : s.members;
  for (const m of here) s.purses[m] = (s.purses[m] || 0) + amount / here.length;
}
const tally = (s: PathSide, what: string, hurt: number) => { s.dealt[what] = (s.dealt[what] || 0) + hurt; };
const inPlay = (u: PathUnit, side: number) => u.foe === side && u.hp > 0 && u.pos >= 0;
/** The foes of `side` within `reach` of `at` on its line, the furthest along first. */
const inReach = (f: PathField, side: number, at: number, reach: number) =>
  f.units.filter((u) => inPlay(u, side) && Math.abs(u.pos - at) <= reach + 1e-9).sort((a, b) => b.pos - a.pos || (a.id < b.id ? -1 : 1));
/** Everything a shooter has in range, the furthest along first. */
export const targetsOf = (f: PathField, s: Shooter, p: PathParams): PathUnit[] => inReach(f, s.side, p.posts[s.post], reachOf(s, p));
/** The unit a shooter is throwing at: the furthest along in range. */
export const aimOf = (f: PathField, s: Shooter, p: PathParams): PathUnit | null => targetsOf(f, s, p)[0] || null;
/** The unit a charged shot would go at: the furthest along within `bigReach` ranges. */
export const bigTarget = (f: PathField, s: Shooter, p: PathParams): PathUnit | null => inReach(f, s.side, p.posts[s.post], p.range * p.bigReach)[0] || null;
/** Is a shooter throwing at `at` (not in the middle of a hop or a switch)? */
export const throwing = (s: Pick<Shooter, 'idleUntil'>, at: number) => at > (s.idleUntil || 0);
/** What waits to join the next wave walking at `foe`, as unit kinds and how many. */
export function incoming(f: Pick<PathField, 'queue'>, foe: number, p: PathParams): Record<string, number> {
  const out: Record<string, number> = {};
  for (const q of f.queue || []) { const k = p.sends[q.send]; if (q.foe === foe && k) out[k.unit] = (out[k.unit] || 0) + k.count; }
  return out;
}

/** The next wave sets out, at both sides alike, with whatever was paid for; every member earns a little. */
function spawn(f: PathField, at: number, p: PathParams) {
  f.wave += 1;
  const tough = toughAt(f.wave, p), kinds = waveOf(f.seed, f.wave, p);
  for (const foe of [0, 1]) {
    const extra = f.queue.filter((q) => q.foe === foe).flatMap((q) => { const k = p.sends[q.send]; return k ? Array.from({ length: k.count }, () => k.unit) : []; });
    let back = 0;
    [...kinds, ...extra].forEach((kind, i) => { f.ids += 1; const k = p.units[kind]; if (i) back += k.gap; f.units.push({ id: `u${f.ids}`, foe, kind, pos: -back, hp: k.hp * tough, max: k.hp * tough, v: k.speed, ...(i >= kinds.length ? { sent: true as const } : {}) }); });
    pay(f.sides[foe], p.trickle * f.sides[foe].members.length);
  }
  f.queue = [];
  f.nextWaveAt += p.waveMs;
  say(f, { at, kind: 'wave', side: 0, what: String(f.wave) });
}
/** A unit is down: the side it walked at stopped it and shares its bounty. */
function fell(f: PathField, u: PathUnit, at: number, p: PathParams) {
  const s = f.sides[u.foe];
  s.stopped += 1;
  if (u.shot && !u.sent) pay(s, p.units[u.kind].bounty);
  say(f, { at, kind: 'died', side: u.foe, what: u.kind, pos: u.pos });
}

/** Who is fighting whom on the one path: each unit at most one of the other side's. A fight goes on until one falls
 *  (`vs`); whoever is free is paired, the furthest along first, with the nearest free unit it has met. A sturdier
 *  unit hits as much harder, so two of a kind always take as long. */
export function pairs(f: Pick<PathField, 'units'>, p: PathParams): Map<PathUnit, PathUnit> {
  const fight = new Map<PathUnit, PathUnit>();
  if (p.layout !== 'clash') return fight;
  const byId = new Map(f.units.map((u) => [u.id, u]));
  for (const u of f.units) { const v = u.vs ? byId.get(u.vs) : undefined; if (v && v.vs === u.id && v.foe !== u.foe) fight.set(u, v); }
  const theirs = f.units.filter((u) => u.foe === 0);
  for (const u of f.units.filter((x) => x.foe === 1 && !fight.has(x)).sort((a, b) => b.pos - a.pos)) {
    let best: PathUnit | null = null, near = Infinity;
    for (const v of theirs) { if (fight.has(v)) continue; const gap = Math.abs(1 - u.pos - v.pos); if (gap <= p.meleeReach && gap < near) { best = v; near = gap; } }
    if (best) { fight.set(u, best); fight.set(best, u); }
  }
  return fight;
}

/** One step, `dt` ms long, ending at `at`. */
function step(f: PathField, dt: number, at: number, p: PathParams) {
  while (at >= f.nextWaveAt) spawn(f, f.nextWaveAt, p);
  // one path: units of opposite sides that have met stand and fight, one against one (from where everyone stood as
  // the step began); whoever has nobody to fight walks on past
  const fight = pairs(f, p);
  for (const u of f.units) { const v = fight.get(u); if (v) u.vs = v.id; else delete u.vs; }
  for (const [u, v] of fight) { const hurt = (p.units[u.kind].melee * (u.max / p.units[u.kind].hp) * dt) / 1000; v.hp -= hurt; tally(f.sides[v.foe], 'melee', hurt); }
  // speeds (a slowing weapon in range halves it; a unit in a fight stands), then everyone walks
  for (const u of f.units) {
    let slow = 1;
    if (u.pos >= 0) for (const s of f.shooters) {
      const w = p.weapons[s.weapon];
      if (s.side === u.foe && w?.slow != null && w.slow < 1 && throwing(s, at) && Math.abs(u.pos - p.posts[s.post]) <= reachOf(s, p)) slow = Math.min(slow, w.slow);
    }
    u.v = fight.has(u) ? 0 : p.units[u.kind].speed * slow;
    u.pos = Math.min(1, u.pos + (u.v * dt) / 1000);
  }
  // every shooter who is not busy hurts what it is aiming at
  for (const s of f.shooters) {
    const w = p.weapons[s.weapon];
    if (!w?.dps || !throwing(s, at)) continue;
    const u = aimOf(f, s, p);
    if (!u) continue;
    const side = f.sides[s.side], hurt = (w.dps * powerOf(s, p) * side.power * dt) / 1000;
    for (const v of w.splash ? f.units.filter((x) => inPlay(x, s.side) && Math.abs(x.pos - u.pos) <= w.splash!) : [u]) { v.hp -= hurt; v.shot = true; tally(side, s.weapon, hurt); }
  }
  // the fallen, then the arrived (in the order they set out)
  const left: PathUnit[] = [];
  for (const u of f.units) {
    if (u.hp <= 0) { fell(f, u, at, p); continue; }
    if (u.pos < 1) { left.push(u); continue; }
    const s = f.sides[u.foe], took = p.units[u.kind].leak;
    s.lives -= took; s.leaked += took;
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

/** Run to the next free post in a direction (`dir` -1 or 1 along the posts); it does not throw while it runs. */
export function hop(field: PathField, who: string, dir: number, now: number, p: PathParams): Did {
  const f = open(field, p), s = find(f, who);
  if (!s) return { error: 'Not on a post' };
  if (dir !== 1 && dir !== -1) return { error: 'Left or right' };
  const taken = new Set(f.shooters.filter((x) => x.side === s.side && x !== s).map((x) => x.post));
  for (let k = s.post + dir; k >= 0 && k < p.posts.length; k += dir) {
    if (taken.has(k)) continue;
    say(f, { at: now, kind: 'hop', side: s.side, who, what: `${s.post}>${k}` });
    s.post = k; s.idleUntil = now + p.hopMs;
    return { field: f };
  }
  return { error: 'No free post that way' };
}
/** Change to the next weapon; it does not throw while it changes. */
export function switchWeapon(field: PathField, who: string, now: number, p: PathParams): Did {
  const f = open(field, p), s = find(f, who);
  if (!s) return { error: 'Not on a post' };
  const names = Object.keys(p.weapons);
  s.weapon = names[(names.indexOf(s.weapon) + 1) % names.length];
  s.idleUntil = Math.max(s.idleUntil || 0, now + p.switchMs);
  say(f, { at: now, kind: 'switch', side: s.side, who, what: s.weapon });
  return { field: f };
}
/** The charged shot, at the furthest-along unit within its reach. With nothing there it is thrown away: it charges again all the same. */
export function bigShot(field: PathField, who: string, now: number, p: PathParams): Did {
  const f = open(field, p), s = find(f, who);
  if (!s) return { error: 'Not on a post' };
  if (now < (s.bigAt || 0)) return { error: 'Still charging' };
  if (!throwing(s, now)) return { error: 'Busy' };
  s.bigAt = now + p.bigMs;
  const u = bigTarget(f, s, p);
  if (!u) { say(f, { at: now, kind: 'miss', side: s.side, who }); return { field: f }; }
  const side = f.sides[s.side], hurt = p.big * (s.level || 1) * side.power;
  u.hp -= hurt; u.shot = true; tally(side, 'big', hurt);
  say(f, { at: now, kind: 'big', side: s.side, who, what: u.kind, pos: u.pos });
  if (u.hp <= 0) { f.units = f.units.filter((x) => x !== u); fell(f, u, now, p); }
  return { field: f };
}
/** What `who` has to spend. */
export const purseOf = (f: Pick<PathField, 'sides'>, who: string): number => { for (const s of f.sides || []) if (s?.purses && who in s.purses) return s.purses[who] || 0; return 0; };
function charge(f: PathField, side: number, who: string, cost: number): boolean {
  const s = f.sides[side], have = s.purses[who] || 0;
  if (have + 1e-9 < cost) return false;
  s.purses[who] = Math.max(0, have - cost);
  return true;
}
/** Pay for units that walk at the other side with the next wave (from your own purse). */
export function sendUnits(field: PathField, who: string, what: string, now: number, p: PathParams): Did {
  const f = open(field, p), s = find(f, who), k = p.sends[what];
  if (!s) return { error: 'Not on a post' };
  if (!k || !p.units[k.unit]) return { error: 'No such toy' };
  const foe = 1 - s.side;
  if (f.queue.filter((q) => q.foe === foe).length >= p.maxQueue) return { error: 'The next wave is full' };
  if (!charge(f, s.side, who, k.cost)) return { error: 'Not enough coins' };
  f.queue.push({ foe, send: what, by: who });
  f.sides[s.side].sent += 1;
  say(f, { at: now, kind: 'sent', side: s.side, who, what });
  return { field: f };
}
/** What the next level costs `s` (Infinity at the top). */
export const levelCost = (s: Pick<Shooter, 'level'>, p: PathParams) => p.levelCosts[(s.level || 1) - 1] ?? Infinity;
/** Go up a level (from your own purse). */
export function levelUp(field: PathField, who: string, now: number, p: PathParams): Did {
  const f = open(field, p), s = find(f, who);
  if (!s) return { error: 'Not on a post' };
  if ((s.level || 1) >= maxLevel(p)) return { error: 'Top level already' };
  if (!charge(f, s.side, who, levelCost(s, p))) return { error: 'Not enough coins' };
  s.level = (s.level || 1) + 1;
  f.sides[s.side].levels += 1;
  say(f, { at: now, kind: 'level', side: s.side, who, what: String(s.level) });
  return { field: f };
}
