// A path defence (theme-free: toys and elves, ants and sprinklers). One path runs between the two sides'
// bases; every player is a shooter standing on a post beside it, throwing by themselves at what is in
// range. Waves never stop and each is sturdier; a unit that gets to a base takes lives from it.
// Each wave both sides' units set out from their own base at the other; units of opposite sides that meet
// bump, one against one: they stand and knock each other about for a moment (`bumpMs`), then step round each
// other and walk on. A unit bumps once; after that it keeps to its own side of the path and walks past
// everything coming the other way. A side's shooters stand along its own half. Units a side pays for join its
// own wave. The engine can also fight over the path itself: when a wave is over, the side whose units got
// further along it takes a life from the other (`street`; off unless the rules set it).
// The path may fork (`forks`): for a stretch there are two branches, and each unit takes one or the other by
// chance (from the seed). On different branches units do not meet, and a shooter whose post is beside one
// branch (`postLanes`) reaches only that one.
// A unit is described from the side it walks at: `foe` is that side, `pos` how far it has got (0 where it set
// out, 1 that side's base), and a side's posts are places on that 0 to 1 line (`alongOf` turns it into a place
// on the one path, from side 0's base to side 1's).
// A fixed-step simulation advanced lazily to `now`: the same steps in the same order whoever asks and however
// often, nothing sent per frame (a screen glides each unit on from `asOf` at its speed, `unitAt`). Nothing
// here draws a random number: the waves follow from `seed`. Versioned: a result says which rules made it.

export const PATHS_VERSION = '5';

export interface PathUnitKind { hp: number; speed: number; /** How far behind the one in front it sets out. */ gap: number; /** Lives it takes when it arrives. */ leak: number; bounty: number; /** Hurt a second to a unit it has met. */ melee: number }
export interface PathWeapon { dps: number; /** Hurts every unit within this of its target too. */ splash?: number; /** Units in range walk at this share of their speed. */ slow?: number }
export interface PathSend { unit: string; count: number; cost: number }
/** One line of a wave's recipe: `base` units of `kind` from wave `from` on, `grow` more each wave after; only every
 *  `every`th wave, or with a `chance` (decided by the seed). */
/** A line of a wave: `base` of a kind from wave `from` (to wave `until`, when it has one), `grow` more each wave after. */
export interface WaveLine { kind: string; from: number; until?: number; base: number; grow?: number; every?: number; chance?: number }
export interface PathParams {
  version: string;
  roaming?: boolean;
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
  /** How long two units that have met stand and knock each other about before they step round each other. */
  bumpMs: number;
  /** How many paid-for groups may wait for one wave, a side. */
  maxQueue: number;
  /** A smaller side hits harder: this share of the way to the bigger side's size over its own (1: all of it). */
  evenUp: number;
  /** As each wave ends, the side whose units got at least this much further along the path than the other's
   *  takes a life from it (absent: the street is not fought over). */
  street?: number;
  /** The stretches where the path runs as two branches, as places along it from side 0's base (0) to side 1's
   *  (1). The set is the same from either end: with [a, b] there is [1 - b, 1 - a]. */
  forks?: PathFork[];
  /** Which branch (0 or 1) each post stands beside, where its place is on a fork. */
  postLanes?: number[];
  /** Which picture of the path the screens draw (the rules do not read it). */
  map?: number;
}
export interface PathFork { from: number; to: number }

/** The rules. Eight posts along each side's own half of the path: the first reaches the middle, where the two
 *  waves meet. */
// (The street is not fought over (`street` is absent): units pass each other and get to the bases, so lives are
//  taken there. `STREET_RULE` is that rule's number for a table that wants to try it.)
export const CLASH_PATHS: PathParams = {
  version: PATHS_VERSION, stepMs: 100, lives: 10, range: 0.1,
  posts: Array.from({ length: 8 }, (_, k) => Math.round((0.57 + 0.05 * k) * 1000) / 1000),
  weapons: { snowball: { dps: 5 }, cannon: { dps: 3, splash: 0.05 }, frost: { dps: 0, slow: 0.5 } },
  units: { soldier: { hp: 12, speed: 0.05, gap: 0.06, leak: 1, bounty: 2, melee: 1.5 }, mouse: { hp: 5, speed: 0.065, gap: 0.02, leak: 1, bounty: 1, melee: 1 }, brute: { hp: 40, speed: 0.03, gap: 0.08, leak: 3, bounty: 5, melee: 3 } },
  sends: { swarm: { unit: 'mouse', count: 4, cost: 8 }, brute: { unit: 'brute', count: 1, cost: 11 } },
  // a gentle opening: one soldier in each of the first two waves, so a new player can try the pad on something easy
  wave: [{ kind: 'soldier', from: 1, until: 2, base: 1 }, { kind: 'soldier', from: 3, base: 2.68, grow: 0.34 }, { kind: 'mouse', from: 3, base: 4, chance: 0.5 }, { kind: 'brute', from: 4, base: 1, every: 4 }],
  waveMs: 9000, firstWaveMs: 8000, toughen: 0.25, sturdy: 1, crowd: 2,
  levelUp: 0.5, levelCosts: [10, 18], big: 12, bigReach: 1.5, bigMs: 6000, hopMs: 1000, switchMs: 1500,
  purse: 4, trickle: 2, meleeReach: 0.03, bumpMs: 900, maxQueue: 6, evenUp: 1,
};
export const STREET_RULE = 0.02;

export interface PathUnit { id: string; /** The side it walks at. */ foe: number; kind: string; pos: number; hp: number; max: number; v: number; /** A shooter has hit it: stopping it pays its bounty (one that only ever fought other units pays nothing). */ shot?: true; /** Paid for by a player, not part of the wave: it pays no bounty (else every purchase would fund the next). */ sent?: true; /** The unit it has bumped into and when they part. */ vs?: string; until?: number; /** It has had its bump: it keeps to its own side of the path and walks past every unit it meets from now on. */ done?: true }
export interface Shooter { pos?: number; goal?: number; via?: number; lane?: number; goalLane?: number; character?: string; chosen?: boolean; id: string; side: number; post: number; weapon: string; level: number; /** It does not throw until then (a hop, a switch). */ idleUntil: number; /** When the charged shot is ready again. */ bigAt: number }
export const DEFENDERS = ['elf', 'snowman', 'penguin', 'reindeer', 'gingerbread', 'polar_bear'] as const;
export const defenderName = (kind: string) => kind === 'polar_bear' ? 'Polar bear' : kind.charAt(0).toUpperCase() + kind.slice(1);
export const defenderArt = (kind: string) => '/art/village/defenders/' + kind + '.png';
export const runnerPos = (s: Shooter, p: PathParams) => p.roaming ? s.pos ?? p.posts[s.post] : p.posts[s.post];
export function runnerBranch(s: Shooter, p: PathParams) {
  if (!p.roaming) return postBranch(s.side, s.post, p);
  const k = forkAt(p, alongOf(s.side, runnerPos(s, p)));
  return k < 0 ? -1 : 2 * k + (s.lane ?? 0);
}

/** Change branch by running to a shared junction. All distances use the enemy toy's direction. */
export function directRunner(s: Shooter, p: PathParams, goal: number, lane: number): Shooter {
  const pos = runnerPos(s, p), fork = runnerBranch(s, p);
  const turn = fork >= 0 && forkAt(p, alongOf(s.side, goal)) === Math.floor(fork / 2) && lane !== fork % 2;
  let via: number | undefined;
  if (turn) {
    const f = p.forks![Math.floor(fork / 2)], a = alongOf(s.side, f.from), b = alongOf(s.side, f.to);
    via = Math.abs(pos - a) + Math.abs(goal - a) <= Math.abs(pos - b) + Math.abs(goal - b) ? a : b;
  }
  const next = { ...s, pos, goal, goalLane: lane };
  delete next.via;
  if (via != null) next.via = via;
  if (fork < 0) next.lane = lane;
  return next;
}

export function walkRunner(s: Shooter, p: PathParams, ms: number) {
  if (s.goal == null) return;
  const pos = runnerPos(s, p), to = s.via ?? s.goal, dist = Math.min(Math.abs(to - pos), ms * 0.00016);
  s.pos = dist >= Math.abs(to - pos) ? to : pos + Math.sign(to - pos) * dist;
  if (s.via != null && s.pos === s.via) { delete s.via; s.lane = s.goalLane ?? 0; }
  if (forkAt(p, alongOf(s.side, s.pos)) < 0) s.lane = s.goalLane ?? 0;
  if (s.via == null && s.pos === s.goal) delete s.goal;
}
export interface PathSide {
  lives: number;
  /** Shooters hit this much harder (a smaller team: bigger team's size over its own). */
  power: number;
  members: string[];
  /** Who is here to be paid (a dropped phone's share goes to the rest). */
  active: string[];
  purses: Record<string, number>;
  stopped: number; leaked: number; sent: number; levels: number;
  /** Waves in which its units got further down the street than the other side's. */
  streets: number;
  /** Hurt done for this side, by what did it (a weapon's name, `big`, `melee`). */
  dealt: Record<string, number>;
}
export interface PathQueued { /** The side they will walk at. */ foe: number; send: string; by: string }
export type PathEventKind = 'wave' | 'died' | 'leak' | 'hop' | 'switch' | 'big' | 'miss' | 'sent' | 'level' | 'street';
export interface PathEvent { n: number; at: number; kind: PathEventKind; side: number; who?: string; what?: string; pos?: number; /** The branch it happened on, where the path forks. */ lane?: number }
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
  /** How far the units walking at each side have got in the wave that is on (0 to 1): `reach[0]` is how deep
   *  side 1's units are into side 0's end of the street. */
  reach: [number, number];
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
    if (n < line.from || (line.until != null && n > line.until) || !p.units[line.kind]) return;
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
/** The same for a side's post. */
export function postBranch(side: number, post: number, p: Pick<PathParams, 'forks' | 'posts' | 'postLanes'>): number {
  const k = forkAt(p, alongOf(side, p.posts[post] ?? 0));
  return k < 0 ? -1 : k * 2 + (p.postLanes?.[post] ? 1 : 0);
}
/** Can two things across the path from each other touch: both where it is one, or on the same branch? */
export const together = (a: number, b: number) => a < 0 || b < 0 || a === b;

const newSide = (p: PathParams, members: string[] = [], power = 1): PathSide =>
  ({ lives: p.lives, power, members, active: members, purses: Object.fromEntries(members.map((m) => [m, p.purse])), stopped: 0, leaked: 0, sent: 0, levels: 0, streets: 0, dealt: {} });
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
  const shooters = members.flatMap((ms, side) => { const posts = startPosts(ms.length, p); return ms.slice(0, p.posts.length).map((id, i): Shooter => ({ id, side, post: posts[i], ...(p.roaming ? { pos: p.posts[posts[i]], character: DEFENDERS[i % DEFENDERS.length] } : {}), weapon: first, level: 1, idleUntil: 0, bigAt: 0 })); });
  return {
    asOf: now, seed: seed | 0, wave: 0, nextWaveAt: now + p.firstWaveMs, units: [], shooters, queue: [], events: [], n: 0, ids: 0, reach: [0, 0],
    sides: [newSide(p, members[0], smallPower(big, members[0].length, p)), newSide(p, members[1], smallPower(big, members[1].length, p))],
  };
}

/** A stored field loses its empty lists and maps: put them back. */
export function wholePaths(f: PathField, p: PathParams): PathField {
  const side = (s: PathSide | undefined): PathSide => ({ ...newSide(p), ...s, members: s?.members || [], active: s?.active || [], purses: s?.purses || {}, dealt: s?.dealt || {} });
  return { ...f, wave: f.wave || 0, units: f.units || [], shooters: (f.shooters || []).map((s) => !p.roaming || s.character ? s : { ...s, pos: p.posts[s.post], character: DEFENDERS[Math.max(0, f.sides[s.side]?.members?.indexOf(s.id) ?? 0) % DEFENDERS.length] }), queue: f.queue || [], events: f.events || [], n: f.n || 0, ids: f.ids || 0, reach: [f.reach?.[0] || 0, f.reach?.[1] || 0], sides: [side(f.sides?.[0]), side(f.sides?.[1])] };
}
/** Every time in the field moved on by `ms` (the game was paused that long). */
export function shiftPaths(field: PathField, ms: number, p: PathParams): PathField {
  const f = wholePaths(field, p), later = (t: number) => (t ? t + ms : t);
  return { ...f, asOf: f.asOf + ms, nextWaveAt: f.nextWaveAt + ms, units: f.units.map((u) => (u.until ? { ...u, until: u.until + ms } : u)), events: f.events.map((e) => ({ ...e, at: e.at + ms })), shooters: f.shooters.map((s) => ({ ...s, idleUntil: later(s.idleUntil), bigAt: later(s.bigAt) })) };
}
/** A copy that may be changed in place. */
function open(field: PathField, p: PathParams): PathField {
  const f = wholePaths(field, p);
  return { ...f, units: f.units.map((u) => ({ ...u })), shooters: f.shooters.map((s) => ({ ...s })), queue: [...f.queue], events: [...f.events], reach: [f.reach[0], f.reach[1]],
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
/** The foes of `side` within `reach` of `at` on its line and not on another branch than `branch`, the furthest along first. */
const inReach = (f: PathField, side: number, at: number, reach: number, branch: number, p: PathParams) =>
  f.units.filter((u) => inPlay(u, side) && Math.abs(u.pos - at) <= reach + 1e-9 && together(branch, branchOf(f, u, p))).sort((a, b) => b.pos - a.pos || (a.id < b.id ? -1 : 1));
/** Everything a shooter has in range, the furthest along first. */
export const targetsOf = (f: PathField, s: Shooter, p: PathParams): PathUnit[] => inReach(f, s.side, runnerPos(s, p), reachOf(s, p), runnerBranch(s, p), p);
/** The unit a shooter is throwing at: the furthest along in range. */
export const aimOf = (f: PathField, s: Shooter, p: PathParams): PathUnit | null => targetsOf(f, s, p)[0] || null;
/** The unit a charged shot would go at: the furthest along within `bigReach` ranges. */
export const bigTarget = (f: PathField, s: Shooter, p: PathParams): PathUnit | null => inReach(f, s.side, runnerPos(s, p), p.range * p.bigReach, runnerBranch(s, p), p)[0] || null;
/** Is a shooter throwing at `at` (not in the middle of a hop or a switch)? */
export const throwing = (s: Pick<Shooter, 'idleUntil'>, at: number) => at > (s.idleUntil || 0);
/** What waits to join the next wave walking at `foe`, as unit kinds and how many. */
export function incoming(f: Pick<PathField, 'queue'>, foe: number, p: PathParams): Record<string, number> {
  const out: Record<string, number> = {};
  for (const q of f.queue || []) { const k = p.sends[q.send]; if (q.foe === foe && k) out[k.unit] = (out[k.unit] || 0) + k.count; }
  return out;
}

/** The next wave sets out, at both sides alike, with whatever was paid for; every member earns a little. */
/** Who took the street in the wave that is ending: the side whose units got further along it, by `street` at least. */
export const streetWinner = (f: Pick<PathField, 'reach'>, p: Pick<PathParams, 'street'>): number | null =>
  (p.street == null || Math.abs(f.reach[0] - f.reach[1]) < p.street ? null : f.reach[0] > f.reach[1] ? 1 : 0);

function spawn(f: PathField, at: number, p: PathParams) {
  // the wave that is ending: whoever pushed further down the street takes a life (a present) from the other side;
  // then the count starts again from where the units still walking have got to
  if (f.wave >= 1) {
    const won = streetWinner(f, p);
    if (won != null) { const lost = 1 - won; f.sides[lost].lives -= 1; f.sides[won].streets += 1; say(f, { at, kind: 'street', side: lost, pos: f.reach[lost] }); }
    f.reach = [0, 0];
    for (const u of f.units) if (u.pos > f.reach[u.foe]) f.reach[u.foe] = Math.min(1, u.pos);
  }
  f.wave += 1;
  const tough = toughAt(f.wave, p), kinds = waveOf(f.seed, f.wave, p);
  for (const foe of [0, 1]) {
    const extra = f.queue.filter((q) => q.foe === foe).flatMap((q) => { const k = p.sends[q.send]; return k ? Array.from({ length: k.count }, () => k.unit) : []; });
    let back = 0;
    [...kinds, ...extra].forEach((kind, i) => { f.ids += 1; const k = p.units[kind]; if (i) back += k.gap; f.units.push({ id: `u${f.ids}`, foe, kind, pos: -back, hp: k.hp * tough, max: k.hp * tough, v: k.speed, ...(i >= kinds.length ? { sent: true as const } : {}) }); });
    if (!p.roaming) pay(f.sides[foe], p.trickle * f.sides[foe].members.length);
  }
  f.queue = [];
  f.nextWaveAt += p.waveMs;
  say(f, { at, kind: 'wave', side: 0, what: String(f.wave) });
}
/** A unit is down: the side it walked at stopped it and shares its bounty. */
function fell(f: PathField, u: PathUnit, at: number, p: PathParams) {
  const s = f.sides[u.foe];
  s.stopped += 1;
  if (!p.roaming && u.shot && !u.sent) pay(s, p.units[u.kind].bounty);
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
  if (p.roaming) for (const s of f.shooters) walkRunner(s, p, dt);
  while (at >= f.nextWaveAt) spawn(f, f.nextWaveAt, p);
  // units of opposite sides that have met bump, one against one (from where everyone stood as the step
  // began), stand a moment knocking each other about, then step round each other; whoever has nobody to bump walks on
  part(f, at);
  const fight = pairs(f, p);
  for (const u of f.units) { const v = fight.get(u); if (v) { if (u.vs !== v.id) u.until = at + p.bumpMs; u.vs = v.id; } else { delete u.vs; delete u.until; } }
  for (const [u, v] of fight) { const hurt = (p.units[u.kind].melee * (u.max / p.units[u.kind].hp) * dt) / 1000; v.hp -= hurt; tally(f.sides[v.foe], 'melee', hurt); }
  // speeds (a slowing weapon in range halves it; a unit in a bump stands), then everyone walks
  for (const u of f.units) {
    let slow = 1;
    if (u.pos >= 0) for (const s of f.shooters) {
      const w = p.weapons[s.weapon];
      if (s.side === u.foe && w?.slow != null && w.slow < 1 && throwing(s, at) && Math.abs(u.pos - runnerPos(s, p)) <= reachOf(s, p) && together(runnerBranch(s, p), branchOf(f, u, p))) slow = Math.min(slow, w.slow);
    }
    u.v = fight.has(u) ? 0 : p.units[u.kind].speed * slow;
    u.pos = Math.min(1, u.pos + (u.v * dt) / 1000);
    if (u.pos > f.reach[u.foe]) f.reach[u.foe] = u.pos;
  }
  // every shooter who is not busy hurts what it is aiming at
  for (const s of f.shooters) {
    const w = p.weapons[s.weapon];
    if (!w?.dps || !throwing(s, at)) continue;
    const u = aimOf(f, s, p);
    if (!u) continue;
    const side = f.sides[s.side], hurt = (w.dps * powerOf(s, p) * side.power * dt) / 1000;
    for (const v of w.splash ? f.units.filter((x) => inPlay(x, s.side) && Math.abs(x.pos - u.pos) <= w.splash! && together(branchOf(f, x, p), branchOf(f, u, p))) : [u]) { v.hp -= hurt; v.shot = true; tally(side, s.weapon, hurt); }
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
/** Change weapon: to the one named, or with no name to the next one round. It does not throw while it changes. */
export function switchWeapon(field: PathField, who: string, now: number, p: PathParams, to?: string): Did {
  const f = open(field, p), s = find(f, who);
  if (!s) return { error: 'Not on a post' };
  const names = Object.keys(p.weapons);
  if (to != null && !names.includes(to)) return { error: 'No such launcher' };
  if (to === s.weapon) return { error: 'Already in your hands' };
  s.weapon = to ?? names[(names.indexOf(s.weapon) + 1) % names.length];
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
  const lane = branchOf(f, u, p);
  say(f, { at: now, kind: 'big', side: s.side, who, what: u.kind, pos: u.pos, ...(lane >= 0 ? { lane: lane % 2 } : {}) });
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
