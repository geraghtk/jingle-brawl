// The path defence (engines/paths.ts): waves from a seed, the same at both sides; shooters on posts throw by
// themselves at the furthest-along unit in range; hop, switch, the charged shot, paying for units and levels;
// a unit that arrives takes lives; bounties shared among who is here; a smaller side hits harder; on the one
// path opposing units stop and fight; and the same field however the clock is stepped.
import { describe, expect, it } from 'vitest';
import { NOW } from '../../testkit';
import { advance, aimOf, bigShot, bigTarget, busy, CLASH_PATHS as C, decided, healthOf, hop, incoming, levelCost, levelUp, maxLevel, newPaths, pairs, placeOf, postPlace, powerOf, purseOf, RACE_PATHS as P, reachOf, sendUnits, shiftPaths, smallPower, startPosts, switchWeapon, throwing, toughAt, unitAt, waveOf, wholePaths } from './paths';
import type { Did, PathField, PathParams, PathUnit } from './paths';

const M: [string[], string[]] = [['a', 'b'], ['c', 'd']];
const must = (d: Did): PathField => { if (!d.field) throw new Error(d.error); return d.field; };
/** A field no wave walks onto: only what a test puts on the path. */
const quiet = (p: PathParams = P, members = M): PathField => ({ ...newPaths(NOW, p, 7, members), nextWaveAt: NOW + 1e9 });
const unit = (id: string, foe: number, kind: string, pos: number, p: PathParams = P, hp = p.units[kind].hp): PathUnit => ({ id, foe, kind, pos, hp, max: hp, v: p.units[kind].speed });
const withUnits = (f: PathField, ...units: PathUnit[]): PathField => ({ ...f, units });
const put = (f: PathField, who: string, patch: Record<string, unknown>): PathField => ({ ...f, shooters: f.shooters.map((s) => (s.id === who ? { ...s, ...patch } : s)) });
const rich = (f: PathField, who: string, coins: number): PathField => ({ ...f, sides: f.sides.map((s) => (who in s.purses ? { ...s, purses: { ...s.purses, [who]: coins } } : s)) as PathField['sides'] });
const of = (f: PathField, id: string) => f.units.find((u) => u.id === id);
const elf = (f: PathField, id: string) => f.shooters.find((s) => s.id === id)!;

describe('the path defence: waves', () => {
  it('a wave follows from the seed alone, is the same at both sides, and each is sturdier than the last', () => {
    expect(waveOf(7, 1, P)).toEqual(['soldier', 'soldier']);
    expect(waveOf(7, 5, P)).toEqual(waveOf(7, 5, P));
    expect(waveOf(7, 4, P)).toContain('brute');                       // every fourth wave
    expect(waveOf(7, 3, P)).not.toContain('brute');
    expect(waveOf(7, 9, P).filter((k) => k === 'soldier').length).toBeGreaterThan(2);   // and more of them as it goes on
    const f = advance(newPaths(NOW, P, 7, M), NOW + P.firstWaveMs + 100, P);
    expect(f).toMatchObject({ wave: 1, nextWaveAt: NOW + P.firstWaveMs + P.waveMs });
    const at = (foe: number) => f.units.filter((u) => u.foe === foe).map((u) => [u.kind, u.pos, u.hp]);
    expect(at(0)).toEqual(at(1));
    expect(at(0)).toHaveLength(2);
    expect(toughAt(1, P)).toBe(1);
    expect(toughAt(3, P)).toBeCloseTo(1 + 2 * P.toughen);
    const later = advance(newPaths(NOW, P, 7, M), NOW + P.firstWaveMs + P.waveMs + 100, P);
    expect(Math.max(...later.units.map((u) => u.max))).toBeCloseTo(P.units.soldier.hp * (1 + P.toughen));
    // a crowd meets sturdier units, not more of them (twice the hands, twice the health)
    expect(toughAt(1, { ...P, crowd: 4 })).toBe(2);
    expect(toughAt(1, { ...P, crowd: 3 })).toBe(1.5);
    expect(waveOf(7, 5, { ...P, crowd: 4 })).toEqual(waveOf(7, 5, P));
  });

  it('every member earns a little each wave; someone who is not here does not: their share goes to the rest', () => {
    const f = advance(newPaths(NOW, P, 7, M), NOW + P.firstWaveMs + 100, P);
    for (const who of ['a', 'b', 'c', 'd']) expect(purseOf(f, who)).toBe(P.purse + P.trickle);
    const start = newPaths(NOW, P, 7, M);
    const gone = advance({ ...start, sides: [{ ...start.sides[0], active: ['a'] }, start.sides[1]] }, NOW + P.firstWaveMs + 100, P);
    expect(purseOf(gone, 'a')).toBe(P.purse + 2 * P.trickle);
    expect(purseOf(gone, 'b')).toBe(P.purse);
  });

  it('bringing the field up to date in one go or bit by bit gives the same field; a screen glides a unit between the steps', () => {
    let f = newPaths(NOW, P, 11, M);
    f = must(hop(advance(f, NOW + 3000, P), 'a', 1, NOW + 3000, P));
    f = must(switchWeapon(advance(f, NOW + 5200, P), 'c', NOW + 5200, P));
    f = must(sendUnits(advance(rich(f, 'b', 30), NOW + 6100, P), 'b', 'brute', NOW + 6100, P));
    const once = advance(f, NOW + 60_000, P);
    let slow = f;
    for (let t = NOW + 6100; t <= NOW + 60_000; t += 73) slow = advance(slow, t, P);
    expect(advance(slow, NOW + 60_000, P)).toEqual(once);
    expect(once.wave).toBeGreaterThan(5);
    expect(once.events.length).toBeLessThanOrEqual(16);                // (events are capped)
    const u = { pos: 0.2, v: 0.05 };
    expect(unitAt(u, NOW, NOW + 500)).toBeCloseTo(0.225);
    expect(unitAt({ pos: 0.99, v: 0.05 }, NOW, NOW + 5000)).toBe(1);
    // and the one path likewise
    const clash = newPaths(NOW, C, 11, M);
    let bit = clash;
    for (let t = NOW; t <= NOW + 40_000; t += 130) bit = advance(bit, t, C);
    expect(advance(bit, NOW + 40_000, C)).toEqual(advance(clash, NOW + 40_000, C));
  });

  it('a stored field with its empty lists gone reads whole again; moving every time on leaves the field as it was', () => {
    const f = quiet();
    const stored = { ...f, units: undefined, queue: undefined, events: undefined } as unknown as PathField;
    expect(wholePaths(stored, P)).toMatchObject({ units: [], queue: [], events: [] });
    const busyField = advance(must(hop(must(bigShot(newPaths(NOW, P, 3, M), 'b', NOW, P)), 'a', 1, NOW, P)), NOW + 4000, P);
    const moved = shiftPaths(busyField, 30_000, P);
    expect(moved).toMatchObject({ asOf: busyField.asOf + 30_000, nextWaveAt: busyField.nextWaveAt + 30_000 });
    expect(elf(moved, 'a').idleUntil).toBe(elf(busyField, 'a').idleUntil + 30_000);
    expect(elf(moved, 'b').bigAt).toBe(elf(busyField, 'b').bigAt + 30_000);
    expect(elf(moved, 'c').bigAt).toBe(0);                             // (never thrown: nothing to move)
    expect(moved.events.map((e) => e.at)).toEqual(busyField.events.map((e) => e.at + 30_000));
    expect(moved.units).toEqual(busyField.units);
    // a pause of any length: the field after it is the field there would have been
    expect(advance(shiftPaths(busyField, 30_000, P), NOW + 50_000, P)).toEqual(shiftPaths(advance(busyField, NOW + 20_000, P), 30_000, P));
  });
});

describe('the path defence: shooters', () => {
  it('everyone starts on a post of their own, spread along the path, with the first weapon', () => {
    expect(startPosts(2, P)).toEqual([2, 6]);
    expect(new Set(startPosts(8, P)).size).toBe(8);
    const f = quiet();
    expect(f.shooters.map((s) => [s.id, s.side, s.post, s.weapon, s.level])).toEqual([['a', 0, 2, 'snowball', 1], ['b', 0, 6, 'snowball', 1], ['c', 1, 2, 'snowball', 1], ['d', 1, 6, 'snowball', 1]]);
    expect(postPlace(1, 2, P)).toEqual({ path: 1, along: P.posts[2] });
  });

  it('a shooter throws by itself at the furthest-along unit in range, and at nothing out of range or on the other path', () => {
    const post = P.posts[2];
    const f = withUnits(quiet(), unit('lead', 0, 'soldier', post + 0.02), unit('behind', 0, 'soldier', post - 0.04), unit('far', 0, 'soldier', post + 0.2), unit('theirs', 1, 'soldier', 0.5));
    expect(aimOf(f, elf(f, 'a'), P)?.id).toBe('lead');
    const g = advance(f, NOW + 1000, P);
    expect(of(g, 'lead')!.hp).toBeCloseTo(P.units.soldier.hp - P.weapons.snowball.dps);
    expect(of(g, 'behind')!.hp).toBe(P.units.soldier.hp);
    expect(of(g, 'far')!.hp).toBe(P.units.soldier.hp);
    expect(of(g, 'theirs')!.hp).toBe(P.units.soldier.hp);
    expect(healthOf(of(g, 'lead')!)).toBeCloseTo(7 / 12);
    // it falls: the side it walked at stopped it, and its bounty is shared between the two who are here
    const done = advance(withUnits(quiet(), unit('lead', 0, 'soldier', post, P, 6)), NOW + 3000, P);
    expect(of(done, 'lead')).toBeUndefined();
    expect(done.sides[0].stopped).toBe(1);
    expect(purseOf(done, 'a')).toBeCloseTo(P.purse + P.units.soldier.bounty / 2);
    expect(purseOf(done, 'b')).toBeCloseTo(P.purse + P.units.soldier.bounty / 2);
    expect(purseOf(done, 'c')).toBe(P.purse);
    expect(done.events.some((e) => e.kind === 'died' && e.side === 0)).toBe(true);
  });

  it('a dropped member\'s share of a bounty goes to the teammates who are here', () => {
    const f0 = withUnits(quiet(), unit('lead', 0, 'soldier', P.posts[2], P, 6));
    const f = { ...f0, sides: [{ ...f0.sides[0], active: ['b'] }, f0.sides[1]] as PathField['sides'] };
    const done = advance(f, NOW + 3000, P);
    expect(purseOf(done, 'b')).toBe(P.purse + P.units.soldier.bounty);
    expect(purseOf(done, 'a')).toBe(P.purse);
  });

  it('a smaller side throws harder: the bigger side\'s size over its own', () => {
    const f = withUnits(quiet(P, [['a', 'b', 'c'], ['d', 'e', 'f', 'g']]), unit('x', 0, 'brute', 0), unit('y', 1, 'brute', 0));
    expect(f.sides.map((s) => s.power)).toEqual([4 / 3, 1]);
    expect(smallPower(4, 4, P)).toBe(1);
    expect(smallPower(3, 2, P)).toBe(1.5);
    expect(smallPower(4, 3, { evenUp: 0.5 })).toBeCloseTo(1 + 1 / 6);      // (a knob: only part of the way)
    expect(newPaths(NOW, { ...P, evenUp: 0 }, 7, [['a'], ['b', 'c']]).sides.map((s) => s.power)).toEqual([1, 1]);
    const a = put(put(put(f, 'a', { post: 0 }), 'b', { post: 7 }), 'c', { post: 6 });
    const d = ['e', 'f', 'g'].reduce((x, id, i) => put(x, id, { post: 5 + i }), put(a, 'd', { post: 0 }));
    const g = advance(d, NOW + 2000, P);                               // (each brute walks into its first post's range)
    const hurt = (id: string) => P.units.brute.hp - of(g, id)!.hp;
    expect(hurt('x')).toBeGreaterThan(0);
    expect(hurt('x') / hurt('y')).toBeCloseTo(4 / 3);
  });

  it('hop: to the next free post that way, past an occupied one; it does not throw for a second', () => {
    let f = put(quiet(), 'b', { post: 3 });
    f = withUnits(f, unit('x', 0, 'brute', P.posts[4]));
    const hopped = must(hop(f, 'a', 1, NOW, P));
    expect(elf(hopped, 'a')).toMatchObject({ post: 4, idleUntil: NOW + P.hopMs });   // (3 is b's)
    expect(hopped.events.at(-1)).toMatchObject({ kind: 'hop', who: 'a', what: '2>4' });
    expect(throwing(elf(hopped, 'a'), NOW + 500)).toBe(false);
    const during = advance(hopped, NOW + P.hopMs, P);
    expect(of(during, 'x')!.hp).toBe(P.units.brute.hp);                 // running: not throwing
    const after = advance(hopped, NOW + P.hopMs + 1000, P);
    expect(of(after, 'x')!.hp).toBeCloseTo(P.units.brute.hp - P.weapons.snowball.dps);
    // the other team's elf on the same number is on another path: it is not in the way
    expect(elf(must(hop(put(f, 'c', { post: 1 }), 'a', -1, NOW, P)), 'a').post).toBe(1);
    expect(hop(put(f, 'a', { post: 0 }), 'a', -1, NOW, P).error).toMatch(/No free post/);
    expect(hop(put(put(f, 'a', { post: 6 }), 'b', { post: 7 }), 'a', 1, NOW, P).error).toMatch(/No free post/);
    expect(hop(f, 'a', 2, NOW, P).error).toBeDefined();
    expect(hop(f, 'nobody', 1, NOW, P).error).toBeDefined();
  });

  it('switch: snowball, cannon, frost, and round again; it does not throw while it changes', () => {
    const f = withUnits(quiet(), unit('x', 0, 'brute', P.posts[2]));
    const one = must(switchWeapon(f, 'a', NOW, P));
    expect(elf(one, 'a')).toMatchObject({ weapon: 'cannon', idleUntil: NOW + P.switchMs });
    expect(of(advance(one, NOW + P.switchMs, P), 'x')!.hp).toBe(P.units.brute.hp);
    expect(of(advance(one, NOW + P.switchMs + 1000, P), 'x')!.hp).toBeCloseTo(P.units.brute.hp - P.weapons.cannon.dps);
    const two = must(switchWeapon(one, 'a', NOW + 2000, P));
    expect(elf(two, 'a').weapon).toBe('frost');
    expect(elf(must(switchWeapon(two, 'a', NOW + 4000, P)), 'a').weapon).toBe('snowball');
    expect(elf(one, 'b').weapon).toBe('snowball');                      // (only the one who pressed)
  });

  it('the cannon hurts less, and everything near its target too; the frost hurts nothing and halves the pace', () => {
    const post = P.posts[2], splash = P.weapons.cannon.splash!;
    const crowd = withUnits(put(quiet(), 'a', { weapon: 'cannon' }), unit('lead', 0, 'mouse', post), unit('near', 0, 'mouse', post - splash * 0.8), unit('apart', 0, 'mouse', post - splash * 1.8));
    const g = advance(crowd, NOW + 1000, P);
    expect(of(g, 'lead')!.hp).toBeCloseTo(P.units.mouse.hp - P.weapons.cannon.dps);
    expect(of(g, 'near')!.hp).toBeCloseTo(P.units.mouse.hp - P.weapons.cannon.dps);
    expect(of(g, 'apart')!.hp).toBe(P.units.mouse.hp);
    expect(P.weapons.cannon.dps).toBeLessThan(P.weapons.snowball.dps);
    const cold = withUnits(put(quiet(), 'a', { weapon: 'frost' }), unit('slow', 0, 'brute', post), unit('free', 0, 'brute', post + 0.3));
    const h = advance(cold, NOW + 1000, P);
    expect(of(h, 'slow')!).toMatchObject({ hp: P.units.brute.hp, v: P.units.brute.speed * 0.5 });
    expect(of(h, 'slow')!.pos).toBeCloseTo(post + P.units.brute.speed * 0.5);
    expect(of(h, 'free')!.v).toBe(P.units.brute.speed);
  });

  it('the Big One: the furthest-along unit within one and a half ranges, hurt by level, once every six seconds; with nothing there it is thrown away', () => {
    const post = P.posts[2];
    const f = withUnits(quiet(), unit('edge', 0, 'brute', post + P.range * 1.4), unit('close', 0, 'brute', post), unit('out', 0, 'brute', post + P.range * 1.7));
    expect(aimOf(f, elf(f, 'a'), P)?.id).toBe('close');                 // (its own throw does not reach the edge)
    expect(bigTarget(f, elf(f, 'a'), P)?.id).toBe('edge');
    const shot = must(bigShot(f, 'a', NOW, P));
    expect(of(shot, 'edge')!.hp).toBe(P.units.brute.hp - P.big);
    expect(of(shot, 'out')!.hp).toBe(P.units.brute.hp);
    expect(elf(shot, 'a').bigAt).toBe(NOW + P.bigMs);
    expect(bigShot(shot, 'a', NOW + P.bigMs - 100, P).error).toMatch(/charging/);
    expect(of(must(bigShot(shot, 'a', NOW + P.bigMs, P)), 'edge')!.hp).toBe(P.units.brute.hp - 2 * P.big);
    expect(of(must(bigShot(put(f, 'a', { level: 3 }), 'a', NOW, P)), 'edge')!.hp).toBe(P.units.brute.hp - 3 * P.big);
    // not in the middle of a hop
    expect(bigShot(must(hop(f, 'a', 1, NOW, P)), 'a', NOW + 200, P).error).toMatch(/Busy/);
    // a soldier falls to it: stopped, and its bounty shared
    const kill = must(bigShot(withUnits(quiet(), unit('s', 0, 'soldier', post)), 'a', NOW, P));
    expect(kill.units).toEqual([]);
    expect(kill.sides[0].stopped).toBe(1);
    expect(purseOf(kill, 'a')).toBe(P.purse + 1);
    // nothing in reach: a miss, and it charges again all the same
    const miss = must(bigShot(quiet(), 'a', NOW, P));
    expect(miss.events.at(-1)).toMatchObject({ kind: 'miss', who: 'a' });
    expect(elf(miss, 'a').bigAt).toBe(NOW + P.bigMs);
  });

  it('a level: 10 coins, then 18, from your own purse; half as hard again each time; three is the top', () => {
    const f = withUnits(rich(quiet(), 'a', 30), unit('x', 0, 'brute', P.posts[2]));
    expect(levelUp(f, 'b', NOW, P).error).toMatch(/Not enough coins/);  // (b has 4)
    expect(levelCost(elf(f, 'a'), P)).toBe(10);
    const two = must(levelUp(f, 'a', NOW, P));
    expect(elf(two, 'a').level).toBe(2);
    expect(purseOf(two, 'a')).toBe(20);
    expect(purseOf(two, 'b')).toBe(P.purse);
    expect(levelCost(elf(two, 'a'), P)).toBe(18);
    const three = must(levelUp(two, 'a', NOW, P));
    expect(purseOf(three, 'a')).toBe(2);
    expect(maxLevel(P)).toBe(3);
    expect(levelUp(rich(three, 'a', 99), 'a', NOW, P).error).toMatch(/Top level/);
    expect(three.sides[0].levels).toBe(2);
    expect([1, 2, 3].map((level) => powerOf({ level }, P))).toEqual([1, 1.5, 2]);
    expect(of(advance(three, NOW + 1000, P), 'x')!.hp).toBeCloseTo(P.units.brute.hp - 2 * P.weapons.snowball.dps);
    expect(reachOf({ level: 3, weapon: 'frost' }, P)).toBeCloseTo(2 * P.range);   // (a frost launcher reaches further instead)
    expect(reachOf({ level: 3, weapon: 'snowball' }, P)).toBe(P.range);
  });
});

describe('the path defence: paying for units', () => {
  const soon = (p: PathParams) => ({ ...rich(newPaths(NOW, p, 7, M), 'a', 20), nextWaveAt: NOW + 1000 });

  it('it comes out of the sender\'s own purse, and what cannot be paid for is refused', () => {
    const f = soon(P);
    expect(sendUnits(f, 'b', 'swarm', NOW, P).error).toMatch(/Not enough coins/);
    expect(sendUnits(f, 'a', 'reindeer', NOW, P).error).toBeDefined();
    const sent = must(sendUnits(f, 'a', 'swarm', NOW, P));
    expect(purseOf(sent, 'a')).toBe(20 - P.sends.swarm.cost);
    for (const who of ['b', 'c', 'd']) expect(purseOf(sent, who)).toBe(P.purse);
    expect(sent.queue).toEqual([{ foe: 1, send: 'swarm', by: 'a' }]);
    expect(incoming(sent, 1, P)).toEqual({ mouse: 4 });
    expect(incoming(sent, 0, P)).toEqual({});
    expect(sent.sides[0].sent).toBe(1);
    const brute = must(sendUnits(sent, 'a', 'brute', NOW, P));
    expect(purseOf(brute, 'a')).toBe(20 - P.sends.swarm.cost - P.sends.brute.cost);
    expect(incoming(brute, 1, P)).toEqual({ mouse: 4, brute: 1 });
    // a wave only takes so many paid-for groups
    let full = rich(f, 'a', 999);
    for (let i = 0; i < P.maxQueue; i++) full = must(sendUnits(full, 'a', 'swarm', NOW, P));
    expect(sendUnits(full, 'a', 'swarm', NOW, P).error).toMatch(/full/);
  });

  it('the race: they join the next wave on the OTHER team\'s path', () => {
    const g = advance(must(sendUnits(soon(P), 'a', 'swarm', NOW, P)), NOW + 1100, P);
    const theirs = g.units.filter((u) => u.foe === 1), ours = g.units.filter((u) => u.foe === 0);
    expect(ours.map((u) => u.kind)).toEqual(['soldier', 'soldier']);
    expect(theirs.map((u) => u.kind)).toEqual(['soldier', 'soldier', 'mouse', 'mouse', 'mouse', 'mouse']);
    expect(theirs.filter((u) => u.sent).map((u) => u.kind)).toEqual(['mouse', 'mouse', 'mouse', 'mouse']);
    for (const u of theirs) expect(placeOf(u.foe, Math.max(0, u.pos), P).path).toBe(1);   // team B's own path
    expect(g.queue).toEqual([]);
  });

  it('the clash: they join the sender\'s OWN wave, setting out from its own tree at the other', () => {
    const g = advance(must(sendUnits(soon(C), 'a', 'swarm', NOW, C)), NOW + 1100, C);
    const ours = g.units.filter((u) => u.foe === 1);                      // team A's toys walk at team B
    expect(ours.map((u) => u.kind)).toEqual(['soldier', 'soldier', 'mouse', 'mouse', 'mouse', 'mouse']);
    expect(g.units.filter((u) => u.foe === 0).map((u) => u.kind)).toEqual(['soldier', 'soldier']);
    for (const u of ours) expect(placeOf(u.foe, Math.max(0, u.pos), C)).toMatchObject({ path: 0 });
    expect(placeOf(1, 0, C).along).toBe(0);                               // team A's tree is the path's start
    expect(placeOf(0, 0, C).along).toBe(1);                               // and team B's toys set out from its end
  });

  it('a paid-for unit pays no bounty when it is stopped (a wave\'s unit does)', () => {
    const post = P.posts[2];
    const f = withUnits(quiet(), { ...unit('paid', 0, 'soldier', post, P, 6), sent: true });
    const done = advance(f, NOW + 4000, P);
    expect(done.sides[0].stopped).toBe(1);
    expect(purseOf(done, 'a')).toBe(P.purse);
  });
});

describe('the path defence: arriving, and the one path', () => {
  it('a unit that arrives takes a life (the brute three), and it is decided when a side has none', () => {
    const f = withUnits(quiet(), unit('s', 0, 'soldier', 0.99), unit('b', 1, 'brute', 0.99));
    const g = advance(f, NOW + 1000, P);
    expect(g.sides.map((s) => s.lives)).toEqual([P.lives - 1, P.lives - 3]);
    expect(g.sides.map((s) => s.leaked)).toEqual([1, 3]);
    expect(g.units).toEqual([]);
    expect(busy(g)).toBe(false);
    expect(g.events.filter((e) => e.kind === 'leak').map((e) => [e.side, e.what])).toEqual([[0, 'soldier'], [1, 'brute']]);
    expect(decided(g)).toBe(false);
    expect(decided(g, true)).toBe(true);                                // sudden death: one life apart is enough
    // the last lives: the field stops there
    const last = { ...f, sides: [{ ...f.sides[0], lives: 1 }, f.sides[1]] as PathField['sides'] };
    const over = advance(last, NOW + 60_000, P);
    expect(over.sides[0].lives).toBe(0);
    expect(decided(over)).toBe(true);
    expect(over.asOf).toBeLessThan(NOW + 2000);
    // in sudden death it stops the moment a life is taken
    const sudden = advance(withUnits(quiet(), unit('s', 0, 'soldier', 0.99)), NOW + 60_000, P, { sudden: true });
    expect(sudden.sides.map((s) => s.lives)).toEqual([P.lives - 1, P.lives]);
    expect(sudden.asOf).toBeLessThan(NOW + 2000);
  });

  it('the clash: units of opposite sides that meet stop and fight, one against one; an extra one walks on past', () => {
    // (team B's elves stand back by their tree, out of this)
    const f = withUnits(put(put(quiet(C), 'c', { post: 7 }), 'd', { post: 6 }), unit('ours', 1, 'soldier', 0.45, C), unit('theirs', 0, 'soldier', 0.45, C), unit('extra', 1, 'soldier', 0.38, C));
    const met = advance(f, NOW + 3000, C);
    expect(of(met, 'ours')!.v).toBe(0);
    expect(of(met, 'theirs')!.v).toBe(0);
    expect(of(met, 'ours')!.pos + of(met, 'theirs')!.pos).toBeGreaterThan(1 - C.meleeReach - 1e-9);
    expect(of(met, 'ours')!.hp).toBeLessThan(C.units.soldier.hp);
    expect(of(met, 'ours')!.hp).toBeCloseTo(of(met, 'theirs')!.hp);
    expect(pairs(met, C).get(of(met, 'ours')!)?.id).toBe('theirs');
    expect(of(met, 'extra')!.v).toBe(C.units.soldier.speed);            // nobody left to fight it
    // two of a kind fall together; neither was hit by an elf, so nobody is paid
    const done = advance(f, NOW + 9000, C);
    expect(of(done, 'ours')).toBeUndefined();
    expect(of(done, 'theirs')).toBeUndefined();
    expect(done.sides.map((s) => s.stopped)).toEqual([1, 1]);
    for (const who of ['a', 'b', 'c', 'd']) expect(purseOf(done, who)).toBe(C.purse);
    expect(of(done, 'extra')!.pos).toBeGreaterThan(0.55);
    // a brute beats a soldier and walks on
    const uneven = advance(withUnits(quiet(C), unit('brute', 1, 'brute', 0.3, C), unit('soldier', 0, 'soldier', 0.3, C)), NOW + 11_000, C);
    expect(of(uneven, 'soldier')).toBeUndefined();
    expect(of(uneven, 'brute')!.hp).toBeLessThan(C.units.brute.hp);
    expect(of(uneven, 'brute')!.v).toBe(C.units.brute.speed);
    // in the race nobody meets: each team's toys are on its own path
    expect(pairs(withUnits(quiet(P), unit('x', 1, 'soldier', 0.49), unit('y', 0, 'soldier', 0.49)), P).size).toBe(0);
  });

  it('the clash: a team\'s posts are on its own half, and the first reaches the middle where the waves meet', () => {
    expect(C.posts).toHaveLength(8);
    expect(P.posts).toHaveLength(8);
    for (const q of C.posts) expect(q).toBeGreaterThan(0.5);
    expect(C.posts[0] - C.range).toBeLessThan(0.5 - C.meleeReach / 2);
    expect(postPlace(0, 0, C).along).toBeCloseTo(1 - C.posts[0]);       // team A's are near the path's start (its tree)
    expect(postPlace(1, 0, C).along).toBe(C.posts[0]);
  });
});
