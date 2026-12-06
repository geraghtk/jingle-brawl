// The shared simulator itself (arena-sim.ts): the same seed gives the same game, a table is dealt alike to both
// sides, and each part of a simulated person does what it says (a fumble, a look away, a dropped phone, a reaction).
import { describe, expect, it } from 'vitest';
import { line, PEOPLE, playMany, said, share, simGame, summarize, TABLES, withNumber } from './arena-sim';

void PEOPLE; void TABLES;
import type { Person, SimStep } from './arena-sim';
import { arenaOf } from '../core/minigames/runtime';
import { CHALLENGES } from '../core/minigames/gremlin/challenges';
import type { GremlinState } from '../core/minigames/gremlin/gremlin';

const G = { gameId: 'pass_the_gremlin', mode: 'party_with_duelists' as const, players: 5 };

describe('one simulated game', () => {
  it('is the same game from the same seed, and another from another', () => {
    const a = simGame({ ...G, seed: 3 }), b = simGame({ ...G, seed: 3 }), c = simGame({ ...G, seed: 4 });
    expect([a.winner, a.reason, a.ms, a.presses]).toEqual([b.winner, b.reason, b.ms, b.presses]);
    expect([c.ms, c.presses]).not.toEqual([a.ms, a.presses]);
    expect(a.ended).toBe(true);
    expect(a.status).toBe('resolved');
  });
  it('says who lost and the points the result gave', () => {
    const g = simGame({ ...G, seed: 3 });
    expect(g.losers.length).toBeGreaterThan(0);
    expect(g.winners).not.toContain(g.losers[0]);
    expect(Object.keys(g.rewards).length).toBeGreaterThan(0);
    expect(Object.values(g.rewards).every((n) => typeof n === 'number')).toBe(true);
  });
  it('plays any registered game in any of its modes, a team game with the sizes asked for', () => {
    const t = simGame({ gameId: 'mecha_santa', players: [3, 2], seed: 1 });
    expect(t.mode).toBe('captain_teams');
    expect(t.teams).toEqual([['p1', 'p3', 'p4'], ['p2', 'p5']]);
    expect(simGame({ gameId: 'nutcracker_knockout', players: 2, seed: 1 }).mode).toBe('direct_duel');
    expect(simGame({ gameId: 'reindeer_ring_toss', mode: 'free_for_all', players: 4, seed: 1 }).winner).toBeNull();
    expect(() => simGame({ gameId: 'no_such_game', players: 2, seed: 1 })).toThrow('no such game');
  });
  it('gives neither seat the first press every time: a duel between two alike is won about as often from either seat', () => {
    const r = playMany({ gameId: 'nutcracker_knockout', players: 2, games: 120 });
    expect(r.a.p).toBeGreaterThan(0.4); expect(r.a.p).toBeLessThan(0.6);
  });
  it('keeps the game\'s own log when asked', () => {
    const g = simGame({ ...G, seed: 3, trace: true });
    expect(g.trace!.length).toBeGreaterThan(2);
    expect(g.trace![0]).toMatch(/^\s+0\.0 s {2}/);
    expect(simGame({ ...G, seed: 3 }).trace).toBeUndefined();
  });
});

describe('a simulated person', () => {
  const steady: Person = { react: 700, spread: 1 };
  it('who fumbles presses less, and the fumbles are counted', () => {
    const clean = playMany({ ...G, games: 20, people: [steady] }), clumsy = playMany({ ...G, games: 20, people: [{ ...steady, slip: 0.4 }] });
    expect(clean.fumbled).toBe(0);
    expect(clumsy.fumbled).toBeGreaterThan(0.3); expect(clumsy.fumbled).toBeLessThan(0.5);
  });
  it('who reacts slower presses less often in the same game', () => {
    const fast = playMany({ gameId: 'reindeer_ring_toss', mode: 'direct_duel', players: 2, games: 20, people: [{ react: 300, spread: 0 }] });
    const slow = playMany({ gameId: 'reindeer_ring_toss', mode: 'direct_duel', players: 2, games: 20, people: [{ react: 2500, spread: 0 }] });
    expect(slow.pressesEach).toBeLessThan(fast.pressesEach);
  });
  it('who keeps looking away presses less', () => {
    const here = playMany({ ...G, games: 20, people: [steady] }), away = playMany({ ...G, games: 20, people: [{ ...steady, lapse: 0.5, lapseMs: 3000 }] });
    expect(away.pressesEach).toBeLessThan(here.pressesEach * 0.8);
  });
  it('whose phone drops out presses nothing while it is out', () => {
    const g = simGame({ ...G, seed: 2, people: (seat) => (seat === 2 ? { ...steady, drop: { at: 0, for: 600_000 } } : steady) });
    expect(g.presses.p3).toBe(0);
    expect(g.presses.p1 + g.presses.p2 + g.presses.p4 + g.presses.p5).toBeGreaterThan(0);
    expect(g.ended).toBe(true);
  });
  it('a way of playing only ever presses what it chooses from', () => {
    const none = simGame({ ...G, seed: 2, choose: () => [], maxMs: 20_000 });
    expect(Object.values(none.presses).every((n) => n === 0)).toBe(true);
  });
  it('a way of playing may press what it was not offered, and is told the game, its state, the time and the dice of the people', () => {
    const mine = new WeakSet<object>();
    let wrong = 0, asked = 0;
    simGame({ ...G, seed: 2, choose: (offers, _id, _team, at) => {
      asked += 1;
      expect(at.state).toBe(arenaOf(at.game)!.state);
      expect(at.rng()).toBeLessThan(1);
      const s = at.state as GremlinState;
      return (offers as { kind: string }[]).map((o) => {
        if (o.kind !== 'answer') return o;
        const miss = { kind: 'answer', value: CHALLENGES[s.challenge.kind].miss(s.challenge, at.now) };
        mine.add(miss); return miss;
      });
    }, watch: (s) => { if (s.action && mine.has(s.action as object)) wrong += 1; } });
    expect(asked).toBeGreaterThan(0);
    expect(wrong).toBeGreaterThan(0);                 // the room took wrong answers it never offered
  });
  it('a watcher is told of every press the room took and every deadline, with the state before and after', () => {
    const steps: SimStep[] = [];
    const g = simGame({ ...G, seed: 3, watch: (s) => steps.push(s) });
    const pressed = steps.filter((s) => s.who);
    expect(pressed.length).toBe(Object.values(g.presses).reduce((a, b) => a + b, 0));
    expect(steps.some((s) => !s.who && s.action === undefined)).toBe(true);
    expect(steps.every((s) => s.before !== s.after)).toBe(true);
    expect(steps[steps.length - 1].after).toBe(g.state);
    expect(steps.map((s) => s.at)).toEqual([...steps.map((s) => s.at)].sort((a, b) => a - b));
  });
  it('a function dealing people is told each seat\'s place in its team, the captain first', () => {
    const places: Record<string, [number | null, number]> = {};
    simGame({ gameId: 'mecha_santa', players: [3, 2], seed: 1, maxMs: 1000, people: (_s, id, team, place) => { places[id] = [team, place]; return { react: 700 }; } });
    expect(places).toEqual({ p1: [0, 0], p2: [1, 0], p3: [0, 1], p4: [0, 2], p5: [1, 1] });
  });
  it('a list of people is dealt alike to both sides: the two duelists are both its first person', () => {
    const mixed: Person[] = [{ react: 300, spread: 0 }, { react: 3000, spread: 0 }];
    const g = simGame({ gameId: 'reindeer_ring_toss', mode: 'party_with_duelists', players: 4, seed: 5, people: mixed });
    expect(Math.abs(g.presses.p1 - g.presses.p2)).toBeLessThan(Math.abs(g.presses.p1 - g.presses.p3));   // the duelists are both the quick one
  });
});

describe('many games', () => {
  it('a share says how sure it is: wider for fewer games, and never outside 0 to 1', () => {
    const few = share(6, 10), many = share(600, 1000);
    expect(few.p).toBe(0.6); expect(many.p).toBe(0.6);
    expect(few.hi - few.lo).toBeGreaterThan((many.hi - many.lo) * 5);
    expect(few.lo).toBeGreaterThan(0.3); expect(few.hi).toBeLessThan(0.85);
    expect(share(0, 20).lo).toBe(0); expect(share(20, 20).hi).toBe(1);
    expect(share(0, 0)).toMatchObject({ p: 0, lo: 0, hi: 1 });
    expect(said(share(52, 100))).toBe('52% (42 to 62)');
  });
  it('are summed up: who won, how long, how they ended', () => {
    const r = playMany({ ...G, games: 12 });
    expect(r.games).toBe(12);
    expect(r.a.k + r.b.k + r.none.k).toBe(12);
    expect(r.stuck).toBe(0);
    expect(r.secsLo).toBeLessThanOrEqual(r.secs); expect(r.secs).toBeLessThanOrEqual(r.secsHi);
    expect(Object.values(r.reasons).reduce((s, x) => s + x, 0)).toBeCloseTo(1);
    expect(summarize(r.all).a).toEqual(r.a);
    expect(line('gremlin', r)).toContain('presses a seat');
    expect(playMany({ ...G, games: 3, from: 40 }).all.map((g) => g.seed)).toEqual([40, 41, 42]);
  });
  it('one number of a game\'s rules can be changed by its path, leaving the rest alone', () => {
    const c = { rules: { units: { brute: { hp: 40, speed: 0.03 } } }, bellMs: 90_000 };
    const d = withNumber(c, 'rules.units.brute.hp', 60);
    expect(d).toEqual({ rules: { units: { brute: { hp: 60, speed: 0.03 } } }, bellMs: 90_000 });
    expect(c.rules.units.brute.hp).toBe(40);
    expect(withNumber(undefined, 'a.b', 1)).toEqual({ a: { b: 1 } });
  });
});
