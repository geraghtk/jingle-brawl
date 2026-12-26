// Some Assembly Required: an order from the shelf to the sleigh, a silly toy, who wins at the bell, and whole games by bots.
import { describe, expect, it } from 'vitest';
import { simGame } from '../../../sim/arena-sim';
import { rng } from '../../rng';
import type { MatchCtx } from '../contracts';
import { free, give, heldBy, walkerOf } from '../engines/floor';
import { FLOOR, PLAN, STAND, starts, STATIONS } from './plan';
import type { Station } from './plan';
import { DEFAULTS, jobOf, bigWanted, makeOrders, LONE, nextPart, WAIT, wantsHand, whereTo, workshop as W, workshopView, spread } from './workshop';
import type { WorkshopAction, WorkshopConfig, WorkshopState } from './workshop';

const ids = ['p1', 'p2', 'p3', 'p4'];
const ctx = (now: number, o: Partial<MatchCtx> = {}): MatchCtx => ({ instanceId: 'x', mode: 'captain_teams', participants: ids, duelists: ['p1', 'p2'], connected: () => true, now, rng: rng(3), ...o });
const TEAMS = { teams: [{ teamId: 'A', captainId: 'p1', memberIds: ['p1', 'p3'] }, { teamId: 'B', captainId: 'p2', memberIds: ['p2', 'p4'] }], policy: 'balanced_random', version: '1' } as WorkshopConfig['teams'];
const start = (o: Partial<WorkshopConfig> = {}) => W.createInitialState(ctx(0), W.validateConfig({ teams: TEAMS, bigEvery: 0, ...o })).state;
/** `who` stands at a place and presses, at `now`. */
const at = (s: WorkshopState, who: string, where: Station, now: number, end = 0) => { const n = structuredClone(s); for (const t of n.teams) { const w = walkerOf(t.floor, who); if (w) Object.assign(w, STAND[where][end], { dx: 0, dy: 0 }); } return W.reduce(ctx(now), n, who, { kind: 'use' }); };
/** p1 fetches three parts of `kind`, builds with p3 holding, and takes what comes. */
function build(s: WorkshopState, parts: number[], now = 1000) {
  for (const k of parts) { s = at(s, 'p1', `shelf${k}` as Station, now += 200).state; s = at(s, 'p1', 'bench0', now += 200).state; }
  for (let i = 0; i < 30 && s.teams[0].benches[0].fitted.every((f) => f >= 0) && !s.teams[0].benches[0].toy; i++) s = at(s, 'p1', 'bench0', now += 200).state;
  return { s, now };
}

describe('an order', () => {
  it('goes from the shelf to the sleigh, and a full sleigh wins', () => {
    let s = start({ quota: 1 }), now; const k = s.orders[0].kind;
    ({ s, now } = build(s, [k, k, k]));
    expect(s.teams[0].benches[0].toy).toBe(true);
    s = at(s, 'p1', 'bench0', now += 200).state;
    expect(s.teams[0].benches.map((b) => b.order)).toEqual([2, 1]);              // the bench has the next order, the other keeps its own
    s = at(s, 'p1', 'wrap', now += 200).state;
    for (let i = 0; i < DEFAULTS.wrap; i++) s = at(s, 'p1', 'wrap', now += 200).state;
    s = at(s, 'p1', 'wrap', now += 200).state;
    expect(heldBy(s.teams[0].floor, walkerOf(s.teams[0].floor, 'p1'))).toMatchObject({ what: 'gift' });
    const end = at(s, 'p1', 'sleigh', now += 200);
    expect(end.result).toMatchObject({ status: 'resolved', winners: ['p1', 'p3'], duel: { winningDuelistId: 'p1' } });
    expect(end.state.stage).toBe('done');
  });
  it('with a wrong part makes a silly toy with a name, and still wants its toy', () => {
    const s0 = start(), k = s0.orders[0].kind, { s } = build(s0, [k, k, (k + 1) % 4]);
    expect(s.teams[0].silly).toHaveLength(1); expect(s.teams[0].silly[0].name).toMatch(/\w/);
    expect(s.teams[0]).toMatchObject({ order: 2, loaded: 0, benches: [{ order: 0, fitted: [-1, -1, -1], hits: 0 }, { order: 1 }] });
  });
  it('a big one takes its body from the crate only', () => {
    let s = start({ bigEvery: 1 }), now; const k = s.orders[0].kind;
    ({ s, now } = build(s, [k, k]));
    expect(s.teams[0].benches[0].fitted).toEqual([k, -1, k]);
    s = at(s, 'p1', `shelf${k}` as Station, now += 200).state;
    Object.assign(walkerOf(s.teams[0].floor, 'p1')!, STAND.bench0[0]);
    expect(jobOf(s, s.teams[0], 'p1').kind).toBe('throw');                     // no slot left for a small one
    s = at(s, 'p3', 'crate', now += 200).state;
    expect(heldBy(s.teams[0].floor, walkerOf(s.teams[0].floor, 'p3'))).toMatchObject({ what: 'body', kind: k, heavy: true });
  });
  it('a shelf hands out the parts a toy still lacks, one of each, and each goes in its own place', () => {
    let s = start(), now = 1000; const k = s.orders[0].kind, shelf = `shelf${k}` as Station, held = () => heldBy(s.teams[0].floor, walkerOf(s.teams[0].floor, 'p1'));
    s = at(s, 'p1', shelf, now += 200).state; expect(held()).toMatchObject({ what: 'part', kind: k, piece: 0 });
    expect(whereTo(s, s.teams[0], 'p1')).toMatch(/'s bench$/); expect(whereTo(s, s.teams[0], 'p3')).toBe('');
    expect(nextPart(s, s.teams[0], k)).toBe(1);                                // (the first is in hand)
    s = at(s, 'p3', shelf, now += 200).state;
    s = at(s, 'p3', 'bench0', now += 200).state; expect(s.teams[0].benches[0].fitted).toEqual([-1, k, -1]);
    s = at(s, 'p1', 'bench0', now += 200).state; expect(s.teams[0].benches[0].fitted).toEqual([k, k, -1]);
    s = at(s, 'p1', shelf, now += 200).state; expect(held()).toMatchObject({ piece: 2 });
  });
  it('one crawls with a big part and is told to call for a hand; a team of one is let off', () => {
    let s = at(start({ bigEvery: 2 }), 'p1', 'crate', 200).state;
    expect(wantsHand(s.teams[0], 'p1')).toBe(true); expect(whereTo(s, s.teams[0], 'p1')).toMatch(/teammate/);
    expect(s.cfg.floor.alone).toBeLessThan(s.cfg.floor.pair / 4);
    s = at(s, 'p3', 'crate', 400).state;
    expect(wantsHand(s.teams[0], 'p1')).toBe(false); expect(whereTo(s, s.teams[0], 'p1')).toMatch(/'s bench$/);
    const lone = { ...TEAMS, teams: TEAMS!.teams.map((t) => ({ ...t, memberIds: [t.captainId] })) } as WorkshopConfig['teams'];
    const one = at(start({ teams: lone, bigEvery: 2 }), 'p1', 'crate', 200).state;
    expect(one.cfg.floor.alone).toBe(LONE); expect(wantsHand(one.teams[0], 'p1')).toBe(false);
  });
  it('the big parts box holds what a big order lacks, and is empty once it is fetched', () => {
    let s = start({ bigEvery: 2 }); const t = s.teams[0];
    expect(bigWanted(s, t)).toBe(s.orders[1]);
    s = at(s, 'p1', 'crate', 200).state;
    expect(heldBy(s.teams[0].floor, walkerOf(s.teams[0].floor, 'p1'))).toMatchObject({ what: 'body', kind: s.orders[1].kind });
    expect(bigWanted(s, s.teams[0])).toBeUndefined();
  });
  it('is hammered three times as fast with somebody there to hold it', () => {
    const s0 = start(), k = s0.orders[0].kind;
    const full = (mate: boolean) => { const s = structuredClone(s0); s.teams[0].benches[0].fitted = [k, k, k]; if (mate) Object.assign(walkerOf(s.teams[0].floor, 'p3')!, STAND.bench0[2]); return at(s, 'p1', 'bench0', 1000).state.teams[0].benches[0].hits; };
    expect([full(false), full(true)]).toEqual([1, DEFAULTS.steady]);
  });
  it('orders open at once are different toys, and every second one is big', () => {
    const o = makeOrders(rng(5), 40, 2);
    o.forEach((x, i) => { expect(x.big).toBe(i % 2 === 1); expect(o.slice(Math.max(0, i - 2), i).map((y) => y.kind)).not.toContain(x.kind); });
  });
});

describe('the room', () => {
  it('takes only its own presses, from the players, while the game is on', () => {
    const s = start(), check = (who: string, a: unknown, now = 10) => W.validateAction(ctx(now), s, who, a).ok;
    expect(check('p1', { kind: 'push', x: 1, y: 0 })).toBe(true);
    for (const bad of [null, {}, { kind: 'push', x: 'a', y: 0 }, { kind: 'push', x: Infinity, y: 0 }, { kind: 'go', x: -5, y: 3 }, { kind: 'win' }]) expect(check('p1', bad)).toBe(false);
    expect(check('p9', { kind: 'use' })).toBe(false);
    expect(check('p1', { kind: 'use' }, s.endsAt)).toBe(false);
    const a = W.validateAction(ctx(10), s, 'p1', { kind: 'push', x: 300, y: 400 }) as { action: WorkshopAction };
    expect(a.action).toEqual({ kind: 'push', x: 0.6, y: 0.8 });                 // nobody runs faster by asking
  });
  it('the bell: more toys, then further on, then the host', () => {
    const bell = (f: (s: WorkshopState) => void) => { const s = start(); f(s); return W.onDeadline(ctx(s.endsAt), s, 'end').result!; };
    expect(bell((s) => { s.teams[1].loaded = 1; }).duel!.winningDuelistId).toBe('p2');
    expect(bell((s) => { s.teams[0].benches[0].fitted = [0, -1, -1]; }).duel!.winningDuelistId).toBe('p1');
    expect(bell(() => {}).status).toBe('requires_tiebreaker');
  });
  it('a phone that drops out stands still and lets go of a big part', () => {
    const s = start(), f = s.teams[0].floor, w = walkerOf(f, 'p1')!;
    give(f, w, 'body', 0, true); w.dx = 1;
    const n = W.onDeadline(ctx(500, { connected: (p) => p !== 'p1' }), s, 'tick').state.teams[0].floor;
    expect(walkerOf(n, 'p1')).toMatchObject({ dx: 0 }); expect(n.things[0].by).toEqual([]);
  });
  it('a stored state with its empty lists gone still plays, and a screen reads it', () => {
    const drop = (v: unknown): unknown => (Array.isArray(v) ? (v.length ? v.map(drop) : undefined) : v && typeof v === 'object' ? (() => { const e = Object.entries(v).map(([k, x]) => [k, drop(x)]).filter(([, x]) => x !== undefined); return e.length ? Object.fromEntries(e) : undefined; })() : v);
    const s = drop(start()) as WorkshopState;
    expect(W.reduce(ctx(500), s, 'p1', { kind: 'push', x: 1, y: 0 }).state.teams[0].floor.walkers).toHaveLength(2);
    expect(workshopView(drop(W.projectForTv(s, 500))).teams[1].silly).toEqual([]);
  });
  it('every place a hand stands is on the floor', () => { for (const spots of Object.values(STAND)) for (const q of spots) { expect(free(PLAN, DEFAULTS.floor, q.x, q.y), JSON.stringify(q)).toBe(true); } });
});

describe('whole games by simulated hands', () => {
  // seed 37 at four a side is the one where two bots waiting side by side swapped a job for ever
  it.each([[1, 1], [2, 2], [3, 3], [4, 37]])('%i a side fills a sleigh before the bell', (n, seed) => {
    const g = simGame({ gameId: 'toy_workshop', mode: 'captain_teams', players: [n, n], seed });
    expect(g.winner).toBeTruthy(); expect(g.reason).toMatch(/filled its sleigh/); expect(g.ms).toBeLessThan(170_000);
  });
});

it('four a side all have something to do: hardly anybody is waiting for a job', () => {
  let idle = 0, all = 0;
  for (const seed of [1, 2, 3]) simGame({ gameId: 'toy_workshop', mode: 'captain_teams', players: [4, 4], seed, watch: ({ who, after }) => {
    if (who) return;
    for (const w of (after as WorkshopState).teams.flatMap((t) => t.floor.walkers)) { const q = w.goal || w; all += 1; if (!w.holds && WAIT.some((p) => Math.hypot(p.x - q.x, p.y - q.y) < 2)) idle += 1; }
  } });
  expect(idle / all).toBeLessThan(0.1);
});

describe('the room', () => {
  it('nobody starts, works or waits inside the furniture or over the drop', () => {
    const spots = [...Object.entries(STAND).flatMap(([k, v]) => v.map((q) => ({ k, q }))), ...starts(4).map((q) => ({ k: 'start', q })), ...WAIT.map((q) => ({ k: 'wait', q }))];
    expect(spots.filter(({ q }) => !free(PLAN, FLOOR, q.x, q.y))).toEqual([]);
  });
  it('both benches and the sleigh are on one centre line', () => {
    const mid = (r: { x: number; w: number }) => r.x + r.w / 2;
    expect([mid(STATIONS.bench0), mid(STATIONS.bench1)]).toEqual([mid(STATIONS.sleigh), mid(STATIONS.sleigh)]);
  });
});

describe('what the shared screen draws', () => {
  it('nobody is drawn out over the drop', () => {
    const { x, w } = PLAN.pit, [a, b] = spread([{ x: x + w + 2, y: 34 }, { x: x + w + 2, y: 34 }]);
    expect(a.x).toBeGreaterThanOrEqual(x + w + 1.5);
    expect(b.x - a.x).toBeGreaterThan(5);
    expect(Math.max(...spread([{ x: x - 2, y: 34 }, { x: x - 2, y: 34 }]).map((q) => q.x))).toBeLessThanOrEqual(x - 1.5);
  });
  it('two on one spot are drawn side by side, those apart stay put, and passing moves nobody suddenly', () => {
    const [a, b, c] = spread([{ x: 70, y: 30 }, { x: 70, y: 30 }, { x: 80, y: 60 }]);
    expect(b.x - a.x).toBeCloseTo(6);
    expect(a.x + b.x).toBeCloseTo(140);
    expect(c).toEqual({ x: 80, y: 60 });
    expect(spread([{ x: 70, y: 30 }, { x: 75.9, y: 30 }])[0].x).toBeCloseTo(69.95);
  });
});
