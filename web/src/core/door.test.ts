import { describe, expect, it } from 'vitest';
import { joinPlayer } from './actions';
import { admit, doorShut, knock, knocksOf, MAX_KNOCKS, seatNamed, turnAway } from './door';
import { dispatch, parseIntent } from './intents';
import { projectGame } from './projection';
import { HOST } from './table';
import { applyUpdates } from './tx';
import type { Game, Plan } from './types';

const NOW = 1_000_000;
const apply = (g: Game, p: Plan): Game => { expect(p.error).toBeUndefined(); return applyUpdates(g, p.updates, NOW); };
const table = (over: Partial<Game> = {}): Game => {
  let g: Game = { phase: 'lobby', ...over } as Game;
  for (const [id, name] of [['a', 'Ada'], ['b', 'Bo']]) g = apply(g, joinPlayer(g, { playerId: id, name, uid: null, now: NOW }));
  return g;
};
const ctx = { now: NOW, rng: () => 0.5 };

describe('the door', () => {
  it('is open in the lobby, shut once the night has started, and shut in the lobby when the host asked to let each name in', () => {
    expect(doorShut(table())).toBe(false);
    expect(doorShut(table({ phase: 'main' }))).toBe(true);
    expect(doorShut(table({ settings: { joinApproval: true } }))).toBe(true);
  });
  it('a knock waits: no seat, no chips, until the host lets them in', () => {
    let g = table({ phase: 'main' });
    g = apply(g, knock(g, { playerId: 'c', name: '  Cy <b> ', now: NOW + 5, age: 9, avatar: 'yeti' }));
    expect(g.players!.c).toBeUndefined();
    expect(g.knocks!.c).toEqual({ name: 'Cy b', at: NOW + 5, age: 9, avatar: 'yeti' });
    g = apply(g, dispatch(g, HOST, { type: 'admin_admit', pid: 'c' }, ctx));
    expect(g.knocks?.c).toBeUndefined();
    expect(g.players!.c).toMatchObject({ name: 'Cy b', age: 9, avatar: 'yeti' });
    expect(g.players!.c.chips).toBeGreaterThan(0);
  });
  it('turned away: gone from the door, never at the table', () => {
    let g = table({ phase: 'main' });
    g = apply(g, knock(g, { playerId: 'c', name: 'Cy', now: NOW }));
    g = apply(g, dispatch(g, HOST, { type: 'admin_turn_away', pid: 'c' }, ctx));
    expect(g.knocks?.c).toBeUndefined();
    expect(g.players!.c).toBeUndefined();
    expect(admit(g, 'c', NOW).error).toBeTruthy();
    expect(turnAway(g, 'c').error).toBeTruthy();
  });
  it('only the host works the door, and the intent is checked like any other', () => {
    let g = table({ phase: 'main' });
    g = apply(g, knock(g, { playerId: 'c', name: 'Cy', now: NOW }));
    expect(dispatch(g, 'a', { type: 'admin_admit', pid: 'c' }, ctx).error).toMatch(/host/i);
    expect(dispatch(g, 'c', { type: 'admin_admit', pid: 'c' }, ctx).error).toMatch(/host/i);
    expect(parseIntent({ type: 'admin_admit', pid: '__proto__' })).toEqual({ error: 'admin_admit: bad pid' });
    expect(parseIntent({ type: 'admin_admit', pid: 'c' })).toEqual({ type: 'admin_admit', pid: 'c' });
  });
  it('holds a few at a time, takes no blank name, and nobody after the game is over', () => {
    let g = table({ phase: 'main' });
    expect(knock(g, { playerId: 'x', name: '  ', now: NOW }).error).toBeTruthy();
    for (let i = 0; i < MAX_KNOCKS; i++) g = apply(g, knock(g, { playerId: `k${i}`, name: `K${i}`, now: NOW + i }));
    expect(knocksOf(g).map(([id]) => id)).toEqual(Array.from({ length: MAX_KNOCKS }, (_, i) => `k${i}`));
    expect(knock(g, { playerId: 'x', name: 'X', now: NOW }).error).toMatch(/queue/);
    expect(knock(table({ phase: 'ended' }), { playerId: 'x', name: 'X', now: NOW }).error).toMatch(/over/);
  });
  it('the host sees everyone waiting; a phone sees only itself; the shared screen and the table see nobody', () => {
    let g = table({ phase: 'main' });
    g = apply(g, knock(g, { playerId: 'c', name: 'Cy', now: NOW }));
    g = apply(g, knock(g, { playerId: 'd', name: 'Di', now: NOW + 1 }));
    expect(Object.keys(projectGame(g, { kind: 'host' }).knocks!)).toEqual(['c', 'd']);
    expect(projectGame(g, { kind: 'phone', pid: 'c' }).knocks).toEqual({ c: { name: 'Cy', at: NOW } });
    expect(projectGame(g, { kind: 'phone', pid: 'a' }).knocks).toBeUndefined();
    expect(projectGame(g, { kind: 'tv' }).knocks).toBeUndefined();
  });
});

describe('the host removes a player', () => {
  const remove = (g: Game, pid: string, who = HOST) => dispatch(g, who, { type: 'admin_remove_player', pid }, ctx);
  it('in the lobby: the seat is gone, and what they entered with it', () => {
    let g = table({ pledges: { a: { name: 'Socks' } } } as Partial<Game>);
    g = apply(g, remove(g, 'a'));
    expect(Object.keys(g.players!)).toEqual(['b']);
    expect(g.pledges?.a).toBeUndefined();
    expect(doorShut(g)).toBe(true);   // or they would walk straight back in
    expect(remove(g, 'a').error).toBeTruthy();
    expect(remove(g, 'b', 'b').error).toMatch(/host/i);
  });
  it('between turns: their gift goes to the Misfit pile at its Naughty Level', () => {
    let g = table({ phase: 'main' });
    g = { ...g, players: { ...g.players!, a: { ...g.players!.a, giftId: 'g1' } }, gifts: { g1: { name: 'Mug', ownerId: 'a', naughtyLevel: 2 } } } as Game;
    g = apply(g, remove(g, 'a'));
    expect(g.players!.a).toBeUndefined();
    expect(g.gifts!.g1).toMatchObject({ ownerId: 'misfit', naughtyLevel: 2, misfitOrder: NOW });
  });
  it('not in the middle of a turn, not once it is over, and not after the start of a night with gifts entered beforehand', () => {
    const mid = { ...table({ phase: 'main' }), currentTurn: { phase: 'bidding' } } as Game;
    expect(remove(mid, 'a').error).toMatch(/turn/);
    expect(remove(table({ phase: 'ended' }), 'a').error).toBeTruthy();
    expect(remove(table({ phase: 'main', settings: { giftsAhead: true } }), 'a').error).toMatch(/beforehand/);
    expect(remove(table({ settings: { giftsAhead: true } }), 'a').error).toBeUndefined();
  });
});

describe('a guest back on another device (a game made ahead of its party)', () => {
  it('the seat under a name: one person in the lobby, whatever the capitals; not a bot, not two of a name, not once the game is on', () => {
    const g = table();
    expect(seatNamed(g, ' ada ')).toBe('a');
    expect(seatNamed(g, 'Cy')).toBeNull();
    expect(seatNamed({ ...g, phase: 'main' }, 'Ada')).toBeNull();
    expect(seatNamed({ ...g, players: { ...g.players, a: { ...g.players!.a, isBot: true } } }, 'Ada')).toBeNull();
    const twins = apply(g, joinPlayer(g, { playerId: 'c', name: 'ADA', uid: null, now: NOW }));
    expect(seatNamed(twins, 'Ada')).toBeNull();
  });
  it('let in, they take the seat: its name, its face and the gift it entered; the old device has none', () => {
    let g = table({ pledges: { a: { name: 'Socks' } } } as Partial<Game>);
    g = { ...g, players: { ...g.players, a: { ...g.players!.a, avatar: 'fox' } } };
    g = apply(g, knock(g, { playerId: 'n', name: 'Ada', now: NOW, claims: 'a' }));
    expect(g.knocks!.n).toMatchObject({ name: 'Ada', claims: 'a' });
    expect(g.players!.a).toBeDefined();                       // (nothing moves until the host says so)
    g = apply(g, admit(g, 'n', NOW));
    expect(g.players!.a).toBeUndefined();
    expect(g.players!.n).toMatchObject({ name: 'Ada', avatar: 'fox', connected: false });
    expect(g.pledges).toEqual({ n: { name: 'Socks' } });
    expect(Object.keys(g.players!)).toHaveLength(2);
    expect(g.knocks ?? {}).toEqual({});
  });
  it('turned away, nothing changes; and a claim on a seat that has gone walks in as a new player', () => {
    let g = table();
    g = apply(g, knock(g, { playerId: 'n', name: 'Ada', now: NOW, claims: 'a' }));
    const away = apply(g, turnAway(g, 'n'));
    expect(Object.keys(away.players!)).toEqual(['a', 'b']);
    const gone: Game = { ...g, players: { b: g.players!.b } };
    const walked = apply(gone, admit(gone, 'n', NOW));
    expect(walked.players!.n).toMatchObject({ name: 'Ada' });
  });
  it('a seat is not asked for once the game is on', () => {
    const g = { ...table(), phase: 'main' as const };
    expect(apply(g, knock(g, { playerId: 'n', name: 'Ada', now: NOW, claims: 'a' })).knocks!.n.claims).toBeUndefined();
  });
});
