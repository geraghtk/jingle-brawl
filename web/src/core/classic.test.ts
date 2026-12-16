// A classic exchange (core/classic.ts): open or steal, and with duels a steal that has to be won.
import { describe, expect, it } from 'vitest';
import * as A from './actions';
import { frozen, isClassic, keepsScore, stealable, usesChips } from './classic';
import { botChoices, choose } from './botplay';
import { resolveDuel } from './duel';
import { parseIntent } from './intents';
import { config, sanitizeSettings } from './settings';
import { HOST, offers, perform } from './table';
import type { Offer } from './table';
import { apply, ctx, NOW, table } from './testkit';
import { betweenTurns } from './turn';
import type { Game, PlayerId, Settings } from './types';

const press = (g: Game, who: PlayerId | typeof HOST, offer: Offer, name?: string) => apply(g, perform(g, who, offer, { ...ctx(), giftName: name }));
const types = (g: Game, who: PlayerId | typeof HOST) => offers(g, who, NOW).map((o) => o.type);
/** A classic game where `who` holds gift `g_<who>`. */
function holding(n: number, holders: PlayerId[], settings: Settings = {}): Game {
  const g = table(n, { style: 'classic', ...settings });
  for (const id of holders) { g.gifts![`g_${id}`] = { name: `Gift of ${id}`, ownerId: id, naughtyLevel: 0 }; g.players![id].giftId = `g_${id}`; }
  return g;
}
/** `who`'s go, as a draw would leave it. */
const goOf = (g: Game, who: PlayerId, classic = { steals: 0 }): Game => ({ ...g, classicFirst: g.classicFirst ?? 'p1', currentTurn: { phase: 'classic_choice', activePlayerId: who, openerId: who, classic } });
const owner = (g: Game, giftId: string) => g.gifts![giftId].ownerId;

describe('the styles', () => {
  it('the full game is the default, and only it has chips; plain classic keeps no score', () => {
    const full = table(3), plain = table(3, { style: 'classic' }), duels = table(3, { style: 'classic_duels' });
    expect([isClassic(full), usesChips(full), keepsScore(full)]).toEqual([false, true, true]);
    expect([isClassic(plain), usesChips(plain), keepsScore(plain)]).toEqual([true, false, false]);
    expect([isClassic(duels), usesChips(duels), keepsScore(duels)]).toEqual([true, false, true]);
  });
  it('a stranger may ask for a style and its numbers, within limits; anything else is the full game', () => {
    expect(sanitizeSettings({ style: 'classic_duels', stealLimit: 2, stealsPerTurn: 99, finalSwap: false })).toEqual({ style: 'classic_duels', stealLimit: 2, stealsPerTurn: 9, finalSwap: false });
    expect(sanitizeSettings({ style: 'poker' })).toEqual({});
    expect(config({ style: 'poker' as never }).style).toBe('yuleduel');
    expect(config({}).stealLimit).toBe(3);
  });
  it('a classic game stakes no chips on a duel, whatever was asked for', () => {
    expect(config({ style: 'classic_duels', spectatorBets: 1 }).spectatorBets).toBe(0);
    expect(config({ spectatorBets: 1 }).spectatorBets).toBe(1);
  });
  it('the new buttons cross the wire, and nothing else rides on them', () => {
    expect(parseIntent({ type: 'classic_steal', giftId: 'g_p1' })).toEqual({ type: 'classic_steal', giftId: 'g_p1' });
    expect(parseIntent({ type: 'classic_open' })).toEqual({ type: 'classic_open' });
    expect(parseIntent({ type: 'classic_swap' })).toHaveProperty('error');
    expect(parseIntent({ type: 'classic_keep', giftId: 'x' })).toHaveProperty('error');
  });
});

describe('plain classic: a turn', () => {
  it('the first one drawn has nothing to steal, so they open: named on their phone, no bidding, turn over', () => {
    let g = table(3, { style: 'classic' });
    g = press(g, HOST, { type: 'draw' });
    const first = g.currentTurn!.activePlayerId!;
    expect(g.currentTurn!.phase).toBe('naming');
    expect(g.classicFirst).toBe(first);
    g = press(g, first, { type: 'name_gift', name: 'Socks' });
    expect(g.currentTurn).toBeUndefined();
    expect(Object.values(g.gifts!)[0]).toMatchObject({ name: 'Socks', ownerId: first });
    expect(betweenTurns(g)!.next).toBe('draw');
  });
  it('the next one drawn chooses: open, or steal an open gift; nobody else has a button', () => {
    const g = goOf(holding(3, ['p1']), 'p2');
    expect(offers(g, 'p2', NOW)).toEqual([{ type: 'classic_open' }, { type: 'classic_steal', giftId: 'g_p1' }]);
    expect(offers(g, 'p1', NOW)).toEqual([]);
    expect(offers(g, HOST, NOW)).toEqual(offers(g, 'p2', NOW));   // the host may press for them
    expect(perform(g, 'p3', { type: 'classic_open' }, ctx()).error).toBeTruthy();
  });
  it('a steal moves the gift at once, counts, and the one robbed opens when there is nothing else to take', () => {
    let g = goOf(holding(3, ['p1']), 'p2');
    g = press(g, 'p2', { type: 'classic_steal', giftId: 'g_p1' });
    expect(owner(g, 'g_p1')).toBe('p2');
    expect(g.players!.p2.giftId).toBe('g_p1');
    expect(g.players!.p1.giftId ?? null).toBeNull();
    expect(g.gifts!.g_p1.steals).toBe(1);
    // p1 may not take it straight back and nothing else is open: they open
    expect(g.currentTurn).toMatchObject({ phase: 'naming', openerId: 'p1' });
    g = press(g, 'p1', { type: 'name_gift', name: 'Mug' });
    expect(g.currentTurn).toBeUndefined();
    expect(g.handover?.moves?.length).toBeGreaterThan(0);
  });
  it('the one robbed chooses again among the others, but not the gift just taken from them', () => {
    let g = goOf(holding(4, ['p1', 'p2']), 'p3');
    g = press(g, 'p3', { type: 'classic_steal', giftId: 'g_p1' });
    expect(g.currentTurn).toMatchObject({ phase: 'classic_choice', activePlayerId: 'p1', classic: { steals: 1, barred: 'g_p1' } });
    expect(offers(g, 'p1', NOW)).toEqual([{ type: 'classic_open' }, { type: 'classic_steal', giftId: 'g_p2' }]);
    expect(perform(g, 'p1', { type: 'classic_steal', giftId: 'g_p1' }, ctx()).error).toBeTruthy();
  });
  it('a gift stolen three times is frozen, and two is enough when the house says so', () => {
    const g = holding(4, ['p1', 'p2']);
    g.gifts!.g_p1.steals = 3;
    expect(frozen(config(g.settings), g.gifts!.g_p1)).toBe(true);
    expect(stealable(goOf(g, 'p3'), 'p3').map(([id]) => id)).toEqual(['g_p2']);
    g.gifts!.g_p2.steals = 2;
    expect(stealable(goOf({ ...g, settings: { ...g.settings, stealLimit: 2 } }, 'p3'), 'p3')).toEqual([]);
    expect(stealable(goOf({ ...g, settings: { ...g.settings, stealLimit: 0 } }, 'p3'), 'p3').map(([id]) => id)).toEqual(['g_p1', 'g_p2']);
  });
  it('a turn holds only so many steals: after the third, the one robbed has to open', () => {
    let g = goOf(holding(5, ['p1', 'p2', 'p3']), 'p4', { steals: 2 });
    g = press(g, 'p4', { type: 'classic_steal', giftId: 'g_p1' });
    expect(g.currentTurn).toMatchObject({ phase: 'naming', openerId: 'p1' });   // (g_p2 and g_p3 were there to take)
  });
  it('a second tap on Steal does nothing more', () => {
    const g = goOf(holding(4, ['p1', 'p2']), 'p3');
    const once = press(g, 'p3', { type: 'classic_steal', giftId: 'g_p1' });
    expect(perform(once, 'p3', { type: 'classic_steal', giftId: 'g_p2' }, ctx()).error).toBeTruthy();
  });
  it('a whole game: one turn a player, the first player is offered the last swap, then the game is done', () => {
    let g = table(4, { style: 'classic' });
    const r = ctx(7);
    let n = 0;
    for (let guard = 0; guard < 200 && !(betweenTurns(g)?.next === 'done'); guard++) {
      const t = g.currentTurn;
      if (!t) { g = apply(g, perform(g, HOST, { type: 'draw' }, r)); continue; }
      const who = t.activePlayerId!;
      const mine = offers(g, who, NOW);
      const steal = mine.find((o) => o.type === 'classic_steal' || o.type === 'classic_swap');
      const pick: Offer = steal && r.rng() < 0.6 ? steal : t.phase === 'naming' ? { type: 'name_gift', name: `Gift ${++n}` } : mine[0];
      g = apply(g, perform(g, who, pick, { ...r, now: NOW + guard }));   // (a gift's id is made from the time)
      if (t.phase === 'classic_final') expect(who).toBe(g.classicFirst);
    }
    expect(betweenTurns(g)!.next).toBe('done');
    expect(Object.keys(g.gifts!)).toHaveLength(4);
    expect(Object.values(g.players!).every((p) => !!p.giftId)).toBe(true);
    expect(new Set(Object.values(g.players!).map((p) => p.giftId)).size).toBe(4);
    expect(g.classicSwapped).toBe(true);
    expect(Object.values(g.players!).every((p) => p.chips === 10 && !p.duelsFought)).toBe(true);   // no chips moved, no duels
  });
});

describe('the last swap', () => {
  const atEnd = (settings: Settings = {}) => {
    const g = holding(3, ['p1', 'p2'], settings);
    return { ...g, classicFirst: 'p1', currentTurn: { phase: 'naming' as const, activePlayerId: 'p3', openerId: 'p3' } };
  };
  it('when the last gift is opened the first player may keep, or swap with anyone', () => {
    let g = press(atEnd(), 'p3', { type: 'name_gift', name: 'Hat' });
    expect(g.currentTurn).toMatchObject({ phase: 'classic_final', activePlayerId: 'p1' });
    expect(types(g, 'p1')).toEqual(['classic_keep', 'classic_swap', 'classic_swap']);
    const theirs = g.players!.p3.giftId!;
    g = press(g, 'p1', { type: 'classic_swap', giftId: theirs });
    expect(g.players!.p1.giftId).toBe(theirs);
    expect(g.players!.p3.giftId).toBe('g_p1');
    expect(owner(g, 'g_p1')).toBe('p3');
    expect(betweenTurns(g)!.next).toBe('done');
  });
  it('keeping ends it; and it is offered once only', () => {
    let g = press(atEnd(), 'p3', { type: 'name_gift', name: 'Hat' });
    g = press(g, 'p1', { type: 'classic_keep' });
    expect(g.currentTurn).toBeUndefined();
    expect(betweenTurns(g)!.next).toBe('done');
  });
  it('a house without the last swap ends on the last gift', () => {
    const g = press(atEnd({ finalSwap: false }), 'p3', { type: 'name_gift', name: 'Hat' });
    expect(g.currentTurn).toBeUndefined();
  });
  it('a frozen gift cannot be swapped for', () => {
    const start = atEnd();
    start.gifts!.g_p2.steals = 3;
    const g = press(start, 'p3', { type: 'name_gift', name: 'Hat' });
    expect(offers(g, 'p1', NOW).filter((o) => o.type === 'classic_swap')).toHaveLength(1);
  });
});

describe('classic with duels: a steal has to be won', () => {
  const duelling = () => press(goOf(holding(4, ['p1', 'p2'], { style: 'classic_duels', voteWindow: 0 }), 'p3'), 'p3', { type: 'classic_steal', giftId: 'g_p1' });
  it('a steal starts a duel with the holder, for that gift, with no chips in it', () => {
    const g = duelling();
    expect(g.currentTurn).toMatchObject({ phase: 'duel', challengerId: 'p3', defenderId: 'p1', giftId: 'g_p1', pot: 0, isClassicSteal: true });
    expect(owner(g, 'g_p1')).toBe('p1');   // (nothing has moved yet)
  });
  it('the thief wins: the gift is theirs, it counts as a steal, and the one robbed has their go', () => {
    const g = apply(duelling(), resolveDuel(duelling(), 'p3', NOW));
    expect(owner(g, 'g_p1')).toBe('p3');
    expect(g.gifts!.g_p1).toMatchObject({ steals: 1, naughtyLevel: 0 });
    expect(g.currentTurn).toMatchObject({ phase: 'classic_choice', activePlayerId: 'p1', classic: { steals: 1, barred: 'g_p1' } });
    expect(g.players!.p3).toMatchObject({ duelWins: 1, duelsFought: 1, chips: 10 });
    expect(g.players!.p1.chips).toBe(10);   // (no Loser's Dividend)
    expect(g.lastDuel).toMatchObject({ winnerId: 'p3', loserId: 'p1', pot: 0, dividend: 0 });
  });
  it('the thief loses: nothing moves, it is no steal, and the thief opens a new gift', () => {
    const g = apply(duelling(), resolveDuel(duelling(), 'p1', NOW));
    expect(owner(g, 'g_p1')).toBe('p1');
    expect(g.gifts!.g_p1.steals ?? 0).toBe(0);
    expect(g.currentTurn).toMatchObject({ phase: 'naming', openerId: 'p3' });
    expect(g.gifts!.g_p1.naughtyLevel).toBe(0);
  });
  it('no Reprisal follows, win or lose', () => {
    for (const winner of ['p1', 'p3']) expect(apply(duelling(), resolveDuel(duelling(), winner, NOW)).currentTurn!.phase).not.toBe('reprisal');
  });
  it('a right call still scores', () => {
    let g = duelling();
    g = { ...g, currentTurn: { ...g.currentTurn!, duelVotes: { p2: { votedFor: 'p3' }, p4: { votedFor: 'p1' } } } };
    g = apply(g, resolveDuel(g, 'p3', NOW));
    expect(g.players!.p2.votingWins).toBe(1);
    expect(g.players!.p4.votingLosses).toBe(1);
  });
  it('the last swap is a duel too: won, the two gifts change hands; lost, nothing does', () => {
    const start = (): Game => ({ ...holding(3, ['p1', 'p2', 'p3'], { style: 'classic_duels', voteWindow: 0 }), classicFirst: 'p1', classicSwapped: true,
      currentTurn: { phase: 'classic_final', activePlayerId: 'p1', openerId: 'p1' } });
    const d = press(start(), 'p1', { type: 'classic_swap', giftId: 'g_p2' });
    expect(d.currentTurn).toMatchObject({ phase: 'duel', challengerId: 'p1', defenderId: 'p2', isClassicFinal: true });
    const won = apply(d, resolveDuel(d, 'p1', NOW));
    expect([owner(won, 'g_p2'), owner(won, 'g_p1')]).toEqual(['p1', 'p2']);
    expect(won.currentTurn).toBeUndefined();
    expect(Object.values(won.gifts!).every((x) => x.ownerId !== 'misfit')).toBe(true);
    const lost = apply(d, resolveDuel(d, 'p2', NOW));
    expect([owner(lost, 'g_p2'), owner(lost, 'g_p1')]).toEqual(['p2', 'p1']);
    expect(betweenTurns(lost)!.next).toBe('done');
  });
});

describe('the full game is untouched', () => {
  it('a draw there still opens the bidding', () => {
    let g = table(3);
    g = apply(g, A.drawGift(g, 'Socks', 'g1', ctx()));
    expect(g.currentTurn!.phase).toBe('bidding');
  });
});

describe('a bot in a classic game', () => {
  it('has something to press when it is its go: it opens or steals, and keeps or swaps at the end', () => {
    const g = goOf(holding(3, ['p1']), 'p2');
    g.players!.p2.isBot = true;
    const can = botChoices(g, 'p2', NOW);
    expect(can.map((o) => o.type)).toEqual(['classic_open', 'classic_steal']);
    for (let seed = 1; seed <= 20; seed++) expect(['classic_open', 'classic_steal']).toContain(choose(g, 'p2', can, ctx(seed).rng)!.type);
    const end: Game = { ...holding(3, ['p1', 'p2', 'p3']), classicFirst: 'p1', currentTurn: { phase: 'classic_final', activePlayerId: 'p1', openerId: 'p1' } };
    end.players!.p1.isBot = true;
    for (let seed = 1; seed <= 20; seed++) expect(['classic_keep', 'classic_swap']).toContain(choose(end, 'p1', botChoices(end, 'p1', NOW), ctx(seed).rng)!.type);
  });
});
