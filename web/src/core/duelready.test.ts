// The steps that used to wait for the host's button (Kevin, 2026-11-27): a duel starts on its duelists' Ready, the bids
// reveal themselves once all are in, an in-app duel game starts itself, the Misfit Lottery begins by itself.
import { describe, expect, it } from 'vitest';
import { awaitedDuelists, duelGoAt, DUEL_GO_MS, mayReady, pendingDuel } from './duelready';
import { hostAuto, REVEAL_BEAT_MS } from './hostauto';
import { rng } from './rng';
import { HOST, offers, perform } from './table';
import { apply, NOW, table } from './testkit';
import type { Game, Turn } from './types';

const turn = (g: Game, t: Partial<Turn>): Game => ({ ...g, phase: 'main', currentTurn: { phase: 'bidding', ...t } as Turn });
const ctx = (now = NOW) => ({ now, rng: rng(1) });

describe('a duel starts when its duelists are ready', () => {
  it('a fight waits for both duelists (each has Ready, nobody else does); then the room starts it a beat later', () => {
    const g0 = turn(table(4), { phase: 'duel_pending', openerId: 'p1', challengerId: 'p2', giftId: 'g1', pot: 2 });
    expect(pendingDuel(g0)!.duelists).toEqual(['p2', 'p1']);
    expect(offers(g0, 'p2', NOW)).toEqual([{ type: 'duel_ready' }]);
    expect(offers(g0, 'p1', NOW)).toEqual([{ type: 'duel_ready' }]);
    expect(offers(g0, 'p3', NOW)).not.toContainEqual({ type: 'duel_ready' });
    expect(duelGoAt(g0)).toBeNull();
    const g1 = apply(g0, perform(g0, 'p2', { type: 'duel_ready' }, ctx(NOW + 1000)));
    expect(awaitedDuelists(g1)).toEqual(['p1']);
    expect(mayReady(g1, 'p2')).toBe(false);
    expect(hostAuto(g1).some((s) => s.key.startsWith('duelgo|'))).toBe(false);
    const g2 = apply(g1, perform(g1, 'p1', { type: 'duel_ready' }, ctx(NOW + 3000)));
    expect(duelGoAt(g2)).toBe(NOW + 3000 + DUEL_GO_MS);
    const step = hostAuto(g2).find((s) => s.key.startsWith('duelgo|'))!;
    expect(step.at).toBe(NOW + 3000 + DUEL_GO_MS);
    const g3 = apply(g2, step.run(g2, ctx(step.at)));
    expect(g3.currentTurn).toMatchObject({ phase: 'duel', challengerId: 'p2', defenderId: 'p1' });
    // and the host's Start is still there as an override while it waits
    expect(offers(g0, HOST, NOW)).toContainEqual({ type: 'start_duel' });
  });

  it('a bot is always ready, a phone that has dropped is not waited for; one bid at the reveal, a yield and the auction duel wait the same way', () => {
    const base = table(4);
    base.players!.p2 = { ...base.players!.p2, isBot: true };
    base.players!.p3 = { ...base.players!.p3, connected: false };
    const fight = turn(base, { phase: 'duel_pending', openerId: 'p3', challengerId: 'p2', giftId: 'g1', pot: 2 });
    expect(awaitedDuelists(fight)).toEqual([]);
    expect(duelGoAt(fight)).toBe(0);
    const oneBid = turn(table(3), { phase: 'reveal', openerId: 'p1', giftId: 'g1', bids: { p2: { amount: 2 }, p3: { amount: 0 } } });
    expect(pendingDuel(oneBid)!.duelists).toEqual(['p2', 'p1']);
    const twoBids = turn(table(3), { phase: 'reveal', openerId: 'p1', giftId: 'g1', bids: { p2: { amount: 2 }, p3: { amount: 1 } } });
    expect(pendingDuel(twoBids)).toBeNull();                               // (the opener chooses fight or yield first)
    const yieldDuel = turn(table(4), { phase: 'yield_pending', openerId: 'p1', yieldC1: 'p2', yieldC2: 'p3', giftId: 'g1' });
    expect(pendingDuel(yieldDuel)!.duelists).toEqual(['p2', 'p3']);
    const auction = turn(table(3), { phase: 'endgame_reveal', activePlayerId: 'p1', misfitId: 'g9', bids: { p2: { amount: 2 } } });
    expect(pendingDuel(auction)!.duelists).toEqual(['p2', 'p1']);
  });
});

describe('the other steps that no longer wait for the host', () => {
  it('the bids are revealed a moment after the last one is in; not while someone here is still bidding', () => {
    const g = turn(table(3), { phase: 'bidding', openerId: 'p1', giftId: 'g1', bids: { p2: { amount: 1, submittedAt: NOW } } });
    expect(hostAuto(g).some((s) => s.key.startsWith('reveal|'))).toBe(false);
    const all = turn(table(3), { phase: 'bidding', openerId: 'p1', giftId: 'g1', bids: { p2: { amount: 1, submittedAt: NOW }, p3: { amount: 0, submittedAt: NOW + 900 } } });
    const step = hostAuto(all).find((s) => s.key.startsWith('reveal|'))!;
    expect(step.at).toBe(NOW + 900 + REVEAL_BEAT_MS);
    expect(apply(all, step.run(all, ctx(step.at))).currentTurn!.phase).toBe('reveal');
    // a phone that has dropped is not waited for
    const away = table(3);
    away.players!.p3 = { ...away.players!.p3, connected: false };
    expect(hostAuto(turn(away, { phase: 'bidding', openerId: 'p1', giftId: 'g1', bids: { p2: { amount: 1, submittedAt: NOW } } })).some((s) => s.key.startsWith('reveal|'))).toBe(true);
  });

  it('an in-app duel game starts by itself once the duel is known and the table has called it', () => {
    const g = turn(table(2), { phase: 'duel', challengerId: 'p1', defenderId: 'p2', giftId: 'g1', pot: 2, duelGame: { name: 'Nutcracker Knockout', kind: 'app', app: 'nutcracker_knockout', via: 'wheel' } });
    const step = hostAuto(g).find((s) => s.key.startsWith('appgo|'));
    expect(step).toBeDefined();                                            // (two at the table: nobody to call it, so at once)
    expect(step!.at).toBe(0);
    const started = apply(g, step!.run(g, ctx()));
    expect(started.currentTurn!.duelAppStartedAt).toBe(NOW);
    expect(hostAuto(started).some((s) => s.key.startsWith('appgo|'))).toBe(false);   // once
  });
});

describe('the room draws the next name and ends the night (settings.autoDraw)', () => {
  it('between turns the next name is drawn; the person drawn names the gift on their phone, then bids open', () => {
    const g = { ...table(3, { autoDraw: true }), currentTurn: null } as Game;
    const step = hostAuto(g).find((s) => s.key.startsWith('autodraw|'))!;
    expect(step).toBeDefined();
    const drawn = apply(g, step.run(g, ctx()));
    expect(drawn.currentTurn).toMatchObject({ phase: 'naming' });
    const opener = drawn.currentTurn!.openerId!;
    expect(offers(drawn, opener, NOW)).toEqual([{ type: 'name_gift' }]);
    const other = Object.keys(drawn.players!).find((id) => id !== opener)!;
    expect(offers(drawn, other, NOW)).toEqual([]);
    expect(perform(drawn, opener, { type: 'name_gift', name: '  ' }, ctx()).error).toBeTruthy();       // a name, please
    const named = apply(drawn, perform(drawn, opener, { type: 'name_gift', name: 'Fuzzy socks' }, ctx()));
    expect(named.currentTurn).toMatchObject({ phase: 'bidding', openerId: opener });
    expect(named.gifts![named.currentTurn!.giftId!]).toMatchObject({ name: 'Fuzzy socks', ownerId: opener });
    // the host may name it for them
    expect(offers(drawn, HOST, NOW)).toContainEqual({ type: 'name_gift' });
    // after a duel, not before its verdict has been seen
    const afterDuel = { ...g, lastDuel: { at: NOW } } as unknown as Game;
    expect(hostAuto(afterDuel).find((s) => s.key.startsWith('autodraw|'))!.at).toBe(NOW + 7000);
    // off (the test kit, or the host's choice): the host draws
    expect(hostAuto({ ...table(3), currentTurn: null } as Game).some((s) => s.key.startsWith('autodraw|'))).toBe(false);
  });

  it('everyone has a gift: the night ends by itself', () => {
    const g = table(2, { autoDraw: true });
    g.gifts = { g1: { name: 'A', ownerId: 'p1', naughtyLevel: 0 }, g2: { name: 'B', ownerId: 'p2', naughtyLevel: 0 } } as Game['gifts'];
    g.players!.p1.giftId = 'g1'; g.players!.p2.giftId = 'g2';
    const step = hostAuto({ ...g, currentTurn: null } as Game).find((s) => s.key.startsWith('autoend|'))!;
    expect(apply(g, step.run(g, ctx())).phase).toBe('ended');
  });
});
