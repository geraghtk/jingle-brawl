// Gifts changing hands: what the room records when a duel is settled or a Misfit is claimed, and how the shared
// screen and each device word it (in one room: hand it over; on a video call: who has what now).
import { describe, expect, it } from 'vitest';
import { undoDuel } from './admin';
import { chooseReprisal, KEEP_CHOICE_MS, keepChoice, resolveDuel } from './duel';
import { hostAuto } from './hostauto';
import { HOST, offers, perform } from './table';
import { ctx } from './testkit';
import { handoverLines, handoverOf, HANDOVER_SHOW_MS, myHandover } from './handover';
import { phoneScreen, tvScreen } from './screens';
import { apply, NOW, table } from './testkit';
import type { Game, Settings, Turn } from './types';

/** p1 holds Fuzzy socks, p2 A candle, p3 Mug; Fruitcake is in the Misfit pile; p2 challenges p1 for the socks. */
function room(turn: Partial<Turn> = {}, settings: Settings = {}, edit: (g: Game) => void = () => {}): Game {
  const g = table(4, { voteWindow: 0, ...settings });
  g.gifts = {
    gA: { name: 'Fuzzy socks', ownerId: 'p1', naughtyLevel: 0 }, gB: { name: 'A candle', ownerId: 'p2', naughtyLevel: 0 },
    gC: { name: 'Mug', ownerId: 'p3', naughtyLevel: 0 }, gM: { name: 'Fruitcake', ownerId: 'misfit', naughtyLevel: 0, misfitOrder: 1 },
  };
  g.players!.p1.giftId = 'gA'; g.players!.p2.giftId = 'gB'; g.players!.p3.giftId = 'gC';
  g.currentTurn = { phase: 'duel', challengerId: 'p2', defenderId: 'p1', giftId: 'gA', pot: 0, ...turn };
  edit(g);
  return g;
}
const settle = (g: Game, winner: string) => apply(g, resolveDuel(g, winner, NOW));
const moves = (g: Game) => handoverOf(g)?.moves ?? [];
const n = (g: Game, id: string) => g.players![id].name;

describe('what the room records', () => {
  it('a challenger with a gift wins: the gifts swap, the contested one first', () => {
    const g = settle(room({ pot: 2, bids: { p2: { amount: 2 } }, openerId: 'p1' }), 'p2');
    expect(moves(g)).toEqual([{ gift: 'Fuzzy socks', from: 'p1', to: 'p2' }, { gift: 'A candle', from: 'p2', to: 'p1' }]);
    expect(handoverOf(g)!.at).toBe(NOW);
  });

  it('the defender keeps the gift: nothing changes hands, nothing is recorded', () => {
    const g = settle(room({ pot: 2, bids: { p2: { amount: 2 } }, openerId: 'p1' }), 'p1');
    expect(g.handover).toBeUndefined();
    expect(handoverLines(g)).toEqual([]);
  });

  it('a challenger with no gift wins: the loser is left without one, one gift moves', () => {
    const g = settle(room({ pot: 2, bids: { p2: { amount: 2 } }, openerId: 'p1' }, {}, (x) => { x.players!.p2.giftId = null as never; x.gifts!.gB.ownerId = 'p4'; x.players!.p4.giftId = 'gB'; }), 'p2');
    expect(moves(g)).toEqual([{ gift: 'Fuzzy socks', from: 'p1', to: 'p2' }]);
  });

  it('a Reprisal on a third gift: the winner takes it, their old one goes to the loser, the loser\'s to the pile last', () => {
    const g = settle(room({ isReprisal: true, reprisalDepth: 1, challengerId: 'p2', defenderId: 'p3', giftId: 'gC' }, {}, (x) => { x.players!.p3.giftId = 'gC'; }), 'p3');
    expect(g.handover).toBeUndefined();   // the defender kept it
    const h = settle(room({ pot: 3, isYieldDuel: true, yieldingOpener: 'p3', giftId: 'gC', challengerId: 'p2', defenderId: 'p1', bids: { p1: { amount: 3 }, p2: { amount: 4 } }, openerId: 'p3' }), 'p2');
    // (the loser has a gift of their own and is owed the winner's old one: only the gift fought for moves, until they choose)
    expect(moves(h)).toEqual([{ gift: 'Mug', from: 'p3', to: 'p2' }]);
    expect(moves(apply(h, keepChoice(h, true, NOW)))).toEqual([{ gift: 'A candle', from: 'p2', to: 'p1' }, { gift: 'Fuzzy socks', from: 'p1', to: 'misfit' }]);
  });

  describe('the loser chooses which gift to keep', () => {
    // p3 opened the Mug and yielded; p1 and p2, each holding a gift, duelled for it; p2 won
    const lost = () => settle(room({ pot: 3, isYieldDuel: true, yieldingOpener: 'p3', giftId: 'gC', challengerId: 'p2', defenderId: 'p1', bids: { p1: { amount: 3 }, p2: { amount: 4 } }, openerId: 'p3' }), 'p2');
    const holds = (g: Game) => Object.fromEntries(Object.entries(g.gifts!).map(([id, x]) => [id, x.ownerId]));

    it('the turn waits for them: the winner has the gift, nothing else has moved, and only they (or the host for them) may choose', () => {
      const g = lost();
      expect(g.currentTurn).toMatchObject({ phase: 'keep_choice', keep: { pid: 'p1', own: 'gA', theirs: 'gB', from: 'p2', endsAt: NOW + KEEP_CHOICE_MS } });
      expect(g.players!.p2.giftId).toBe('gC');
      expect(g.players!.p1.giftId).toBe('gA');
      expect(g.gifts!.gA.ownerId).toBe('p1');
      expect(g.players!.p3.giftId ?? null).toBeNull();               // (the opener yielded)
      expect(offers(g, 'p1', NOW)).toEqual([{ type: 'keep_gift', take: false }, { type: 'keep_gift', take: true }]);
      expect(offers(g, 'p2', NOW)).toEqual([]);
      expect(offers(g, HOST, NOW)).toEqual(expect.arrayContaining([{ type: 'keep_gift', take: false }, { type: 'keep_gift', take: true }]));
      expect(hostAuto(g).some((s) => s.key.startsWith('autodraw'))).toBe(false);   // the next name waits
    });

    it('they keep their own: the winner\'s old gift goes to the Misfit pile, and the turn is over', () => {
      const g0 = lost();
      const g = apply(g0, perform(g0, 'p1', { type: 'keep_gift', take: false }, ctx()));
      expect(holds(g)).toMatchObject({ gA: 'p1', gB: 'misfit', gC: 'p2' });
      expect(g.players!.p1.giftId).toBe('gA');
      expect(g.currentTurn ?? null).toBeNull();
      expect(moves(g)).toEqual([{ gift: 'A candle', from: 'p2', to: 'misfit' }]);
      expect(handoverLines(g)).toEqual([`${n(g, 'p2')} puts A candle on the Misfit pile`]);
    });

    it('they take the winner\'s old gift: their own goes to the pile', () => {
      const g0 = lost();
      const g = apply(g0, perform(g0, 'p1', { type: 'keep_gift', take: true }, ctx()));
      expect(holds(g)).toMatchObject({ gA: 'misfit', gB: 'p1', gC: 'p2' });
      expect(g.players!.p1.giftId).toBe('gB');
      expect(g.gifts!.gA.naughtyLevel).toBe(0);
    });

    it('left alone until the time is up, they keep their own (nobody loses a gift they liked by being slow); it cannot be chosen twice', () => {
      const g0 = lost();
      const step = hostAuto(g0).find((s) => s.key.startsWith('keep|'))!;
      expect(step.at).toBe(NOW + KEEP_CHOICE_MS);
      const g = apply(g0, step.run(g0, { ...ctx(), now: NOW + KEEP_CHOICE_MS }));
      expect(holds(g)).toMatchObject({ gA: 'p1', gB: 'misfit' });
      expect(keepChoice(g, true, NOW).error).toBeTruthy();
    });

    it('with no gift of their own there is nothing to choose: they are handed the winner\'s old gift as before', () => {
      const g = settle(room({ pot: 3, isYieldDuel: true, yieldingOpener: 'p3', giftId: 'gC', challengerId: 'p2', defenderId: 'p1', bids: { p1: { amount: 3 }, p2: { amount: 4 } }, openerId: 'p3' }, {},
        (x) => { x.players!.p1.giftId = null as never; x.gifts!.gA.ownerId = 'p4'; x.players!.p4.giftId = 'gA'; }), 'p2');
      expect(g.currentTurn ?? null).toBeNull();
      expect(g.players!.p1.giftId).toBe('gB');
    });
  });

  it('the Misfit Lottery: a steal sends the Misfit to the loser; nobody bid, the active player takes it', () => {
    const endgame = (x: Game) => { x.phase = 'endgame'; x.players!.p2.giftId = null as never; x.gifts!.gB.ownerId = 'p4'; x.players!.p4.giftId = 'gB'; };
    const steal = settle(room({ isEndgameSteal: true, isMisfitDuel: true, misfitId: 'gM', misfitName: 'Fruitcake' }, {}, endgame), 'p2');
    expect(moves(steal)).toEqual([{ gift: 'Fuzzy socks', from: 'p1', to: 'p2' }, { gift: 'Fruitcake', from: 'misfit', to: 'p1' }]);
    const nobids = settle(room({ isNoBidsDuel: true, isMisfitDuel: true, giftId: 'gM', misfitId: 'gM', misfitName: 'Fruitcake' }, {}, endgame), 'p1');
    expect(moves(nobids)).toEqual([{ gift: 'Fruitcake', from: 'misfit', to: 'p2' }]);
    const auction = settle(room({ pot: 2, isEndgameAuction: true, isMisfitDuel: true, giftId: 'gM', misfitId: 'gM', misfitName: 'Fruitcake', bidderHadGift: true, bidderOldGift: 'gA' }, {}, endgame), 'p1');
    expect(moves(auction)).toEqual([{ gift: 'Fruitcake', from: 'misfit', to: 'p1' }, { gift: 'Fuzzy socks', from: 'p1', to: 'p2' }]);
  });

  it('a Misfit claimed by Reprisal: it is taken from the pile and the claimer\'s own gift goes there', () => {
    const g0 = room({}, {}, (x) => { x.currentTurn = { phase: 'reprisal', reprisalPlayerId: 'p2', excludedGiftId: 'gA', reprisalDepth: 1 }; });
    const g = apply(g0, chooseReprisal(g0, 'gM', NOW));
    expect(moves(g)).toEqual([{ gift: 'Fruitcake', from: 'misfit', to: 'p2' }, { gift: 'A candle', from: 'p2', to: 'misfit' }]);
  });

  it('Undo puts the gifts back, so there is nothing to hand over', () => {
    const g = settle(room({ pot: 2, bids: { p2: { amount: 2 } }, openerId: 'p1' }), 'p2');
    expect(apply(g, undoDuel(g)).handover).toBeUndefined();
  });
});

describe('how the screens say it', () => {
  /** The yield duel settled (the Mug to p2), then p1 taking p2's old gift: every gift that moved, as two hand-overs. */
  const duelled = (settings: Settings = {}) => settle(room({ pot: 3, isYieldDuel: true, yieldingOpener: 'p3', giftId: 'gC', bids: { p1: { amount: 3 }, p2: { amount: 4 } }, openerId: 'p3' }, settings), 'p2');
  const swapped = (settings: Settings = {}) => { const g = duelled(settings); return apply(g, keepChoice(g, true, NOW)); };

  it('in one room the shared screen says who hands what to whom', () => {
    const d = duelled();
    expect(handoverLines(d)).toEqual([`${n(d, 'p3')} hands the Mug to ${n(d, 'p2')}`]);
    const g = swapped();
    expect(handoverLines(g)).toEqual([`${n(g, 'p2')} hands A candle to ${n(g, 'p1')}`, `${n(g, 'p1')} puts the Fuzzy socks on the Misfit pile`]);
  });

  it('in one room each person in a move is told what to do, and nobody else is told anything', () => {
    const d = duelled();
    expect(myHandover(d, 'p3')).toEqual([`Hand the Mug to ${n(d, 'p2')}.`]);
    expect(myHandover(d, 'p2')).toEqual([`Collect the Mug from ${n(d, 'p3')}.`]);
    const g = swapped();
    expect(myHandover(g, 'p2')).toEqual([`Hand A candle to ${n(g, 'p1')}.`]);
    expect(myHandover(g, 'p1')).toEqual([`Collect A candle from ${n(g, 'p2')}.`, 'Put the Fuzzy socks on the Misfit pile.']);
    expect(myHandover(g, 'p4')).toEqual([]);
  });

  it('a gift from the pile is taken from it', () => {
    const g0 = room({}, {}, (x) => { x.currentTurn = { phase: 'reprisal', reprisalPlayerId: 'p2', excludedGiftId: 'gA', reprisalDepth: 1 }; });
    const g = apply(g0, chooseReprisal(g0, 'gM', NOW));
    expect(handoverLines(g)).toEqual([`${n(g, 'p2')} takes the Fruitcake from the Misfit pile`, `${n(g, 'p2')} puts A candle on the Misfit pile`]);
    expect(myHandover(g, 'p2')).toEqual(['Take the Fruitcake from the Misfit pile.', 'Put A candle on the Misfit pile.']);
  });

  it('on a video call nothing can be handed over: the shared screen says who has what, the devices nothing', () => {
    const d = duelled({ giftsAhead: true });
    expect(handoverLines(d)).toEqual([`${n(d, 'p2')} now has the Mug`]);
    const g = swapped({ giftsAhead: true });
    expect(handoverLines(g)).toEqual([`${n(g, 'p1')} now has A candle`, 'The Fuzzy socks goes to the Misfit pile']);
    for (const id of ['p1', 'p2', 'p3', 'p4']) expect(myHandover(g, id)).toEqual([]);
  });

  it('the screens in words carry it while the strip is up, then drop it', () => {
    const g = duelled();
    expect(tvScreen(g, NOW + 1000).lines).toContain(`${n(g, 'p3')} hands the Mug to ${n(g, 'p2')}`);
    expect(phoneScreen(g, 'p3', NOW + 1000).lines).toContain(`Hand the Mug to ${n(g, 'p2')}.`);
    expect(phoneScreen(g, 'p4', NOW + 1000).lines.join(' ')).not.toMatch(/Hand|Collect/);
    expect(tvScreen(g, NOW + HANDOVER_SHOW_MS + 1).lines.join(' ')).not.toMatch(/hands/);
  });
});
