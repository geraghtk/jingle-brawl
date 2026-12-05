// Gifts changing hands: what the room records when a duel is settled or a Misfit is claimed, and how the shared
// screen and each device word it (in one room: hand it over; on a video call: who has what now).
import { describe, expect, it } from 'vitest';
import { undoDuel } from './admin';
import { chooseReprisal, resolveDuel } from './duel';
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
    expect(moves(h)).toEqual([
      { gift: 'Mug', from: 'p3', to: 'p2' }, { gift: 'A candle', from: 'p2', to: 'p1' }, { gift: 'Fuzzy socks', from: 'p1', to: 'misfit' },
    ]);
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
  const swapped = (settings: Settings = {}) => settle(room({ pot: 3, isYieldDuel: true, yieldingOpener: 'p3', giftId: 'gC', bids: { p1: { amount: 3 }, p2: { amount: 4 } }, openerId: 'p3' }, settings), 'p2');

  it('in one room the shared screen says who hands what to whom', () => {
    const g = swapped();
    expect(handoverLines(g)).toEqual([
      `${n(g, 'p3')} hands the Mug to ${n(g, 'p2')}`, `${n(g, 'p2')} hands A candle to ${n(g, 'p1')}`, `${n(g, 'p1')} puts the Fuzzy socks on the Misfit pile`,
    ]);
  });

  it('in one room each person in a move is told what to do, and nobody else is told anything', () => {
    const g = swapped();
    expect(myHandover(g, 'p3')).toEqual([`Hand the Mug to ${n(g, 'p2')}.`]);
    expect(myHandover(g, 'p2')).toEqual([`Collect the Mug from ${n(g, 'p3')}.`, `Hand A candle to ${n(g, 'p1')}.`]);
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
    const g = swapped({ giftsAhead: true });
    expect(handoverLines(g)).toEqual([`${n(g, 'p2')} now has the Mug`, `${n(g, 'p1')} now has A candle`, 'The Fuzzy socks goes to the Misfit pile']);
    for (const id of ['p1', 'p2', 'p3', 'p4']) expect(myHandover(g, id)).toEqual([]);
  });

  it('the screens in words carry it while the strip is up, then drop it', () => {
    const g = swapped();
    expect(tvScreen(g, NOW + 1000).lines).toContain(`${n(g, 'p3')} hands the Mug to ${n(g, 'p2')}`);
    expect(phoneScreen(g, 'p3', NOW + 1000).lines).toContain(`Hand the Mug to ${n(g, 'p2')}.`);
    expect(phoneScreen(g, 'p4', NOW + 1000).lines.join(' ')).not.toMatch(/Hand|Collect/);
    expect(tvScreen(g, NOW + HANDOVER_SHOW_MS + 1).lines.join(' ')).not.toMatch(/hands/);
  });
});
