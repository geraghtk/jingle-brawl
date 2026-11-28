// The turn's facts every screen and the rules share: whose gift it is, what it is called, who has bid,
// and what comes between two turns. (They used to be worked out in ten places, by two different rules.)
import { describe, expect, it } from 'vitest';
import * as A from './actions';
import { hostAuto } from './hostauto';
import { projectGame } from './projection';
import { HOST, offers } from './table';
import { apply, ctx, NOW, table } from './testkit';
import { betweenTurns, bidProgress, giftOnTable, MYSTERY_GIFT, sitterOf } from './turn';
import type { Game } from './types';

function opened(n: number, settings = {}): { g: Game; opener: string; bidders: string[] } {
  let g = table(n, settings);
  g = apply(g, A.drawGift(g, 'Socks', 'gA', ctx(3)));
  const opener = g.currentTurn!.openerId!;
  return { g, opener, bidders: Object.keys(g.players!).filter((id) => id !== opener) };
}
function auction(n = 4): Game {
  const g = table(n);
  g.phase = 'endgame';
  g.gifts = { m1: { name: 'Fruitcake', ownerId: 'misfit', naughtyLevel: 2, misfitOrder: 1 } };
  g.currentTurn = { phase: 'endgame_bidding', activePlayerId: 'p1', misfitId: 'm1', misfitName: 'Fruitcake' };
  return g;
}

describe('sitterOf: whose gift it is, so who does not bid', () => {
  it('the opener in the main game', () => {
    const { g, opener } = opened(4);
    expect(sitterOf(g.currentTurn)).toBe(opener);
    expect(sitterOf({ phase: 'reveal', openerId: 'p2', activePlayerId: 'p2', giftId: 'gA' })).toBe('p2');
    expect(sitterOf({ phase: 'naming', openerId: 'p3', activePlayerId: 'p3' })).toBe('p3');
  });
  it('the active player in a Misfit auction, whatever else the turn carries', () => {
    expect(sitterOf(auction().currentTurn)).toBe('p1');
    expect(sitterOf({ phase: 'endgame_reveal', activePlayerId: 'p1', openerId: 'p2', misfitId: 'm1' })).toBe('p1');
  });
  it('nobody without a turn', () => {
    expect(sitterOf(null)).toBeUndefined();
    expect(sitterOf(undefined)).toBeUndefined();
    expect(sitterOf({ phase: 'bidding' })).toBeUndefined();
  });
  it('is the one the engine refuses a bid from, and the one with no bid button', () => {
    for (const g of [opened(4).g, auction()]) {
      const sitter = sitterOf(g.currentTurn)!;
      expect(A.submitBid(g, sitter, 1, NOW).error).toBeTruthy();
      expect(offers(g, sitter, NOW)).toEqual([]);
      for (const id of Object.keys(g.players!).filter((x) => x !== sitter)) {
        expect(A.submitBid(g, id, 1, NOW).error).toBeFalsy();
        expect(offers(g, id, NOW).some((o) => o.type === 'bid')).toBe(true);
      }
    }
  });
});

describe('giftOnTable: the gift this turn is about', () => {
  it('the opened gift, with its Naughty Level', () => {
    const { g } = opened(3);
    expect(giftOnTable(g, g.currentTurn)).toEqual({ id: 'gA', name: 'Socks', named: 'Socks', naughty: 0, misfit: false });
    g.gifts!.gA.naughtyLevel = 3;
    expect(giftOnTable(g, g.currentTurn).naughty).toBe(3);
  });
  it('the Misfit up for auction: its own name and Naughty Level', () => {
    const g = auction();
    expect(giftOnTable(g, g.currentTurn)).toEqual({ id: 'm1', name: 'Fruitcake', named: 'Fruitcake', naughty: 2, misfit: true });
    // a view without the pile still has the turn's copy of the name
    expect(giftOnTable({ ...g, gifts: {} }, g.currentTurn)).toMatchObject({ name: 'Fruitcake', named: 'Fruitcake', naughty: 0, misfit: true });
  });
  it('a duel for a held gift during the Lottery (a steal) is about that gift, not the Misfit', () => {
    const g = auction();
    g.gifts!.g2 = { name: 'Mug', ownerId: 'p2', naughtyLevel: 1 };
    const t = { phase: 'duel' as const, challengerId: 'p1', defenderId: 'p2', giftId: 'g2', misfitId: 'm1', misfitName: 'Fruitcake' };
    expect(giftOnTable(g, t)).toMatchObject({ id: 'g2', name: 'Mug', misfit: false });
  });
  it('no name yet: one fallback to print, and nothing to put in a sentence', () => {
    const g = table(3);
    for (const t of [null, { phase: 'naming' as const, openerId: 'p1', activePlayerId: 'p1' }, { phase: 'bidding' as const, openerId: 'p1', giftId: 'gone' }]) {
      const gift = giftOnTable(g, t);
      expect(gift.name).toBe(MYSTERY_GIFT);
      expect(gift.named).toBeUndefined();
      expect(gift.misfit).toBe(false);
    }
  });
});

describe('bidProgress: who bids and who has', () => {
  it('everyone but the sitter bids; a pass counts as in; the count never passes the total', () => {
    const { g: g0, opener, bidders } = opened(5);
    let g = g0;
    expect(bidProgress(g, g.currentTurn)).toEqual({ sitter: opener, bidders, sealed: [], waiting: bidders, allIn: false });
    g = apply(g, A.submitBid(g, bidders[0], 2, NOW));
    g = apply(g, A.submitBid(g, bidders[2], 0, NOW));
    expect(bidProgress(g, g.currentTurn)).toMatchObject({ sealed: [bidders[0], bidders[2]], waiting: [bidders[1], bidders[3]], allIn: false });
    g.currentTurn!.bids!.ghost = { amount: 1 };                  // someone who has left the table
    expect(bidProgress(g, g.currentTurn).sealed).toHaveLength(2);
    g = apply(g, A.submitBid(g, bidders[1], 1, NOW));
    g = apply(g, A.submitBid(g, bidders[3], 1, NOW));
    expect(bidProgress(g, g.currentTurn)).toMatchObject({ waiting: [], allIn: true });
  });
  it('a phone and the TV count the same from their own views (sealed bids stay sealed)', () => {
    const { g: g0, bidders } = opened(4);
    const g = apply(g0, A.submitBid(g0, bidders[1], 3, NOW));
    const full = bidProgress(g, g.currentTurn);
    for (const view of [projectGame(g, { kind: 'tv' }), projectGame(g, { kind: 'phone', pid: bidders[0] })]) {
      expect(bidProgress(view, view.currentTurn)).toEqual(full);
    }
  });
  it('in a Misfit auction the active player sits out', () => {
    const g = auction();
    expect(bidProgress(g, g.currentTurn)).toMatchObject({ sitter: 'p1', bidders: ['p2', 'p3', 'p4'] });
  });
  it('a dropped phone is counted unless asked: the room does not wait for it, the screens still show it', () => {
    const { g: g0, bidders } = opened(4);
    let g = g0;
    g.players![bidders[2]].connected = false;
    g = apply(g, A.submitBid(g, bidders[0], 1, NOW));
    g = apply(g, A.submitBid(g, bidders[1], 1, NOW));
    expect(bidProgress(g, g.currentTurn)).toMatchObject({ bidders, waiting: [bidders[2]], allIn: false });
    expect(bidProgress(g, g.currentTurn, { connectedOnly: true })).toMatchObject({ bidders: [bidders[0], bidders[1]], waiting: [], allIn: true });
    // and that is the rule the room reveals by
    expect(hostAuto(g).some((s) => s.key.startsWith('reveal|'))).toBe(true);
  });
  it('nobody to bid is not "all in"', () => {
    const g = table(1);
    g.currentTurn = { phase: 'bidding', openerId: 'p1', activePlayerId: 'p1', giftId: 'gA' };
    expect(bidProgress(g, g.currentTurn)).toMatchObject({ bidders: [], allIn: false });
  });
});

describe('betweenTurns: what comes next in the main game', () => {
  const hostCan = (g: Game) => offers(g, HOST, NOW).map((o) => o.type);
  const auto = (g: Game) => hostAuto(g).map((s) => s.key.split('|')[0]);

  it('a gift to open and someone to open it: draw', () => {
    const g = table(3);
    expect(betweenTurns(g)).toEqual({ next: 'draw', bag: 3, wrapped: 3, misfits: 0 });
    expect(hostCan(g)).toEqual(['draw', 'end']);
    expect(auto(g)).toEqual([]);                                             // the host draws
    expect(auto(table(3, { autoDraw: true }))).toEqual(['autodraw']);        // or the room does
  });
  it('every gift open, someone without one, a Misfit to play for: the Misfit Lottery', () => {
    const g = table(2);
    g.gifts = { a: { name: 'A', ownerId: 'p1', naughtyLevel: 0 }, b: { name: 'B', ownerId: 'misfit', naughtyLevel: 0, misfitOrder: 1 } };
    g.players!.p1.giftId = 'a';
    expect(betweenTurns(g)).toEqual({ next: 'endgame', bag: 1, wrapped: 0, misfits: 1 });
    expect(hostCan(g)).toEqual(['endgame', 'end']);
    expect(auto(g)).toEqual(['endgame']);
  });
  it('the same with no Misfit on the pile (its holder left): nothing is left to win, so the night is done; with the room drawing it ends by itself', () => {
    const g = table(2);
    g.gifts = { a: { name: 'A', ownerId: 'p1', naughtyLevel: 0 }, b: { name: 'B', ownerId: 'gone', naughtyLevel: 0 } };
    g.players!.p1.giftId = 'a';
    expect(betweenTurns(g)).toMatchObject({ next: 'done', misfits: 0 });
    expect(hostCan(g)).toEqual(['end']);
    expect(auto(g)).toEqual([]);
    g.settings = { ...g.settings, autoDraw: true };
    expect(auto(g)).toEqual(['autoend']);
  });
  it('everyone holds a gift: done', () => {
    const g = table(2);
    g.gifts = { a: { name: 'A', ownerId: 'p1', naughtyLevel: 0 }, b: { name: 'B', ownerId: 'p2', naughtyLevel: 0 } };
    g.players!.p1.giftId = 'a'; g.players!.p2.giftId = 'b';
    expect(betweenTurns(g)).toEqual({ next: 'done', bag: 0, wrapped: 0, misfits: 0 });
    expect(hostCan(g)).toEqual(['end']);
    expect(auto({ ...g, settings: { ...g.settings, autoDraw: true } })).toEqual(['autoend']);
  });
  it('null during a turn (the naming phase too) and outside the main game', () => {
    expect(betweenTurns(opened(3).g)).toBeNull();
    const naming = apply(table(3, { autoDraw: true }), A.drawPlayer(table(3, { autoDraw: true }), ctx()));
    expect(naming.currentTurn!.phase).toBe('naming');
    expect(betweenTurns(naming)).toBeNull();
    expect(betweenTurns({ ...table(3), phase: 'lobby' })).toBeNull();
    expect(betweenTurns({ ...table(3), phase: 'endgame' })).toBeNull();
    expect(betweenTurns({ ...table(3), phase: 'ended' })).toBeNull();
  });
});
