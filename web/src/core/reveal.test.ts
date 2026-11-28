// The bids a phone lists after the reveal: in order, the top marked, a tie said plainly. And the
// other half: before the reveal a phone's own view of the game gives it nobody else's bid to list.
import { describe, expect, it } from 'vitest';
import * as A from './actions';
import * as D from './duel';
import { projectGame } from './projection';
import { BAR_FIRST_MS, BAR_STEP_MS, barUpAt, nameList, revealChart, revealedBids, revealOutcome, revealSummary } from './reveal';
import { perform } from './table';
import { apply, ctx, NOW, table } from './testkit';
import type { Game } from './types';

/** A table of `n`, a gift opened, bids sealed: `amounts` in the order of the bidders' ids. */
function bidding(n: number, amounts: number[]): { g: Game; opener: string; bidders: string[] } {
  let g = table(n);
  g = apply(g, A.drawGift(g, 'Socks', 'gA', ctx(3)));
  const opener = g.currentTurn!.openerId!;
  const bidders = Object.keys(g.players!).filter((id) => id !== opener);
  amounts.forEach((amount, i) => { g = apply(g, A.submitBid(g, bidders[i], amount, NOW + i)); });
  return { g, opener, bidders };
}
const reveal = (g: Game) => apply(g, A.revealBids(g));
const phone = (g: Game, pid: string) => projectGame(g, { kind: 'phone', pid });

describe('revealedBids', () => {
  it('before the reveal a phone has nothing to list: not from its own view, and not if it tried', () => {
    const { g, bidders } = bidding(5, [4, 2, 0, 3]);
    for (const pid of Object.keys(g.players!)) {
      const view = phone(g, pid);
      expect(revealedBids(view)).toBeNull();
      // and the view itself holds no amount but the phone's own
      for (const [id, b] of Object.entries(view.currentTurn!.bids || {})) {
        if (id !== pid) expect(b).toMatchObject({ amount: 0, sealed: true });
      }
      const others = bidders.filter((id) => id !== pid).map((id) => g.currentTurn!.bids![id].amount).filter((a) => a > 0);
      const seen = Object.entries(view.currentTurn!.bids || {}).filter(([id]) => id !== pid).map(([, b]) => b.amount);
      expect(seen.some((a) => others.includes(a))).toBe(false);
    }
  });

  it('a view that still carries a sealed bid is never listed, whatever the phase says', () => {
    const { g } = bidding(4, [3, 1, 2]);
    const view = phone(g, 'p1');
    view.currentTurn!.phase = 'reveal';                       // a screen that got ahead of itself
    expect(revealedBids(view)).toBeNull();
  });

  it('after the reveal every phone lists every bid, highest first, passes last', () => {
    const { g: g0, opener, bidders } = bidding(5, [2, 4, 0, 3]);
    const g = reveal(g0);
    for (const pid of Object.keys(g.players!)) {
      const r = revealedBids(phone(g, pid))!;
      expect(r.rows.map((x) => x.amount)).toEqual([4, 3, 2, 0]);
      expect(r.rows.map((x) => x.id)).toEqual([bidders[1], bidders[3], bidders[0], bidders[2]]);
      expect(r.rows.map((x) => x.place)).toEqual([1, 2, 3, null]);
      expect(r.rows.map((x) => x.top)).toEqual([true, false, false, false]);
      expect(r).toMatchObject({ top: 4, leaders: [bidders[1]], tie: false, sitter: opener });
      expect(r.rows.some((x) => x.id === opener)).toBe(false);          // the opener does not bid
    }
  });

  it('a tie: every top bid is marked and shares first place; the first to seal is listed first', () => {
    const { g: g0, bidders } = bidding(5, [3, 1, 3, 3]);
    const r = revealedBids(phone(reveal(g0), bidders[0]))!;
    expect(r.tie).toBe(true);
    expect(r.leaders).toEqual([bidders[0], bidders[2], bidders[3]]);
    expect(r.rows.map((x) => x.place)).toEqual([1, 1, 1, 4]);
  });

  it('someone who never sent a bid is listed as such, after the passes; nobody bidding is no top at all', () => {
    const { g: g0, bidders } = bidding(4, [0, 0]);
    const r = revealedBids(reveal(g0))!;
    expect(r.rows).toEqual([
      { id: bidders[0], amount: 0, top: false, place: null },
      { id: bidders[1], amount: 0, top: false, place: null },
      { id: bidders[2], amount: 0, top: false, place: null, missing: true },
    ]);
    expect(r).toMatchObject({ top: 0, leaders: [], tie: false });
  });

  it('the Misfit auction: sealed while bidding, listed after its reveal, without the active player', () => {
    let g = table(4);
    g.phase = 'endgame';
    g.gifts = { m1: { name: 'Fruitcake', ownerId: 'misfit', naughtyLevel: 0, misfitOrder: 1 } };
    g.currentTurn = { phase: 'endgame_bidding', activePlayerId: 'p1', misfitId: 'm1', misfitName: 'Fruitcake' };
    g = apply(g, A.submitBid(g, 'p2', 2, NOW));
    g = apply(g, A.submitBid(g, 'p3', 4, NOW + 1));
    expect(revealedBids(phone(g, 'p2'))).toBeNull();
    expect(phone(g, 'p2').currentTurn!.bids!.p3).toMatchObject({ amount: 0, sealed: true });
    g = apply(g, D.revealAuction(g));
    expect(g.currentTurn!.phase).toBe('endgame_reveal');
    const r = revealedBids(phone(g, 'p2'))!;
    expect(r.rows.map((x) => [x.id, x.amount])).toEqual([['p3', 4], ['p2', 2], ['p4', 0]]);
    expect(r.sitter).toBe('p1');
  });

  it('nothing to list outside a reveal', () => {
    expect(revealedBids(table(3))).toBeNull();
  });
});

describe('revealSummary', () => {
  it('says who is on top, from my seat', () => {
    const { g: g0, bidders } = bidding(5, [2, 4, 0, 3]);
    const g = reveal(g0);
    const r = revealedBids(g)!;
    const top = g.players![bidders[1]].name;
    expect(revealSummary(g, r, bidders[0])).toBe(`${top} has the top bid: 4 chips.`);
    expect(revealSummary(g, r, bidders[1])).toBe('You have the top bid: 4 chips.');
  });
  it('says a tie plainly, with me last', () => {
    const { g: g0, bidders } = bidding(4, [1, 1, 0]);
    const g = reveal(g0);
    const r = revealedBids(g)!;
    const [a, b] = bidders.map((id) => g.players![id].name);
    expect(revealSummary(g, r)).toBe(`A tie at 1 chip: ${a} and ${b}.`);
    expect(revealSummary(g, r, bidders[0])).toBe(`A tie at 1 chip: ${b} and you.`);
    const three = bidding(5, [2, 2, 2, 1]);
    const g3 = reveal(three.g);
    expect(revealSummary(g3, revealedBids(g3)!)).toMatch(/^A 3-way tie at 2 chips: .+, .+ and .+\.$/);
  });
  it('nobody bid', () => {
    const { g: g0 } = bidding(3, [0, 0]);
    const g = reveal(g0);
    expect(revealSummary(g, revealedBids(g)!)).toBe('Nobody bid.');
  });
  it('nameList', () => {
    expect(nameList(['A'])).toBe('A');
    expect(nameList(['A', 'B'])).toBe('A and B');
    expect(nameList(['A', 'B', 'C'])).toBe('A, B and C');
  });
});

describe('revealChart (the TV and the console draw the same reveal as the phone lists)', () => {
  it('a bar for each bid, the passes underneath, nobody who sent nothing', () => {
    const { g: g0, bidders } = bidding(6, [2, 4, 0, 3]);          // the fifth bidder never sends one
    const c = revealChart(revealedBids(reveal(g0)));
    expect(c.bars.map((x) => [x.id, x.amount])).toEqual([[bidders[1], 4], [bidders[3], 3], [bidders[0], 2]]);
    expect(c.rest.map((x) => x.id)).toEqual([bidders[2]]);
    expect([...c.bars, ...c.rest].some((x) => x.missing)).toBe(false);
  });

  it('a screen with room for only so many bars gets the highest; the other bids lead the row underneath', () => {
    const { g: g0, bidders } = bidding(6, [1, 4, 0, 3, 2]);
    const c = revealChart(revealedBids(reveal(g0)), 2);
    expect(c.bars.map((x) => x.amount)).toEqual([4, 3]);
    expect(c.rest.map((x) => [x.id, x.amount])).toEqual([[bidders[4], 2], [bidders[0], 1], [bidders[2], 0]]);
  });

  it('nothing to draw before the reveal, or when the bids were skipped', () => {
    const { g } = bidding(4, [1, 2, 3]);
    expect(revealChart(revealedBids(phone(g, 'p1')))).toEqual({ bars: [], rest: [] });
    expect(revealChart(null)).toEqual({ bars: [], rest: [] });
    const skipped = apply(g, A.skipBidding(g));
    expect(revealChart(revealedBids(skipped))).toEqual({ bars: [], rest: [] });
  });

  it('the bars go up one at a time, at one pace for every screen', () => {
    expect(barUpAt(0)).toBe(BAR_FIRST_MS);
    expect(barUpAt(3) - barUpAt(2)).toBe(BAR_STEP_MS);
  });
});

describe('the runner-up (Challenger 2 if the opener yields)', () => {
  it('is the second-highest bidder under a single top bid', () => {
    const { g: g0, bidders } = bidding(5, [2, 4, 0, 3]);
    const r = revealedBids(reveal(g0))!;
    expect(r.runner).toBe(bidders[3]);
    expect(r.rows.filter((x) => x.runner).map((x) => x.id)).toEqual([bidders[3]]);
  });

  it('is nobody when the top bid is tied (a party game picks among the tied) or there is one bid', () => {
    const tie = revealedBids(reveal(bidding(5, [3, 3, 2, 0]).g))!;
    expect(tie.runner).toBeUndefined();
    expect(tie.rows.some((x) => x.runner)).toBe(false);
    const one = revealedBids(reveal(bidding(4, [0, 2, 0]).g))!;
    expect(one.runner).toBeUndefined();
  });

  it('two tied for second: the one the engine would send in, not just the second row', () => {
    const { g: g0, bidders } = bidding(5, [2, 4, 2, 0]);
    let g = apply(g0, A.submitBid(g0, bidders[0], 2, NOW + 50));    // the first bidder seals again, later than the third
    g = reveal(g);
    const r = revealedBids(g)!;
    expect(r.rows.map((x) => x.id).slice(0, 3)).toEqual([bidders[1], bidders[2], bidders[0]]);
    expect(r.runner).toBe(revealOutcome(g)!.second);
    expect(r.rows.find((x) => x.runner)!.id).toBe(r.runner);
    // and the opener's Yield on their phone sends in exactly those two
    const yielded = apply(g, perform(g, g.currentTurn!.openerId!, { type: 'yield' }, ctx()));
    expect([yielded.currentTurn!.yieldC1, yielded.currentTurn!.yieldC2]).toEqual([r.leaders[0], r.runner]);
  });
});

describe('revealOutcome: what the bids mean, for every screen', () => {
  it('null before the reveal and outside a turn', () => {
    const { g } = bidding(4, [1, 2, 3]);
    expect(revealOutcome(g)).toBeNull();
    expect(revealOutcome(phone(g, 'p1'))).toBeNull();
    expect(revealOutcome(table(3))).toBeNull();
    const ahead = phone(g, 'p1');
    ahead.currentTurn!.phase = 'reveal';                        // a view that still holds a sealed bid
    expect(revealOutcome(ahead)).toBeNull();
  });

  it('nobody bid: the opener keeps it or plays a Gambit', () => {
    const { g: g0, opener } = bidding(4, [0, 0, 0]);
    expect(revealOutcome(reveal(g0))).toEqual({ kind: 'nobids', auction: false, sitter: opener, top: 0, leaders: [], n: 0, next: 'keep_or_gambit', waitsFor: [opener] });
  });

  it('one bid: that bidder duels the opener, and the table waits for those two', () => {
    const { g: g0, opener, bidders } = bidding(4, [0, 3, 0]);
    expect(revealOutcome(reveal(g0))).toEqual({ kind: 'single', auction: false, sitter: opener, top: 3, leaders: [bidders[1]], n: 1, challenger: bidders[1], next: 'duel', waitsFor: [bidders[1], opener] });
  });

  it('a top bid and a second: the opener chooses to fight the first or yield to the two', () => {
    const { g: g0, opener, bidders } = bidding(5, [2, 4, 0, 3]);
    expect(revealOutcome(reveal(g0))).toEqual({ kind: 'second', auction: false, sitter: opener, top: 4, leaders: [bidders[1]], n: 1, challenger: bidders[1], second: bidders[3], next: 'fight_or_yield', waitsFor: [opener] });
  });

  it('a tie at the top, of two or more: no challenger yet', () => {
    const { g: g0, opener, bidders } = bidding(5, [3, 1, 3, 3]);
    const o = revealOutcome(reveal(g0))!;
    expect(o).toMatchObject({ kind: 'tie', n: 3, top: 3, leaders: [bidders[0], bidders[2], bidders[3]], next: 'fight_or_yield', waitsFor: [opener] });
    expect(o.challenger).toBeUndefined();
    expect(revealOutcome(reveal(bidding(4, [2, 2, 1]).g))).toMatchObject({ kind: 'tie', n: 2 });
  });

  it('reads the same from every screen once the bids are open', () => {
    const g = reveal(bidding(5, [2, 4, 0, 3]).g);
    const full = revealOutcome(g);
    expect(revealOutcome(projectGame(g, { kind: 'tv' }))).toEqual(full);
    expect(revealOutcome(projectGame(g, { kind: 'host' }))).toEqual(full);
    for (const pid of Object.keys(g.players!)) expect(revealOutcome(phone(g, pid))).toEqual(full);
  });

  it('a Misfit auction: the highest bidder duels the active player, however many bid; nobody: they pick someone', () => {
    let g = table(4);
    g.phase = 'endgame';
    g.gifts = { m1: { name: 'Fruitcake', ownerId: 'misfit', naughtyLevel: 0, misfitOrder: 1 } };
    g.currentTurn = { phase: 'endgame_bidding', activePlayerId: 'p1', misfitId: 'm1', misfitName: 'Fruitcake' };
    const none: Game = { ...g, currentTurn: { ...g.currentTurn!, phase: 'endgame_reveal' } };   // (the engine goes straight to endgame_nobids; a screen may still be asked)
    expect(revealOutcome(none)).toMatchObject({ kind: 'nobids', auction: true, sitter: 'p1', next: 'pick_defender', waitsFor: ['p1'] });
    g = apply(g, A.submitBid(g, 'p2', 2, NOW));
    g = apply(g, A.submitBid(g, 'p3', 4, NOW + 1));
    g = apply(g, D.revealAuction(g));
    expect(revealOutcome(g)).toMatchObject({ kind: 'single', auction: true, sitter: 'p1', top: 4, challenger: 'p3', next: 'duel', waitsFor: ['p3', 'p1'] });
    expect(revealOutcome(g)!.second).toBeUndefined();
  });
});
