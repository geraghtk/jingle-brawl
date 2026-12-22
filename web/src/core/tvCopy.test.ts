// Small words on the shared screen that were plainly wrong at Kevin's party ("Both bid 1 chips", "0 gift",
// "defended for free" under a challenger who lost).
import { describe, expect, it } from 'vitest';
import { resolveDuel } from './duel';
import { apply, NOW, table } from './testkit';
import type { Game } from './types';
import { auctionLine, cornerRole, countOf as count, GAMBIT_WHY, loserNote, misfitWhy, reprisalWhy } from './labels';

describe('counting things', () => {
  it('one is singular, nothing and many are plural', () => {
    expect([count(0, 'gift'), count(1, 'gift'), count(2, 'gift')]).toEqual(['0 gifts', '1 gift', '2 gifts']);
  });
});

describe("under the loser's name", () => {
  it('a defender defends for free; a challenger who lost says so; chips paid are counted', () => {
    expect(loserNote({ loserPaid: 0 })).toBe('defended for free');
    expect(loserNote({ loserPaid: 0, loserChallenged: true })).toBe('challenged and lost');
    expect(loserNote({ loserPaid: 3, loserChallenged: true })).toBe('paid 3');
  });
  it('the room says which the loser was', () => {
    const duel = (winner: string): Game => {
      const g = table(3);
      g.gifts = { g1: { name: 'Socks', ownerId: 'p1', naughty: 0 } as never };
      g.players!.p1.giftId = 'g1';
      g.currentTurn = { phase: 'duel', giftId: 'g1', challengerId: 'p2', defenderId: 'p1', openerId: 'p1', activePlayerId: 'p1', bids: {}, pot: 0 } as never;
      return apply(g, resolveDuel(g, winner, NOW));
    };
    expect(duel('p1').lastDuel).toMatchObject({ loserId: 'p2', loserChallenged: true });
    expect(duel('p2').lastDuel?.loserChallenged).toBeUndefined();
  });
});

describe('what a moment means, on the shared screen', () => {
  it('a Reprisal names who may strike back; a Gambit says the choice; a Misfit says it will find a home', () => {
    expect(reprisalWhy('Bob')).toBe('Bob lost, and may now pay to pick a fight over a different gift. Or sulk. Both are allowed.');
    expect(GAMBIT_WHY).toContain("Keep the gift, or play the Grump's Gambit");
    expect(misfitWhy('the Fuzzy socks')).toBe('To the Misfit pile with the Fuzzy socks. Unloved for now. Somebody is taking them home later, like it or not.');
    expect(misfitWhy('A candle')).toContain('taking it home later');
    expect(misfitWhy('the Glass')).toContain('taking it home later');       // (ends in ss: one thing)
    for (const line of [reprisalWhy('Bob'), GAMBIT_WHY, misfitWhy('a mug')]) expect(line).not.toMatch(/\u2014/);
  });
});

describe('the corners before a duel, and the auction line', () => {
  const bids = { a: { amount: 3 }, b: { amount: 5 } };
  it('a challenger is said to have chips in the pot only when they do', () => {
    expect(cornerRole({ challengerId: 'a', bids }, 'a')).toBe('Challenger · 3 chips in the pot');
    expect(cornerRole({ challengerId: 'a', bids: { a: { amount: 1 } } }, 'a')).toBe('Challenger · 1 chip in the pot');
    expect(cornerRole({ challengerId: 'a', bids: null }, 'a')).toBe('Challenger');          // a steal, a Gambit: nothing staked on the duel
    expect(cornerRole({ challengerId: 'a', bids }, 'b')).toBe('Defender · defends for free');
  });
  it('in a duel between two bidders both are challengers, each in for half their bid', () => {
    expect(cornerRole({ challengerId: 'a', isYieldDuel: true, bids }, 'b')).toBe('Challenger · 2 chips in the pot');
    expect(cornerRole({ challengerId: 'a', isYieldDuel: true, bids }, 'a')).toBe('Challenger · 1 chip in the pot');
  });
  it('the auction names who cannot bid', () => {
    expect(auctionLine('Ann')).toBe('Everyone but Ann can bid. Ann duels the top bidder.');
  });
});
