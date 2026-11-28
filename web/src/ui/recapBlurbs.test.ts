import { describe, expect, it } from 'vitest';
import type { Game } from '../core/types';
import { AWARD_BLURBS } from './quips/screenPools';
import { awardBlurb, recapWithBlurbs } from './recapBlurbs';

const night = (createdAt: number): Game => ({
  phase: 'ended', createdAt,
  players: {
    p1: { name: 'Ann', chips: 0, duelWins: 3, duelLosses: 0, duelsFought: 3 },
    p2: { name: 'Bo', chips: 9, duelWins: 1, duelLosses: 2, duelsFought: 3 },
    p3: { name: 'Cy', chips: 4, duelWins: 0, duelLosses: 1, duelsFought: 1 },
  },
  gifts: {},
});

describe('the recap\'s blurbs', () => {
  it('every award has a pool, and the blurb has the number filled in', () => {
    const r = recapWithBlurbs(night(1));
    const champ = r.awards.find((a) => a.id === 'duel_champ')!;
    expect(champ.n).toBe(3);
    expect(AWARD_BLURBS.duel_champ!.some((b) => b.replace('{n}', '3') === champ.detail)).toBe(true);
    for (const a of r.awards) expect(a.detail, a.id).not.toMatch(/[{}]/);
  });
  it('the same room shows the same blurb on every screen; another room can show another', () => {
    const a = (n: number) => recapWithBlurbs(night(n)).awards.map((x) => x.detail).join('|');
    expect(a(7)).toBe(a(7));
    expect(new Set([1, 2, 3, 4, 5, 6, 7, 8].map(a)).size).toBeGreaterThan(1);
  });
  it('an award with no blurb pool keeps its plain fact', () => {
    expect(awardBlurb({ createdAt: 1 }, { id: 'nope' as never })).toBeNull();
  });
});
