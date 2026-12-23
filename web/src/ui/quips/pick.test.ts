import { describe, expect, it } from 'vitest';
import type { Game } from '../../core/types';
import { BONUS_CHEEK, SCREEN_LINES } from './screenPools';
import { afterName, bonusCheek, chipsText, CRITIC_LINE_MS, criticLine, duelStep, fill, orderOf, quip, screenLine, spotPattern, turnStep } from './pick';

const pool = Array.from({ length: 12 }, (_, i) => `line ${i}`);

describe('quip: the picker', () => {
  it('the same seed and step always give the same line', () => {
    for (let s = -3; s < 40; s++) expect(quip(pool, 'ABCD|x', s)).toBe(quip(pool, 'ABCD|x', s));
  });
  it('any pool.length consecutive steps give different lines', () => {
    for (const seed of ['a', 'ROOM|bidTitle|', '1700000000000|haveGift|p3']) {
      for (const from of [0, 5, 31, -7]) {
        const seen = Array.from({ length: pool.length }, (_, i) => quip(pool, seed, from + i));
        expect(new Set(seen).size, `${seed} from ${from}`).toBe(pool.length);
      }
    }
  });
  it('the order is a permutation, and different rooms get different orders', () => {
    const a = orderOf(20, 'room one'), b = orderOf(20, 'room two');
    expect([...a].sort((x, y) => x - y)).toEqual(Array.from({ length: 20 }, (_, i) => i));
    expect(a).not.toEqual(b);
    const firsts = new Set(Array.from({ length: 30 }, (_, i) => quip(pool, `room ${i}`, 0)));
    expect(firsts.size).toBeGreaterThan(4);
  });
  it('a pool of one always gives its line', () => {
    expect(quip(['only'], 'x', 9)).toBe('only');
  });
});

describe('fill', () => {
  it('fills the name, the amount and the number', () => {
    expect(fill('{name} bid {chips}, {n} times', { name: 'Al', chips: chipsText(1), n: 3 })).toBe('Al bid 1 chip, 3 times');
    expect(chipsText(4)).toBe('4 chips');
  });
  it('splits a line at its leading name', () => {
    expect(afterName('{name} is stealing!')).toBe(' is stealing!');
  });
});

const game = (opened: number, duels = 0, phase?: 'naming'): Game => ({
  phase: 'main', createdAt: 1700000000000,
  gifts: Object.fromEntries(Array.from({ length: opened }, (_, i) => [`g${i}`, { name: `g${i}`, ownerId: 'p1', naughtyLevel: 0 }])),
  players: { p1: { name: 'A', chips: 5, duelsFought: duels }, p2: { name: 'B', chips: 5, duelsFought: duels } },
  currentTurn: phase ? { phase } : null,
});

describe('screenLine: the same for every screen, steady through a turn', () => {
  it('two screens holding the same game show the same line', () => {
    const a = game(3), b = JSON.parse(JSON.stringify(a)) as Game;
    for (const spot of Object.keys(SCREEN_LINES) as (keyof typeof SCREEN_LINES)[]) expect(screenLine(spot, a)).toBe(screenLine(spot, b));
  });
  it('a line does not change while the turn goes on (chips, bids and phases move, the step does not)', () => {
    const before = game(3);
    const during = { ...game(3), currentTurn: { phase: 'bidding' as const, giftId: 'g2', bids: { p2: { amount: 2 } } } };
    const later = { ...during, currentTurn: { ...during.currentTurn, phase: 'reveal' as const } };
    expect(screenLine('bidTitle', during)).toBe(screenLine('bidTitle', later));
    expect(screenLine('bidTitle', during)).toBe(screenLine('bidTitle', before));
  });
  it('the line for the gift being named is the line once it is named', () => {
    const naming = game(2, 0, 'naming'), named = game(3);
    expect(turnStep(naming)).toBe(turnStep(named));
    expect(screenLine('drawnKicker', naming)).toBe(screenLine('drawnKicker', named));
  });
  it('the next turn moves on, and a night uses a pool up before repeating', () => {
    const lines = Array.from({ length: SCREEN_LINES.bidTitle.length }, (_, i) => screenLine('bidTitle', game(i + 1)));
    expect(new Set(lines).size).toBe(lines.length);
  });
  it('a duel moves the duel spots on, not the turn spots', () => {
    expect(duelStep(game(3, 2))).toBe(2);
    expect(screenLine('bidTitle', game(3, 0))).toBe(screenLine('bidTitle', game(3, 4)));
    expect(screenLine('verdictLose', game(3, 0))).not.toBe(screenLine('verdictLose', game(3, 1)));
  });
  it('another room, another order; a salt (a phone) another order', () => {
    const other = { ...game(3), createdAt: 1700000999999 };
    const spots = Object.keys(SCREEN_LINES) as (keyof typeof SCREEN_LINES)[];
    expect(spots.some((s) => screenLine(s, game(3)) !== screenLine(s, other))).toBe(true);
    expect(spots.some((s) => screenLine(s, game(3)) !== screenLine(s, game(3), 'p2'))).toBe(true);
  });
});

describe('spotPattern', () => {
  it('matches every line of the spot, and the reveal title as it reads on screen', () => {
    for (const l of SCREEN_LINES.bidLocked) expect(l).toMatch(spotPattern('bidLocked'));
    expect('The bids, revealed.').toMatch(spotPattern('revealTitle'));
    expect('Nope, no such line').not.toMatch(spotPattern('bidLocked'));
  });
});

describe('the dev switch ?quip=<index>', () => {
  it('forces every pool to the line at that index (so a layout can be judged on its longest line), and is ignored without it', () => {
    const g = globalThis as { location?: unknown };
    const was = g.location;
    try {
      g.location = { search: '?quip=3' };
      expect(quip(pool, 'any', 0)).toBe(pool[3]);
      expect(quip(pool, 'any', 7)).toBe(pool[3]);
      expect(quip(pool, 'any', 7)).toBe(pool[3]);
      expect(screenLine('bidTitle', game(2))).toBe(SCREEN_LINES.bidTitle[3]);
      g.location = { search: '?quip=15' };
      expect(quip(pool, 'any', 0)).toBe(pool[15 % pool.length]);
      g.location = { search: '' };
      expect(quip(pool, 'any', 0)).not.toBeUndefined();
    } finally { g.location = was; }
  });
});

describe('bonusCheek: the line under BONUS ROUND', () => {
  it('another each round until all have been up, and each fits the phone', () => {
    const lines = BONUS_CHEEK.map((_, i) => bonusCheek({ createdAt: 7, bonus: { count: i + 1 } } as unknown as Game));
    expect(new Set(lines).size).toBe(BONUS_CHEEK.length);
    for (const l of BONUS_CHEEK) expect(l.length, l).toBeLessThanOrEqual(40);
  });
});

describe('criticLine: what the critic is doing while everyone waits', () => {
  const T0 = 1_700_000_000_000;
  const game = { createdAt: 7, minigame: { type: 'draw_off', phase: 'judging', startedAt: T0 - 90_000, judgingStartedAt: T0 } } as unknown as Game;
  const at = (beat: number) => criticLine(game, T0 + beat * CRITIC_LINE_MS + 10);
  const all = SCREEN_LINES.drawOffStages.length + SCREEN_LINES.drawOffJudging.length;
  it('reviews, then contemplates, then critiques, with another line after each', () => {
    expect([0, 2, 4].map(at)).toEqual(['The critic is reviewing...', 'The critic is contemplating...', 'The critic is critiquing...']);
    for (const b of [1, 3, 5]) expect(SCREEN_LINES.drawOffJudging as readonly string[]).toContain(at(b));
  });
  it('keeps changing however long the critic takes, and repeats nothing until every line has been up', () => {
    const lines = Array.from({ length: all }, (_, b) => at(b));
    expect(new Set(lines).size).toBe(all);
    expect(at(all)).toBe(lines[0]);
  });
  it('a line stays up for its whole time, and a clock a little behind shows the first', () => {
    expect(criticLine(game, T0 + CRITIC_LINE_MS - 1)).toBe(at(0));
    expect(criticLine(game, T0 - 400)).toBe(at(0));
  });
});
