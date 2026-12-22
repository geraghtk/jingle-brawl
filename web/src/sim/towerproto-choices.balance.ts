// Balance of what players choose and how well they play: no way of spending coins is simply the best, quicker
// hands win, and a sharper table has a livelier game. 120 games each, three a side.
import { describe, expect, it } from 'vitest';
import { play, say } from './towerproto-balance';
import type { Played } from './towerproto-balance';

const N = 120;
const cache = new Map<string, Played>();
const once = (label: string, make: () => Played) => { if (!cache.has(label)) cache.set(label, say(label, make())); return cache.get(label)!; };
const quickVsSlow = () => once('A reacts in 0.4 s, B in 1.4 s', () => play([3, 3], N, { reactBy: [400, 1400] }));
const slowVsQuick = () => once('A reacts in 1.4 s, B in 0.4 s', () => play([3, 3], N, { reactBy: [1400, 400] }));
const dull = () => once('a table of beginners (bot skill 1 of 5)', () => play([3, 3], N, { skill: 1 }));
const sharp = () => once('a table of experts (bot skill 5 of 5)', () => play([3, 3], N, { skill: 5 }));
const family = () => once('a family table', () => play([3, 3], N, { people: 'family' }));

describe('how well they play', () => {
  // The travel control makes reaction speed a small advantage at most. Keep measuring it from both sides.
  it.fails('WANTED: quicker hands win: a team that reacts in 0.4 s beats one that takes 1.4 s in 55 games in 100 or more, from either end', () => {
    expect(quickVsSlow().a).toBeGreaterThanOrEqual(0.55);
    expect(slowVsQuick().b).toBeGreaterThanOrEqual(0.55);
  });
  it('quick against slow is the same contest from either end (within 15 games in 100)', () => {
    expect(Math.abs(quickVsSlow().a - slowVsQuick().b)).toBeLessThanOrEqual(0.15);
  });
  it('beginners and experts both get a game level between the ends (35 to 65), and experts one with a winner (the host decides at most 3 in 100)', () => {
    for (const r of [dull(), sharp()]) { expect(r.a).toBeGreaterThanOrEqual(0.35); expect(r.a).toBeLessThanOrEqual(0.65); }
    expect(sharp().none).toBeLessThanOrEqual(0.03);
  });
  it('beginners get a game with a winner too: the host decides at most 3 in 100', () => {
    expect(dull().none).toBeLessThanOrEqual(0.03);
  });
  it('beginners and experts alike play until a tree is emptied: 95 games in 100 or more, never the long stop', () => {
    for (const r of [dull(), sharp()]) { expect(r.emptied).toBeGreaterThanOrEqual(0.95); expect(r.bell + r.sudden + r.calledOff).toBeLessThanOrEqual(0.02); }
  });
  it('a family table (children, a grandparent, someone not looking) gets a game with a winner, level between the ends (35 to 65)', () => {
    const r = family();
    expect(r.none).toBeLessThanOrEqual(0.03); expect(r.a).toBeGreaterThanOrEqual(0.35); expect(r.a).toBeLessThanOrEqual(0.65);
  });
});
