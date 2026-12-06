// Balance of what players choose and how well they play: no way of spending coins is simply the best, quicker
// hands win, and a sharper table has a livelier game. 120 games each, three a side.
import { describe, expect, it } from 'vitest';
import { play, say } from './towerproto-balance';
import type { Played } from './towerproto-balance';

const N = 120;
const cache = new Map<string, Played>();
const once = (label: string, make: () => Played) => { if (!cache.has(label)) cache.set(label, say(label, make())); return cache.get(label)!; };
const toysVsLevels = () => once('A only buys toys, B only levels up', () => play([3, 3], N, { lean: ['send', 'level'] }));
const levelsVsToys = () => once('A only levels up, B only buys toys', () => play([3, 3], N, { lean: ['level', 'send'] }));
const mixedVsToys = () => once('A does both, B only buys toys', () => play([3, 3], N, { lean: [undefined, 'send'] }));
const mixedVsLevels = () => once('A does both, B only levels up', () => play([3, 3], N, { lean: [undefined, 'level'] }));
const quickVsSlow = () => once('A reacts in 0.4 s, B in 1.4 s', () => play([3, 3], N, { reactBy: [400, 1400] }));
const slowVsQuick = () => once('A reacts in 1.4 s, B in 0.4 s', () => play([3, 3], N, { reactBy: [1400, 400] }));
const dull = () => once('a table of beginners (bot skill 1 of 5)', () => play([3, 3], N, { skill: 1 }));
const sharp = () => once('a table of experts (bot skill 5 of 5)', () => play([3, 3], N, { skill: 5 }));
const family = () => once('a family table', () => play([3, 3], N, { people: 'family' }));

describe('how the coins are spent', () => {
  it('whichever end it plays from, a way of spending does as well: only-toys against only-levels is the same contest turned round (within 15 games in 100)', () => {
    expect(Math.abs(toysVsLevels().a - levelsVsToys().b)).toBeLessThanOrEqual(0.15);
  });
  it('doing both beats only buying toys: 55 games in 100 or more', () => {
    expect(mixedVsToys().a).toBeGreaterThanOrEqual(0.55);
  });
  // Wanted, not so yet: today a team that only levels up beats one that also buys toys two times in three, so the
  // coins spent on toys are coins wasted. When this starts to pass (vitest then fails it), make it a plain test.
  it.fails('WANTED: doing both is never the worse plan: it wins 45 games in 100 or more against a team that only levels up', () => {
    expect(mixedVsLevels().a).toBeGreaterThanOrEqual(0.45);
  });
  it('a team that never levels up cannot hold its tree: against one that only levels up, its own tree is the one emptied', () => {
    const r = toysVsLevels();
    expect(r.presents[0]).toBeLessThan(r.presents[1]);
  });
  // Wanted, not so yet: buying toys should be a real choice. Today a team that only buys toys loses three times in
  // four to one that only levels up. When this starts to pass (vitest then fails it), make it a plain test.
  it.fails('WANTED: only buying toys is a plan, not a mistake: it wins 35 games in 100 or more against only levelling up', () => {
    expect((toysVsLevels().a + levelsVsToys().b) / 2).toBeGreaterThanOrEqual(0.35);
  });
});

describe('how well they play', () => {
  // Wanted, not so yet: today the QUICKER team loses about two games in three. Pressing sooner means hopping,
  // switching and buying toys sooner, and each of those costs a team something. Whether that is the simulated hand
  // being foolish or the game punishing a keen player is to be found out; either way it should not stand.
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
  // Wanted, not so yet: a table of beginners leaves 4 games in 100 to the host (nearly nine in ten go to sudden death).
  it.fails('WANTED: beginners get a game with a winner too: the host decides at most 3 in 100', () => {
    expect(dull().none).toBeLessThanOrEqual(0.03);
  });
  it('a sharper table has a livelier game: more trees are emptied, and fewer presents are left, than at a table of beginners', () => {
    expect(sharp().emptied).toBeGreaterThan(dull().emptied);
    expect(sharp().presents[0] + sharp().presents[1]).toBeLessThan(dull().presents[0] + dull().presents[1]);
  });
  it('a family table (children, a grandparent, someone not looking) gets a game with a winner, level between the ends (35 to 65)', () => {
    const r = family();
    expect(r.none).toBeLessThanOrEqual(0.03); expect(r.a).toBeGreaterThanOrEqual(0.35); expect(r.a).toBeLessThanOrEqual(0.65);
  });
  // Wanted, not so yet: at a table of beginners nearly nine games in ten are level at the bell and go to sudden
  // death: nobody gets a toy through. A first game should be settled by play more often than by the next present.
  it.fails('WANTED: beginners settle it before sudden death in half their games or more', () => {
    expect(dull().sudden + dull().calledOff).toBeLessThanOrEqual(0.5);
  });
});
