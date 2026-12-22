import { describe, expect, it } from 'vitest';
import { changed, newestKey, takeNew } from './useHeard';

describe('takeNew', () => {
  it('returns only events past each group mark and the new marks', () => {
    const r = takeNew([[{ n: 1 }, { n: 2 }, { n: 3 }], [{ n: 5 }]], [2, 5]);
    expect(r.fresh.map(([e, i]) => [e.n, i])).toEqual([[3, 0]]);
    expect(r.heard).toEqual([3, 5]);
  });
  it('treats a missing mark as 0, and a list that has only emptied loses nothing', () => {
    expect(takeNew([[{ n: 1 }]], []).fresh).toHaveLength(1);
    const emptied = takeNew([[]], [9]);                                 // (old events dropped off the list)
    expect(emptied.fresh).toEqual([]);
    expect(takeNew([[{ n: 10 }]], emptied.heard).fresh.map(([e]) => e.n)).toEqual([10]);   // the next one is still heard, once
  });
  it('a new round counts from 1 again: its events are heard, each once (the second round of a series used to be silent)', () => {
    // round 1 ended with its seventh event; round 2 is a new fight
    let heard = takeNew([[{ n: 6 }, { n: 7 }]], [5]).heard;
    expect(heard).toEqual([7]);
    const between = takeNew([[]], heard);                               // the new round, nothing thrown yet
    expect(between.fresh).toEqual([]);
    heard = between.heard;
    const first = takeNew([[{ n: 1 }]], heard);
    expect(first.fresh.map(([e]) => e.n)).toEqual([1]);
    const more = takeNew([[{ n: 1 }, { n: 2 }, { n: 3 }]], first.heard);
    expect(more.fresh.map(([e]) => e.n)).toEqual([2, 3]);
    // and when the first punch lands in the very frame the round changes
    expect(takeNew([[{ n: 1 }, { n: 2 }]], [7]).fresh.map(([e]) => e.n)).toEqual([1, 2]);
  });
  it('a remounted stage that starts from the newest replays nothing', () => {
    const ev = [[{ n: 7 }, { n: 8 }]];
    expect(takeNew(ev, ev.map((g) => g.at(-1)!.n)).fresh).toEqual([]);
  });
});

describe('newestKey / changed', () => {
  it('keys the newest numbers', () => expect(newestKey([[{ n: 2 }], []])).toBe('2,0'));
  it('compares by key', () => {
    expect(changed('a', 'a')).toBe(false);
    expect(changed({ s: 1 }, { s: 2 }, (v) => String(v.s))).toBe(true);
  });
});
