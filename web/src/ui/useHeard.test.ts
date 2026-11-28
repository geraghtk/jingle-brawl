import { describe, expect, it } from 'vitest';
import { changed, newestKey, takeNew } from './useHeard';

describe('takeNew', () => {
  it('returns only events past each group mark and the new marks', () => {
    const r = takeNew([[{ n: 1 }, { n: 2 }, { n: 3 }], [{ n: 5 }]], [2, 5]);
    expect(r.fresh.map(([e, i]) => [e.n, i])).toEqual([[3, 0]]);
    expect(r.heard).toEqual([3, 5]);
  });
  it('never lowers a mark and treats a missing mark as 0', () => {
    expect(takeNew([[{ n: 1 }], []], [4]).heard).toEqual([4, 0]);
    expect(takeNew([[{ n: 1 }]], []).fresh).toHaveLength(1);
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
