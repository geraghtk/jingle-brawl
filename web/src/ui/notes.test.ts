// What the call hint says a right call is worth: the same as core/scoring.ts `callWorth` pays.
import { describe, expect, it } from 'vitest';
import { config } from '../core/settings';
import { callWorthWords, voteStakeNote } from './notes';

describe('the call hint', () => {
  it('says half a point, and a quarter at a table of 13 or more', () => {
    expect(callWorthWords(6)).toBe('half a point');
    expect(callWorthWords(12)).toBe('half a point');
    expect(callWorthWords(13)).toBe('a quarter of a point');
    expect(voteStakeNote(config(undefined), 5, true, 6)).toBe('A correct call adds half a point to your Party Score 🏅');
    expect(voteStakeNote(config(undefined), 5, true, 14)).toContain('a quarter of a point');
    expect(voteStakeNote(config(undefined), 5, true, 6)).not.toMatch(/adds 1\b/);
  });
});
