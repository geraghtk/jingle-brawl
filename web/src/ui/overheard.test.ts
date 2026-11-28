import { describe, expect, it } from 'vitest';
import { OVERHEARD_LINES } from './quips/mascotPools';
import { overheardFor } from './overheard';

describe('overheardFor', () => {
  it('is the same line for the same room and the same point in the night (every screen agrees)', () => {
    expect(overheardFor('ABCD', 7)).toBe(overheardFor('ABCD', 7));
  });
  it('a night hears every line of the pool before any repeats', () => {
    const heard = Array.from({ length: OVERHEARD_LINES.length }, (_, i) => overheardFor('ABCD', OVERHEARD_LINES.length - i));
    expect(new Set(heard).size).toBe(OVERHEARD_LINES.length);
  });
  it('another room hears them in another order', () => {
    const order = (room: string) => Array.from({ length: 8 }, (_, i) => overheardFor(room, 8 - i)).join('|');
    expect(order('ABCD')).not.toBe(order('WXYZ'));
  });
});
