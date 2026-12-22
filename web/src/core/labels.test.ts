import { describe, expect, it } from 'vitest';
import { confirmBidLabel } from './labels';

describe("the phone's bid button", () => {
  it('says what pressing it will send: nothing picked, a pass, a bid', () => {
    expect(confirmBidLabel(null)).toBe('Pick a bid, or Pass');
    expect(confirmBidLabel(0)).toBe('Confirm: pass');
    expect(confirmBidLabel(3)).toBe('Confirm: bid 3');
  });
});
