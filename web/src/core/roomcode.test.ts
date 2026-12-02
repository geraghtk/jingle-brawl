import { describe, expect, it } from 'vitest';
import { cleanCode, CODE_CHARS, CODE_LEN, isCode, newCode } from './roomcode';

describe('room codes', () => {
  it('are six characters from an alphabet with no look-alikes', () => {
    expect(CODE_LEN).toBe(6);
    expect(CODE_CHARS).toHaveLength(32);
    for (const ch of '01IO') expect(CODE_CHARS).not.toContain(ch);
    let n = 0;
    const code = newCode((max) => (n += 7) % max);
    expect(code).toMatch(/^[A-HJ-NP-Z2-9]{6}$/);
    expect(new Set(code).size).toBeGreaterThan(1);
  });
  it('are tidied as typed: letters and digits, capitals, no longer than a code', () => {
    expect(cleanCode(' ab-c 2 3 4xyz')).toBe('ABC234');
    expect(isCode('abc234')).toBe(true);
    expect(isCode('ABC23')).toBe(false);
    expect(isCode('ABC2345')).toBe(false);
  });
});
