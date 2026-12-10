// Tilt steering: degrees to a steer level with give between levels, and which way is "left" however the phone is held.
import { describe, expect, it } from 'vitest';
import { rollOf, TILT_AT, TILT_GIVE, tiltLevel, TILT_WHY } from './tilt';

describe('tilt steering', () => {
  it('a lean is a level: straight, carve, carve harder, oversteer, the same both ways', () => {
    expect(tiltLevel(0)).toBe(0);
    expect(tiltLevel(TILT_AT[0] - 1)).toBe(0);
    expect(tiltLevel(TILT_AT[0] + TILT_GIVE + 1)).toBe(1);
    expect(tiltLevel(TILT_AT[1] + TILT_GIVE + 1, 1)).toBe(2);
    expect(tiltLevel(60, 2)).toBe(3);
    expect(tiltLevel(-(TILT_AT[1] + TILT_GIVE + 1), -1)).toBe(-2);
    expect(tiltLevel(-60, -2)).toBe(-3);
  });

  it('a hand that shakes on a line does not flicker between two levels', () => {
    const line = TILT_AT[1];
    let level = 1; const seen: number[] = [];
    for (const d of [line - 1, line + 1, line - 1, line + 1, line - 0.5, line + 1.5]) { level = tiltLevel(d, level); seen.push(level); }
    expect(new Set(seen).size).toBe(1);
    // clearly past the line it changes, and clearly back it changes back
    expect(tiltLevel(line + TILT_GIVE + 0.1, 1)).toBe(2);
    expect(tiltLevel(line - TILT_GIVE - 0.1, 2)).toBe(1);
    // from one side straight to the other: no level is kept from the wrong side
    expect(tiltLevel(-(TILT_AT[0] + TILT_GIVE + 1), 3)).toBe(-1);
  });

  it('left and right are the screen\'s, whichever way up the phone is held', () => {
    const e = { beta: 30, gamma: 10 };
    expect(rollOf(e, 0)).toBe(10);
    expect(rollOf(e, 90)).toBe(30);
    expect(rollOf(e, 270)).toBe(-30);
    expect(rollOf(e, 180)).toBe(-10);
    expect(rollOf({ beta: null, gamma: 4 }, 0)).toBeNull();
  });

  it('every reason for no tilt says it is the slider, in words a player can read', () => {
    for (const [why, line] of Object.entries(TILT_WHY)) if (why) expect(line).toMatch(/slider\.$/);
  });
});
