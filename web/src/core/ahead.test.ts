// A game made ahead of its party (core/ahead.ts): the day, within limits, and how long the game is kept for it.
import { describe, expect, it } from 'vitest';
import { AHEAD_MAX_MS, dayWords, heldPlayOn, keptForItsDay, KEEP_PAST_DAY_MS, waitingFor, withHeldDay } from './ahead';
import { config, sanitizeSettings } from './settings';

const DAY = 24 * 60 * 60 * 1000, NOW = Date.UTC(2026, 11, 10, 12);

describe('the day of a game made ahead', () => {
  it('is taken from today up to thirty days on; anything else is a game made to play now', () => {
    expect(heldPlayOn(NOW + 5 * DAY, NOW)).toBe(NOW + 5 * DAY);
    expect(heldPlayOn(NOW, NOW)).toBe(NOW);
    expect(heldPlayOn(NOW + AHEAD_MAX_MS + DAY, NOW)).toBeUndefined();
    expect(heldPlayOn(NOW - 3 * DAY, NOW)).toBeUndefined();
    expect(heldPlayOn('soon', NOW)).toBeUndefined();
    expect(withHeldDay({ playOn: NOW + 99 * DAY, maxBid: 3 }, NOW)).toEqual({ maxBid: 3 });
    expect(sanitizeSettings({ playOn: NOW + DAY })).toEqual({ playOn: NOW + DAY });
    expect(sanitizeSettings({ playOn: 'tomorrow' })).toEqual({});
    expect(config({}).playOn).toBeNull();
  });
  it('a game waits for its day only until it is started', () => {
    expect(waitingFor({ phase: 'lobby', settings: { playOn: NOW + DAY } })).toBe(NOW + DAY);
    expect(waitingFor({ phase: 'main', settings: { playOn: NOW + DAY } })).toBeNull();
    expect(waitingFor({ phase: 'lobby', settings: {} })).toBeNull();
  });
  it('it is kept through its day and three days more, never played; a game with no day is not kept for one', () => {
    const g = { phase: 'lobby' as const, settings: { playOn: NOW + 5 * DAY } };
    expect(keptForItsDay(g, NOW + 4 * DAY)).toBe(true);
    expect(keptForItsDay(g, NOW + 5 * DAY + DAY + KEEP_PAST_DAY_MS - 1)).toBe(true);
    expect(keptForItsDay(g, NOW + 5 * DAY + DAY + KEEP_PAST_DAY_MS + 1)).toBe(false);
    expect(keptForItsDay({ phase: 'lobby', settings: {} }, NOW)).toBe(false);
    expect(keptForItsDay({ ...g, phase: 'ended' }, NOW)).toBe(false);
  });
  it('says the day in words', () => {
    expect(dayWords(Date.UTC(2026, 11, 20, 12), 'en-GB')).toBe('Sunday 20 December');
  });
});
