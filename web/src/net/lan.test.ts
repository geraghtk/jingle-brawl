// The links the console hands out for the shared screen: one per home on a call, and one for a screen seen through it.
import { describe, expect, it } from 'vitest';
import { bigJoin, sharedScreenUrl, typedJoinAddress } from './lan';

describe('the shared screen links', () => {
  it('opens a room, large for a video call when asked', () => {
    expect(sharedScreenUrl('https://yuleduel.example', 'ABCD')).toBe('https://yuleduel.example/tv.html?room=ABCD');
    const call = sharedScreenUrl('https://yuleduel.example', 'ABCD', true);
    expect(call).toBe('https://yuleduel.example/tv.html?room=ABCD&big=1');
    expect(bigJoin(new URL(call).search)).toBe(true);
    expect(bigJoin('?room=ABCD')).toBe(false);
    expect(bigJoin('?room=ABCD&big=0')).toBe(false);
  });

  it('gives the short address a guest types', () => {
    expect(typedJoinAddress('https://yuleduel.example')).toBe('yuleduel.example/join');
    expect(typedJoinAddress('http://192.168.1.20:8787')).toBe('192.168.1.20:8787/join');
  });
});
