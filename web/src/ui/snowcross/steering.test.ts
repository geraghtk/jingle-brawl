// A rider's phone starts on the slider: it works on any phone, with nothing to switch on. Tilt is a choice.
import { describe, expect, it } from 'vitest';
import { setWantsSlider, steersByTilt, wantsSlider } from './Wardrobe';

describe('how a phone steers', () => {
  it('starts on the slider, and stays on it until the rider picks tilt', () => {
    expect(wantsSlider()).toBe(true);
    expect(steersByTilt()).toBe(false);
    setWantsSlider(false);
    expect(wantsSlider()).toBe(false);
    setWantsSlider(true);
  });
});
