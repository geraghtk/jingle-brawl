import { describe, expect, it } from 'vitest';
import { clockCue, DRAWOFF_SOUNDS, drawOffSounds, SKETCH_SOUNDS, WHACK_SOUNDS } from './clockSounds';
import type { Beat, ClockSounds } from './clockSounds';

/** Every sound of a game played through: each phase with its seconds counted down to nothing. */
function through(phases: [string, number][], s: ClockSounds): string[] {
  const out: string[] = [];
  let was: Beat = { phase: phases[0][0], secs: phases[0][1] };
  for (const [phase, from] of phases) for (let secs = from; secs >= 0; secs--) {
    const cue = clockCue(was, { phase, secs }, s);
    if (cue) out.push(cue.pitch === 1 ? cue.id : `${cue.id}!`);
    was = { phase, secs };
  }
  return out;
}
const tick = (n: number) => [...Array(n - 1).fill('party.countdown'), 'party.countdown!'];

describe('a game on phases and clocks is heard', () => {
  it('Sketch-Off: counted in, the start, time up, the vote counted down, the winner', () => {
    expect(through([['intro', 8], ['playing', 45], ['voting', 20], ['results', 10]], SKETCH_SOUNDS))
      .toEqual([...tick(3), 'game.go', ...tick(5), 'game.end', ...tick(5), 'game.win']);
  });
  it('AI Art Critic: the same, and quiet while the critic thinks', () => {
    expect(through([['consent', 0], ['prompt_reveal', 5], ['drawing', 60], ['judging', 0], ['results', 20]], DRAWOFF_SOUNDS))
      .toEqual([...tick(3), 'game.go', ...tick(5), 'game.end', 'game.win']);
  });
  it('AI Art Critic with a voice: no fanfare over the critic, on the phones or on paper; with a player reading, there is one', () => {
    const phone: [string, number][] = [['drawing', 9], ['judging', 0], ['results', 20]], paper: [string, number][] = [['drawing', 9], ['photo', 0], ['judging', 0], ['results', 20]];
    expect(through(phone, drawOffSounds(false, true)).at(-1)).toBe('game.end');
    expect(through(paper, drawOffSounds(true, true)).at(-1)).toBe('game.end');
    expect(through(phone, drawOffSounds(false, false)).at(-1)).toBe('game.win');
    expect(through(paper, drawOffSounds(true, false)).at(-1)).toBe('game.win');
  });
  it('Whack-an-Elf: as it was', () => {
    expect(through([['intro', 8], ['playing', 20], ['results', 8]], WHACK_SOUNDS)).toEqual([...tick(3), 'game.go', ...tick(5), 'game.end']);
  });
  it('the same second drawn again is not counted twice', () => {
    expect(clockCue({ phase: 'playing', secs: 3 }, { phase: 'playing', secs: 3 }, SKETCH_SOUNDS)).toBeNull();
  });
});
