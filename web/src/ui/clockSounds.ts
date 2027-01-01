// The sounds of a game that runs on phases and clocks (Whack-an-Elf, Sketch-Off, AI Art Critic): the last seconds of
// a clock counted down, the start, time's up, and the result. Shared screen only. Pure in `clockCue`; the hook plays it.
import { useEffect, useRef } from 'react';
import { hear } from './sfx';
import type { MomentId } from './sfx';

export interface Beat { phase: string; secs: number }
export interface ClockSounds {
  /** The sound as a phase begins (absent: that phase begins in silence). */
  enter: Record<string, MomentId>;
  /** How many of a phase's last seconds are counted down. */
  count: Record<string, number>;
}
export interface Cue { id: MomentId; pitch: number }

export const WHACK_SOUNDS: ClockSounds = { enter: { playing: 'game.go', results: 'game.end' }, count: { intro: 3, playing: 5 } };
export const SKETCH_SOUNDS: ClockSounds = { enter: { playing: 'game.go', voting: 'game.end', results: 'game.win' }, count: { intro: 3, playing: 5, voting: 5 } };
export const DRAWOFF_SOUNDS: ClockSounds = { enter: { drawing: 'game.go', judging: 'game.end', results: 'game.win' }, count: { prompt_reveal: 3, drawing: 5 } };

/** On paper the bell is for pens down; the critic then starts in silence. */
export const PAPER_SOUNDS: ClockSounds = { enter: { drawing: 'game.go', photo: 'game.end', results: 'game.win' }, count: DRAWOFF_SOUNDS.count };

const unannounced = (s: ClockSounds): ClockSounds => { const { results: _win, ...enter } = s.enter; return { ...s, enter }; };
const DRAWOFF_VOICED = unannounced(DRAWOFF_SOUNDS), PAPER_VOICED = unannounced(PAPER_SOUNDS);
/** AI Art Critic's sounds. `voiced`: the critic is about to speak, so the result comes up without a fanfare over it. */
export const drawOffSounds = (paper: boolean, voiced: boolean): ClockSounds => (voiced ? (paper ? PAPER_VOICED : DRAWOFF_VOICED) : paper ? PAPER_SOUNDS : DRAWOFF_SOUNDS);

/** What to play as a game goes from `was` to `now` (null: nothing). */
export function clockCue(was: Beat, now: Beat, s: ClockSounds): Cue | null {
  if (was.phase !== now.phase) return s.enter[now.phase] ? { id: s.enter[now.phase], pitch: 1 } : null;
  if (now.secs !== was.secs && now.secs >= 1 && now.secs <= (s.count[now.phase] ?? 0)) return { id: 'party.countdown', pitch: now.secs === 1 ? 1.5 : 1 };
  return null;
}

/** Play them. A screen opened in the middle of a game does not sound what has already happened. */
export function useClockSounds(phase: string, secs: number, on: boolean, sounds: ClockSounds): void {
  const heard = useRef<Beat>({ phase, secs });
  useEffect(() => {
    const was = heard.current;
    heard.current = { phase, secs };
    if (!on || !phase) return;
    const cue = was.phase ? clockCue(was, { phase, secs }, sounds) : null;
    if (cue) hear(cue.id, cue.pitch);
  }, [phase, secs, on, sounds]);
}
