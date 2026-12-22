// "Play each new event once": a stage remembers the newest event number it has handled, so a re-render or a
// remounted stage never replays old ones. The sound tables stay in the games.
import { useEffect, useRef } from 'react';

/** Events newer than what was heard, per group (a group is one team's list), and the new high-water marks. */
export function takeNew<E extends { n: number }>(groups: readonly (readonly E[])[], was: readonly number[]): { fresh: [E, number][]; heard: number[] } {
  const fresh: [E, number][] = [];
  // A group whose newest number is below what was heard has started counting again (a new round of a series
  // begins a new fight, numbered from 1): what was heard belongs to the round before, so nothing of this one has been.
  // Without this the second round was silent until its events passed the first round's count.
  const mark = groups.map((g, i) => ((g.at(-1)?.n ?? 0) < (was[i] ?? 0) ? 0 : was[i] ?? 0));
  groups.forEach((g, i) => { for (const e of g) if (e.n > mark[i]) fresh.push([e, i]); });
  return { fresh, heard: groups.map((g, i) => Math.max(g.at(-1)?.n ?? 0, mark[i])) };
}

export interface NewEventsOpts<E> {
  /** Sound only where this is true (the TV): events are still marked heard when it is not. */
  on: boolean;
  onEach: (e: E, group: number) => void;
}
// (There was an `onFirst`, a sound on the stage's first render: but a stage is mounted under the
// instructions, so that is not the start. The start sound is ui/startSound.ts.)

/** Each group's newest event number, as a stable string for effect deps. */
export const newestKey = (groups: readonly (readonly { n: number }[])[]): string => groups.map((g) => g.at(-1)?.n ?? 0).join(',');

export function useNewEvents<E extends { n: number }>(groups: readonly (readonly E[])[], opts: NewEventsOpts<E>): void {
  const heard = useRef(groups.map((g) => g.at(-1)?.n ?? 0));
  useEffect(() => {
    const { fresh, heard: n } = takeNew(groups, heard.current);
    heard.current = n;
    if (!opts.on) return;
    for (const [e, i] of fresh) opts.onEach(e, i);
  }, [newestKey(groups), opts.on]); // eslint-disable-line react-hooks/exhaustive-deps
}

/** True when a stage value changed (compared by `keyOf`); the first render never counts. */
export function changed<T>(was: T, now: T, keyOf: (v: T) => string = String): boolean {
  return keyOf(was) !== keyOf(now);
}

/** Calls `onChange(was, now)` when `value` changes, on the TV only; always remembers the latest. */
export function useStageSound<T>(value: T, on: boolean, onChange: (was: T, now: T) => void, keyOf: (v: T) => string = String): void {
  const was = useRef(value);
  const key = keyOf(value);
  useEffect(() => {
    const prev = was.current;
    was.current = value;
    if (on && changed(prev, value, keyOf)) onChange(prev, value);
  }, [key, on]); // eslint-disable-line react-hooks/exhaustive-deps
}
