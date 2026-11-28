// "Play each new event once": a stage remembers the newest event number it has handled, so a re-render or a
// remounted stage never replays old ones. The sound tables stay in the games.
import { useEffect, useRef } from 'react';

/** Events newer than what was heard, per group (a group is one team's list), and the new high-water marks. */
export function takeNew<E extends { n: number }>(groups: readonly (readonly E[])[], was: readonly number[]): { fresh: [E, number][]; heard: number[] } {
  const fresh: [E, number][] = [];
  groups.forEach((g, i) => { for (const e of g) if (e.n > (was[i] ?? 0)) fresh.push([e, i]); });
  return { fresh, heard: groups.map((g, i) => Math.max(g.at(-1)?.n ?? 0, was[i] ?? 0)) };
}

export interface NewEventsOpts<E> {
  /** Sound only where this is true (the TV): events are still marked heard when it is not. */
  on: boolean;
  onEach: (e: E, group: number) => void;
  /** Runs instead of playing events on the stage's first render (Mecha and Towers: the start sound). Omit to treat the first render like any other. */
  onFirst?: () => void;
}

/** Each group's newest event number, as a stable string for effect deps. */
export const newestKey = (groups: readonly (readonly { n: number }[])[]): string => groups.map((g) => g.at(-1)?.n ?? 0).join(',');

export function useNewEvents<E extends { n: number }>(groups: readonly (readonly E[])[], opts: NewEventsOpts<E>): void {
  const heard = useRef({ n: groups.map((g) => g.at(-1)?.n ?? 0), primed: false });
  useEffect(() => {
    const was = heard.current;
    const { fresh, heard: n } = takeNew(groups, was.n);
    heard.current = { n, primed: true };
    if (!opts.on) return;
    if (opts.onFirst && !was.primed) { opts.onFirst(); return; }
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
