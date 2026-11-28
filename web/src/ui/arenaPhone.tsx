// Small mechanics the phones' mini-game cards share (the frame itself is arenaPhone.css): what the game says
// when a team wins, the "Us N : M" bar, a line that goes away by itself, a buzz when a number changes, a press
// that stays quiet when the room says no.
import { useEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { buzz } from './sound';

export type TeamKind = 'win' | 'lose' | 'level';

/** How a finished team game went for my team: its kind, the words, and the `game-over` classes for the word line. */
export function teamOutcome(winner: string | null | undefined, myTeam: string | null | undefined, level = 'Dead level: the host decides.'): { kind: TeamKind; text: string; cls: string } {
  const kind: TeamKind = winner ? (winner === myTeam ? 'win' : 'lose') : 'level';
  return { kind, text: kind === 'win' ? 'Your team won!' : kind === 'lose' ? 'The other team won.' : level, cls: `game-over ${kind}` };
}

/** "Us 3 : 2" in the top bar's middle: my number in my colour first, theirs after, `children` (a "of 8") last. */
export function UsThem({ className, label, testid, ours, theirs, oursColor, theirsColor, oursTestId, children }: {
  className?: string; label: string; testid?: string;
  ours: ReactNode; theirs: ReactNode; oursColor: string; theirsColor: string; oursTestId?: string; children?: ReactNode;
}) {
  return (
    <span className={`ap-mid${className ? ` ${className}` : ''}`} aria-label={label} data-testid={testid}>
      Us <b data-testid={oursTestId} style={{ color: oursColor }}>{ours}</b> : <b style={{ color: theirsColor }}>{theirs}</b>{children}
    </span>
  );
}

/** A line the phone says for a moment (`ms`), then drops. `say()` again starts the moment over. */
export function useSaid<T = string>(ms = 1400): [T | null, (v: T) => void] {
  const [said, set] = useState<{ v: T } | null>(null);
  useEffect(() => { if (!said) return; const t = setTimeout(() => set(null), ms); return () => clearTimeout(t); }, [said, ms]);
  return [said ? said.v : null, (v: T) => set({ v })];
}

/** Run `fn(next, prev)` when a watched value changes (never on the first render). `deps` default to the value itself;
 *  `fn` is the latest one each time. */
export function useOnChange<T>(value: T, fn: (next: T, prev: T) => void, deps: unknown[] = [value]) {
  const was = useRef(value);
  const latest = useRef(fn);
  latest.current = fn;
  useEffect(() => {
    const prev = was.current;
    was.current = value;
    if (!Object.is(prev, value)) latest.current(value, prev);
  }, deps); // eslint-disable-line react-hooks/exhaustive-deps
}

/** `fn(next, prev)` when a number falls (a robot's health, a workshop's). */
export function useOnDrop(value: number, fn: (next: number, prev: number) => void) {
  useOnChange(value, (n, p) => { if (n < p) fn(n, p); });
}

type Send = (intent: { type: 'arena'; action: unknown }, opts?: { quiet?: boolean }) => Promise<boolean>;

/** Send a game action. Quiet by default: a press the room refuses ("Not yet", a pad between rounds) just doesn't
 *  happen. `buzzMs` is a small tick under the thumb first; `onRefused` says "Not now" some other way. */
export async function arenaPress(send: Send, action: unknown, o: { quiet?: boolean; buzzMs?: number; onRefused?: () => void } = {}): Promise<boolean> {
  if (o.buzzMs) buzz(o.buzzMs);
  const ok = await send({ type: 'arena', action }, o.quiet === false ? undefined : { quiet: true });
  if (!ok) o.onRefused?.();
  return !!ok;
}
