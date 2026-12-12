// Plays the party's moments on a screen (ui/partySound.ts says which and why), and the soft tap of a button press.
// Mounted once on the shared screen and once on each phone; the console mounts only the tap.
import { useEffect, useRef } from 'react';
import { useServerNow } from '../net/hooks';
import type { Game } from '../core/types';
import { partySounds, tapsOn, throttle } from './partySound';
import type { Listener, Seen, Tappable } from './partySound';
import { hear } from './sfx';
import type { MomentId } from './sfx';

/** Each change of the room (and each tick of its clock, for the calls closing on time): play what changed. */
export function usePartySound(game: Game, who: Listener): void {
  const now = useServerNow(500);
  const was = useRef<Seen | null>(null);
  const heard = useRef<Partial<Record<MomentId, number>>>({});
  const timers = useRef<number[]>([]);
  const me = who.kind === 'phone' ? who.me : '';
  useEffect(() => {
    const cur = { game, now };
    const cues = throttle(partySounds(was.current, cur, who), heard.current, Date.now());
    was.current = cur;
    for (const c of cues) {
      if (c.delay) timers.current.push(window.setTimeout(() => hear(c.id, c.pitch ?? 1), c.delay));
      else hear(c.id, c.pitch ?? 1);
    }
  }, [game, now, who.kind, me]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => () => { for (const id of timers.current) clearTimeout(id); }, []);
}

/** How loud a tap is: under everything else. */
export const TAP_LEVEL = 0.35;

/** One listener on the page for every button press: the console's `party.hostTap`, a phone's `party.phoneTap`. */
export function useTapSound(id: 'party.hostTap' | 'party.phoneTap'): void {
  useEffect(() => {
    const onClick = (e: MouseEvent) => { if (tapsOn(e.target as Tappable | null)) hear(id, 1, TAP_LEVEL); };
    document.addEventListener('click', onClick, true);
    return () => document.removeEventListener('click', onClick, true);
  }, [id]);
}
