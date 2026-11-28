// React glue for the room connection: useRoom (the live view of a room and its client),
// useServerOffset (the room server's clock) and useServerNow (its time, ticking).
import { createContext, useContext, useEffect, useState, useSyncExternalStore } from 'react';
import type { ReactNode } from 'react';
import type { Game } from '../core/types';
import { secsLeft } from '../ui/clock';
import { RoomClient } from './client';
import type { Status } from './client';

export interface RoomLink { client: RoomClient; game: Game | null; status: Status; offset: number; fatal: string | null; critic: RoomClient['critic'] }

/** Connect to a room for as long as the component lives (token: host or phone; none = the TV). */
export function useRoom(room: string, token?: string): RoomLink {
  const [client] = useState(() => new RoomClient(room, token));
  useEffect(() => { client.start(); return () => client.stop(); }, [client]);
  const snap = useSyncExternalStore(
    (fn) => client.subscribe(fn),
    () => `${client.version}|${client.status}|${client.offset}|${client.fatal}|${JSON.stringify(client.critic)}`,
  );
  void snap;
  return { client, game: client.game, status: client.status, offset: client.offset, fatal: client.fatal, critic: client.critic };
}

const OffsetCtx = createContext(0);

export function OffsetProvider({ offset, children }: { offset: number; children: ReactNode }) {
  return <OffsetCtx.Provider value={offset}>{children}</OffsetCtx.Provider>;
}

/** Server time minus this device's time (ms): every screen agrees when a party-game phase ends. */
export function useServerOffset(): number {
  return useContext(OffsetCtx);
}

/** The room's time, re-rendered on every animation frame: for a small screen whose picture is drawn from
 *  the time itself (a belt and the few things riding it). Anything bigger moves outside React instead. */
export function useFrameNow(): number {
  const offset = useServerOffset();
  const [, tick] = useState(0);
  useEffect(() => {
    let raf = 0;
    const loop = () => { tick((n) => (n + 1) % 1_000_000); raf = requestAnimationFrame(loop); };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);
  return Date.now() + offset;
}

/** The room's time (this device's clock + the offset), re-rendered every `ms`: a screen's countdown.
 *  Read afresh on every render, so a render for any other reason has the time as it is then. */
export function useServerNow(ms = 250): number {
  const offset = useServerOffset();
  const [, tick] = useState(0);
  useEffect(() => { const id = setInterval(() => tick((n) => n + 1), ms); return () => clearInterval(id); }, [ms]);
  return Date.now() + offset;
}

/** Whole seconds until `endsAt` on the room's clock, ticking (a party game's phase, a vote, the wheel's stop).
 *  The second argument is the old offset: ignored, the room's own offset is read here. */
export function useSecondsLeft(endsAt: number | undefined, _offset?: number): number {
  return secsLeft(endsAt || 0, useServerNow(250));
}

/** A runtime mini-game's clock on a phone: the room's time, every `ms` (or every animation frame with 'frame'),
 *  but standing still while the game is paused or in its briefing (`pausedAt`). */
export function useArenaNow(av: { pausedAt?: number }, ms: number | 'frame' = 250): number {
  const offset = useServerOffset();
  const [, tick] = useState(0);
  useEffect(() => {
    if (ms === 'frame') {
      let raf = 0;
      const loop = () => { tick((n) => (n + 1) % 1_000_000); raf = requestAnimationFrame(loop); };
      raf = requestAnimationFrame(loop);
      return () => cancelAnimationFrame(raf);
    }
    const id = setInterval(() => tick((n) => n + 1), ms);
    return () => clearInterval(id);
  }, [ms]);
  return av.pausedAt ?? Date.now() + offset;
}
