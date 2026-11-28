// A strip across the top while this screen has lost the room (Wi-Fi hop, a phone waking up). Presses
// made meanwhile are kept and go through once it is back. Shown only after a moment, so a quick
// reconnect doesn't flicker.
import { useEffect, useState } from 'react';
import type { Status } from '../net/client';
import { quip } from './quips/pick';
import { SCREEN_LINES } from './quips/screenPools';
import './connection.css';

export const BANNER_AFTER_MS = 1500;

export function ConnectionBanner({ status, loaded }: { status: Status; loaded: boolean }) {
  const [show, setShow] = useState(false);
  // one line per disconnection: the count moves on when the room is back (the strip is down then), never while it is up
  const [drops, setDrops] = useState(0);
  const [seed] = useState(() => `${Date.now()}|${Math.random()}`);
  useEffect(() => {
    if (status === 'open') { setShow(false); setDrops((n) => n + 1); return; }
    const t = setTimeout(() => setShow(true), BANNER_AFTER_MS);
    return () => clearTimeout(t);
  }, [status]);
  if (!show) return null;
  return (
    <div className="conn-banner" role="status" data-testid="reconnecting">
      <span className="conn-dot" aria-hidden="true" />
      {loaded ? quip(SCREEN_LINES.reconnecting, seed, drops) : 'Connecting to the game...'}
    </div>
  );
}
