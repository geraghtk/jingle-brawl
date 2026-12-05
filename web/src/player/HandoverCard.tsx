// In one room, a gift that changed hands has to cross the table: each person in the move is told here what to hand
// over and what to collect. The card stays until they tap Done (or a newer hand-over replaces it); nothing waits on it.
import { useEffect, useState } from 'react';
import { handoverOf, myHandover } from '../core/handover';
import { Icon } from '../ui/icons';
import { buzz } from '../ui/sound';
import { ASK_BUZZ } from './AskBar';
import { usePlayer } from './PlayerContext';

/** The hand-over this device's owner has dealt with. Kept for this visit only (nothing is stored on the device):
 *  after a reload the card comes back until it is tapped again. */
let dealtWith: string | null = null;

export function HandoverCard() {
  const { game, me, room } = usePlayer();
  const h = handoverOf(game);
  const lines = game.phase === 'lobby' ? [] : myHandover(game, me);
  const id = h && lines.length ? `${room}|${h.at}` : null;
  const [done, setDone] = useState<string | null>(dealtWith);
  const showing = id != null && done !== id;
  useEffect(() => { if (showing) buzz(ASK_BUZZ); }, [showing, id]);
  if (!showing) return null;
  return (
    <div key={id} className="card handover-card mo-slam" role="status" data-testid="handover-card">
      <div className="handover-card-head f6-disp"><Icon name="gift" /> Gifts on the move</div>
      <ul className="handover-card-lines">
        {lines.map((l, i) => <li key={i}>{l}</li>)}
      </ul>
      <button type="button" className="handover-done" data-testid="handover-done" onClick={() => { dealtWith = id; setDone(id); }}>Done</button>
    </div>
  );
}
