// Gifts on the move: after a duel is settled (or a Misfit is claimed) the shared screen and the console say which
// gifts change hands, for as long as it takes to pass them across the table. The room does not wait for it.
import { HANDOVER_SHOW_MS, giftsInRoom, handoverLines, handoverOf, misfitLine } from '../core/handover';
import { useServerNow } from '../net/hooks';
import { Icon } from '../ui/icons';
import { useHost } from './HostContext';

export function HandoverStrip() {
  const { game, tv } = useHost();
  const now = useServerNow();
  const h = handoverOf(game);
  if (!h || game.phase === 'lobby' || now - h.at >= HANDOVER_SHOW_MS || now < h.at) return null;
  const lines = handoverLines(game);
  const why = misfitLine(game);   // a gift went to the Misfit pile: it will find a home later
  return (
    <div key={h.at} className={`handover-strip mo-up${tv ? ' tv' : ''}`} role="status" data-testid="handover-strip">
      <span className="handover-head"><Icon name="gift" /> {giftsInRoom(game) ? 'Gifts on the move' : 'Gifts change hands'}</span>
      <ul className="handover-lines">
        {lines.map((l, i) => <li key={i}>{l}</li>)}
        {why && <li className="handover-why" data-testid="handover-why">{why}</li>}
      </ul>
    </div>
  );
}
