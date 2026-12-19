// Who is at the door (core/door.ts): new names waiting for the host to let them in. Always so once the night has
// started, and in the lobby too when Setup's "Ask me before anyone joins" is on. Nothing shows when nobody waits.
import { avatarOf } from '../core/avatars';
import { knocksOf } from '../core/door';
import { Icon } from '../ui/icons';
import { useHost } from './HostContext';

export function Door() {
  const { game, send, tv } = useHost();
  const waiting = knocksOf(game);
  if (tv || !waiting.length) return null;
  return (
    <div className="card door" data-testid="door" role="region" aria-label="Waiting to join">
      <div className="card-title"><Icon name="lock" /> At the door</div>
      <p className="door-why">{waiting.every(([, k]) => k.claims) ? 'A player is back on another phone or tablet and asks for their seat.' : game.phase === 'lobby' ? 'You chose to let each player in.' : 'The game has started, so new names wait for you.'} Only let in people you know.</p>
      <ul className="door-list">
        {waiting.map(([pid, k]) => (
          <li key={pid} data-testid={`knock-${pid}`}>
            <img className="door-av" src={`art/avatars/${avatarOf(k.name, k.avatar).id}.webp`} alt="" />
            <span className="door-name">{k.name}{k.claims && game.players?.[k.claims] && <small className="door-again" data-testid={`knock-again-${pid}`}> wants their seat back on another device</small>}</span>
            <button className="btn btn-primary" data-testid={`admit-${pid}`} onClick={() => send({ type: 'admin_admit', pid })}>Let in</button>
            <button className="btn btn-secondary" data-testid={`turn-away-${pid}`} onClick={() => send({ type: 'admin_turn_away', pid })}>Turn away</button>
          </li>
        ))}
      </ul>
    </div>
  );
}
