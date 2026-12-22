// I lost a duel while holding a gift of my own, and I am owed the winner's old one: I choose which to keep. The other
// goes to the Misfit pile. Left alone until the time is up, I keep my own (core/duel.ts keepChoice).
import { useServerNow } from '../net/hooks';
import { secsLeft } from '../ui/clock';
import { Icon } from '../ui/icons';
import { usePlayer } from './PlayerContext';

export function KeepCard() {
  const { game, send } = usePlayer();
  const now = useServerNow(500);
  const k = game.currentTurn?.keep;
  if (!k) return null;
  const gift = (id: string) => game.gifts?.[id]?.name || 'A gift';
  const from = game.players?.[k.from]?.name || 'The winner';
  return (
    <div className="card action-card keep-card" id="action-card" data-testid="keep-card">
      <div className="card-title"><Icon name="gift" /> Your choice</div>
      <div id="action-title" style={{ fontSize: '1.15rem', fontWeight: 700, marginBottom: '0.5rem' }}>Which gift do you keep?</div>
      <div id="action-desc" style={{ color: 'var(--text-secondary)', fontSize: '0.95rem' }}>
        You lost the duel, so <strong>{from}</strong>'s old gift is yours if you want it. Whichever one you turn down goes to the Misfit pile.
      </div>
      <div className="action-options keep-options" id="action-options">
        <button className="btn btn-primary" data-testid="keep-own" onClick={() => send({ type: 'keep_gift', take: false })}>
          <span className="keep-k">Keep my own</span><b>{gift(k.own)}</b>
        </button>
        <button className="btn btn-gold" data-testid="keep-theirs" onClick={() => send({ type: 'keep_gift', take: true })}>
          <span className="keep-k">Take {from}'s old gift</span><b>{gift(k.theirs)}</b>
        </button>
      </div>
      <div className="keep-clock" role="status" data-testid="keep-clock">If you do not choose, you keep your own in {secsLeft(k.endsAt, now)}s.</div>
    </div>
  );
}
