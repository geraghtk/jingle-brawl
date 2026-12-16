// A classic exchange on the phone (core/classic.ts): it is my go, so I open a new gift or steal an open one; or I went
// first and the last swap is mine. Everyone else is told who is choosing, and whether their own gift is at risk.
import { frozen, stealable, stealsOf, styleOf, swappable } from '../core/classic';
import { nameOf } from '../core/names';
import type { Gift, Turn } from '../core/types';
import { Icon } from '../ui/icons';
import { usePlayer } from './PlayerContext';

/** One gift that can be taken: its name, who holds it, how often it has been stolen. */
function Take({ id, gift, verb, onPick }: { id: string; gift: Gift; verb: string; onPick: () => void }) {
  const { game, cfg } = usePlayer();
  const steals = stealsOf(gift);
  const left = cfg.stealLimit > 0 ? cfg.stealLimit - steals : null;
  return (
    <button type="button" className="cl-take" data-testid={`classic-take-${id}`} onClick={onPick}>
      <span className="cl-take-txt">
        <b>{gift.name}</b>
        <span>{nameOf(game, gift.ownerId)} has it{left === 1 ? '. One more steal and it is frozen.' : steals ? `. Stolen ${steals === 1 ? 'once' : `${steals} times`}.` : '.'}</span>
      </span>
      <span className="cl-take-go">{verb}</span>
    </button>
  );
}

export function ClassicChoice({ t }: { t: Turn }) {
  const { game, me, player, cfg, send } = usePlayer();
  const duels = styleOf(game) === 'classic_duels';
  const who = nameOf(game, t.activePlayerId);
  const robbed = (t.classic?.steals || 0) > 0;
  if (t.activePlayerId !== me) {
    const mine = player.giftId ? game.gifts?.[player.giftId] : undefined;
    const atRisk = !!mine && stealable(game, t.activePlayerId!, t).some(([id]) => id === player.giftId);
    return (
      <div className="card status-card active" id="status-card" data-testid="status-card">
        <div className="status-icon"><Icon name="gift" /></div>
        <div className="status-title">{robbed ? `${who} was robbed` : `${who} is up`}</div>
        <div className="status-desc">They open a new gift, or {duels ? 'duel somebody for theirs' : 'steal one already open'}.</div>
        {atRisk && <div className="help-box warning" data-testid="classic-at-risk"><div className="help-title">Yours is in reach</div><div className="help-content">{duels ? `If they pick "${mine!.name}", you duel them for it.` : `They can take "${mine!.name}".`}</div></div>}
        {mine && frozen(cfg, mine) && <div className="help-box"><div className="help-content">"{mine.name}" is frozen: nobody can take it now.</div></div>}
      </div>
    );
  }
  const targets = stealable(game, me, t);
  return (
    <div className="card status-card your-turn" id="status-card" data-testid="status-card">
      <div className="status-icon"><Icon name="gift" /></div>
      <div className="status-title" data-testid="classic-title">{robbed ? 'You were robbed. Your go.' : 'Your go'}</div>
      <div className="status-desc">Open a new gift{targets.length ? duels ? ', or duel somebody for theirs. Lose the duel and you open a new one anyway.' : ', or steal one already open.' : '.'}</div>
      <button className="btn btn-primary cl-open" data-testid="classic-open" onClick={() => send({ type: 'classic_open' })}><Icon name="gift" /> Open a new gift</button>
      {targets.length > 0 && <div className="cl-list">{targets.map(([id, g]) => <Take key={id} id={id} gift={g} verb={duels ? 'Duel for it' : 'Steal'} onPick={() => send({ type: 'classic_steal', giftId: id })} />)}</div>}
    </div>
  );
}

export function ClassicFinal({ t }: { t: Turn }) {
  const { game, me, player, send } = usePlayer();
  const duels = styleOf(game) === 'classic_duels';
  const who = nameOf(game, t.activePlayerId);
  if (t.activePlayerId !== me) {
    return (
      <div className="card status-card active" id="status-card" data-testid="status-card">
        <div className="status-icon"><Icon name="swap" /></div>
        <div className="status-title">The last swap</div>
        <div className="status-desc">{who} went first, so they may swap with anyone before the game ends{duels ? ', if they win the duel' : ''}.</div>
      </div>
    );
  }
  const mine = player.giftId ? game.gifts?.[player.giftId]?.name : undefined;
  return (
    <div className="card status-card your-turn" id="status-card" data-testid="status-card">
      <div className="status-icon"><Icon name="swap" /></div>
      <div className="status-title" data-testid="classic-title">The last swap is yours</div>
      <div className="status-desc">You went first. Keep {mine ? `"${mine}"` : 'your gift'}, or swap it for another{duels ? ': you duel its holder for the swap' : ''}.</div>
      <button className="btn btn-primary cl-open" data-testid="classic-keep" onClick={() => send({ type: 'classic_keep' })}>Keep mine</button>
      <div className="cl-list">{swappable(game, me).map(([id, g]) => <Take key={id} id={id} gift={g} verb={duels ? 'Duel for it' : 'Swap'} onPick={() => send({ type: 'classic_swap', giftId: id })} />)}</div>
    </div>
  );
}
