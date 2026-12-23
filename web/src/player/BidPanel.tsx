// Sealed bid on the opened gift (main game) or the Misfit (endgame auction).
import { GiftPhoto } from '../ui/Unwrap';
import { useEffect, useState } from 'react';
import { bidProgress, giftOnTable } from '../core/turn';
import { avatarColor } from '../ui/avatar';
import { minCost } from '../core/settings';
import { GiftBox, NaughtyLine } from '../ui/GiftBox';
import { dividendNote, taxNote } from '../ui/notes';
import { usePlayer } from './PlayerContext';
import { buzz } from '../ui/sound';
import { ASK_BUZZ } from './AskBar';
import { Glyphs, Icon } from '../ui/icons';
import { screenLine } from '../ui/quips/pick';
import { confirmBidLabel } from '../core/labels';

export function BidPanel() {
  const { game, me, player, cfg, send } = usePlayer();
  const t = game.currentTurn!;
  const endgame = t.phase === 'endgame_bidding';
  const locked = t.bids?.[me];
  const [editing, setEditing] = useState(false);
  useEffect(() => { if (!locked) buzz(ASK_BUZZ); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  // (the bidding has opened on this device: one buzz, and the title pops in)
  const max = Math.min(player.chips, cfg.maxBid);
  // nothing is picked until the player picks it: an amount, or Pass. (Pass used to look chosen from the start, and a
  // tap on it looked like the end of the matter: people did not see there was a button still to press.)
  const [bid, setBid] = useState<number | null>(locked?.amount ?? null);
  const picked = bid != null;
  const amount = Math.min(bid ?? 0, max);
  const sealed = !!locked && !editing;
  // picked, and not yet sent: the button says what it will send, and asks to be pressed
  const toConfirm = picked && !sealed;

  const gift = giftOnTable(game, t);
  const giftName = gift.name;
  const progress = bidProgress(game, t);
  const sitter = progress.sitter;
  const bidsIn = progress.sealed.length, eligible = progress.bidders.length;

  const seal = async () => {
    if (await send({ type: 'bid', amount })) setEditing(false);
  };

  return (
    <div className="card bid-panel" id="bid-panel" data-testid="bid-panel">
      <div className="bid-kicker f6-cap">Sealed bid</div>
      <div className={`bid-title f6-disp${locked ? '' : ' mo-pop'}`} data-testid="bid-title">{screenLine('bidTitle', game)}</div>
      <div className="gift-being-bid">
        {t.giftId && game.giftPhotos?.[t.giftId] ? <GiftPhoto game={game} giftId={t.giftId} /> : <GiftBox mini hidden id="bid-gift-tile" color={avatarColor(giftName)} />}
        <div className="gift-lines">
          <div className="name" id="bid-gift-name">{giftName}</div>
          <div className="opener-info" id="bid-opener-info">
            {endgame ? <strong><Icon name="bid" /> Misfit Auction!</strong> : <>Opened by <strong>{(sitter && game.players?.[sitter]?.name) || 'Player'}</strong></>}
          </div>
          {!endgame && <div className="naughty-line" id="bid-naughty-chip" data-testid="bid-naughty"><NaughtyLine level={gift.naughty} cost={minCost(cfg, gift.naughty)} /></div>}
        </div>
      </div>

      <div className="bid-slider-container">
        <span className={`fz-sticker allin-sticker${max > 0 && amount === max ? '' : ' hidden'}`} id="allin-sticker">ALL-IN!</span>
        <div className="bid-amount-display">
          <div className="f6-cap">Your bid</div>
          <div className="amount f6-disp fz-riso f6-num" id="bid-amount-display">{amount}</div>
          <div className="label" id="bid-of-label">{max > 0 ? `of ${max} chips` : 'chips'}</div>
        </div>
        <input type="range" className="bid-slider" id="bid-slider" min={0} max={max} value={amount} disabled={sealed}
          onChange={(e) => setBid(parseInt(e.target.value))} />
        <div className="bid-quick-buttons" id="bid-quick-buttons">
          {Array.from({ length: max + 1 }, (_, i) => (
            <button key={i} data-testid={`bid-${i}`} className={picked && amount === i ? 'selected' : ''} disabled={sealed} onClick={() => setBid(i)}>
              {i === 0 ? 'Pass' : i}
            </button>
          ))}
        </div>
      </div>

      <button className={`btn btn-primary seal-btn${toConfirm ? ' mo-ask' : ''}`} id="submit-bid-btn" data-testid="seal-bid" disabled={sealed || !picked} onClick={seal}>
        <Glyphs>{sealed ? '✅ Bid Submitted' : confirmBidLabel(picked ? amount : null)}</Glyphs>
      </button>
      {!sealed && <div className={`bid-unsent${toConfirm ? ' on' : ''}`} data-testid="bid-unsent" role="status">{toConfirm ? 'Not sent yet. Press Confirm.' : ''}</div>}

      {sealed && (
        <div className="bid-status submitted" id="bid-status">
          <div className="sealed-state">
            <div className="sealed-title f6-disp">{locked!.amount > 0 ? <>Locked at <span style={{ color: 'var(--accent)' }}>{locked!.amount}</span>.</> : 'Passed.'}</div>
            <div className="sealed-disc"><span className="sealed-emoji"><Icon name="envelope" /></span><span className="fz-sticker mint sealed-sticker">SEALED</span></div>
            <div className="sealed-flinch f6-disp" data-testid="sealed-flinch">{screenLine(locked!.amount > 0 ? 'bidLocked' : 'bidPassed', game, me)}</div>
            <div className="sealed-sub" data-testid="sealed-sub">{screenLine('bidLockedSub', game, me)}</div>
            <div className="final-stats" style={{ width: '100%', marginTop: 12 }}>
              <div className="fstat"><div className="fstat-v f6-disp f6-num" id="sealed-bids-in">{bidsIn}/{eligible}</div><div className="fstat-k">bids in</div></div>
              <div className="fstat"><div className="fstat-v f6-disp f6-num">{Math.max(0, player.chips - locked!.amount)} <span className="f6-coin" /></div><div className="fstat-k">chips left</div></div>
            </div>
            <button className="btn btn-secondary" data-testid="change-bid" onClick={() => { setBid(locked!.amount); setEditing(true); }} style={{ marginTop: '0.75rem', fontSize: '0.85rem' }}><Icon name="swap" /> Change Bid</button>
          </div>
        </div>
      )}

      <details className="howto bid-help" id="bid-help-text">
        <summary>{endgame ? 'How the Misfit auction works' : 'What your bid means'}</summary>
        {endgame ? (
          <dl className="howto-list">
            <dt>Who bids</dt><dd>Everyone, even players who already have a gift.</dd>
            <dt>Top bid</dt><dd>Duels {(sitter && game.players?.[sitter]?.name) || 'the active player'} for this Misfit.</dd>
            <dt>Win</dt><dd>You take the Misfit. If you had a gift, they may get it.</dd>
          </dl>
        ) : (
          <dl className="howto-list">
            <dt>Pass</dt><dd>Sit this gift out.</dd>
            <dt>Top bid</dt><dd>You duel the opener for it.</dd>
            <dt>Win</dt><dd>The gift is yours, and you take the pot.</dd>
            <dt>Santa Tax</dt><dd>{taxNote(cfg).replace(/^Santa Tax: /, '')}</dd>
            <dt>Lose</dt><dd>{dividendNote(cfg, false)}.</dd>
          </dl>
        )}
      </details>
    </div>
  );
}
