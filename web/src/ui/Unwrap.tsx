// A gift entered beforehand is unwrapped on every screen (core/pledge.ts: the turn's `unwrapping` step): the
// wrapped box bobs while the room waits, then the paper is off and the gift's name and photo land. The same on the
// shared screen and the phones, timed by the room's clock so every screen opens it together. Nobody
// types anything: bidding opens by itself when it has played.
import { isClassic } from '../core/classic';
import { useEffect, useRef } from 'react';
import { UNWRAP_REVEAL_MS } from '../core/pledge';
import type { Game, Turn } from '../core/types';
import { Avatar } from './avatar';
import { GiftBox } from './GiftBox';
import { Confetti } from './motion';
import { hear } from './sfx';
import './motion.css';
import './unwrap.css';

/** A gift's own picture (its giver took it), when it has one. Drawn as an image, never as markup. */
export function GiftPhoto({ game, giftId, className = '' }: { game: Game; giftId?: string | null; className?: string }) {
  const src = giftId ? game.giftPhotos?.[giftId] : undefined;
  if (!src || !src.startsWith('data:image/jpeg;base64,')) return null;
  return <img className={`gift-photo${className ? ` ${className}` : ''}`} src={src} alt="" draggable={false} data-testid="gift-photo" />;
}

export function Unwrap({ game, t, now, where }: { game: Game; t: Turn; now: number; where: 'tv' | 'phone' }) {
  const open = now >= (t.unwrapAt || 0) + UNWRAP_REVEAL_MS;
  const opener = t.openerId ? game.players?.[t.openerId] : undefined;
  const who = opener?.name || 'Someone';
  const gift = t.unwrap;
  const photo = gift?.photo && gift.photo.startsWith('data:image/jpeg;base64,') ? gift.photo : undefined;
  // the shared screen says it out loud, once, as the paper comes off
  const rung = useRef(false);
  useEffect(() => {
    if (!open || rung.current) return;
    rung.current = true;
    if (where === 'tv') hear('party.unwrap');
  }, [open, where]);
  return (
    <div className={`unw unw-${where}${open ? ' open' : ''}`} role="status" data-testid="unwrap" data-open={open ? 'yes' : 'no'}>
      <div className="unw-who mo-down">
        <Avatar name={who} avatar={opener?.avatar} size={where === 'tv' ? 72 : 44} />
        <span className="unw-who-line" data-testid="unwrap-who">{open ? `${who} unwrapped` : `${who} is unwrapping a gift…`}</span>
      </div>
      {!open ? (
        <div className="unw-box mo-bob" aria-label="A wrapped gift"><GiftBox color="var(--accent2)" hidden /></div>
      ) : (
        <div className="unw-gift" key="open">
          <Confetti n={where === 'phone' ? 36 : 80} seed={(t.unwrapAt || 1) % 997} />
          {photo && <img className="gift-photo unw-photo mo-pop" src={photo} alt="" draggable={false} data-testid="gift-photo" />}
          <div className="unw-name f6-disp mo-slam" data-testid="unwrap-gift">{gift?.name || 'A gift'}</div>
          {gift?.about && <div className="unw-about mo-up" data-testid="unwrap-about">{gift.about}</div>}
          <div className="unw-next mo-fade">{isClassic(game) ? `It is ${who}'s, for now` : 'The bidding opens in a moment'}</div>
        </div>
      )}
    </div>
  );
}
