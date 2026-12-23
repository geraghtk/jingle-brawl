// A bonus round (core/bonus.ts) says so, loudly, on the shared screen and every phone: first the words across the whole
// screen for a moment, then a gold band over the game's instructions.
import { useState } from 'react';
import { createPortal } from 'react-dom';
import type { Game } from '../core/types';
import { useServerNow } from '../net/hooks';
import { BONUS_FACTS } from './notes';
import { bonusCheek } from './quips/pick';
import './motion.css';
import './arena.css';

/** How long the words have the screen, from the round's start by the room's clock (the instructions are under them:
 *  nobody waits, and a tap puts them away). */
export const BONUS_SPLASH_MS = 4000;
export const bonusSplashUp = (game: Game, now: number) => {
  const began = game.currentTurn?.bonus ? game.bonus?.beganAt : null;
  return began != null && now < began + BONUS_SPLASH_MS;
};

export function BonusSplash({ game, where }: { game: Game; where: 'tv' | 'phone' }) {
  const now = useServerNow(200);
  const [away, setAway] = useState<number | null>(null);
  if (!bonusSplashUp(game, now) || away === game.bonus!.beganAt) return null;
  // (on the page itself: a game's stage on the shared screen is a layer over the picture this is drawn from)
  return createPortal(
    <div className={`bonus-splash bonus-${where}`} role="status" data-testid="bonus-splash" onClick={() => setAway(game.bonus!.beganAt!)}>
      <b className="bonus-word mo-slam"><span>Bonus</span><span>round!</span></b>
      <p className="bonus-cheek mo-up">{bonusCheek(game)}</p>
      <p className="bonus-facts mo-up">{BONUS_FACTS}</p>
    </div>, document.body);
}

export function BonusBand({ where }: { where: 'tv' | 'phone' }) {
  return (
    <div className={`bonus-band bonus-${where} mo-down`} data-testid="bonus-band">
      <b>Bonus round!</b><span>{BONUS_FACTS}</span>
    </div>
  );
}
