// The console's bonus rounds (core/bonus.ts): what the game is aiming to last and where it stands, the length to
// change at any time (or switch the rounds off), and a round on demand.
import { useState } from 'react';
import { autoMinutes, bonusGame, bonusGames, bonusOutlook, inBonus, lengthOf, LENGTH_CHOICES, targetMinutes } from '../core/bonus';
import { duelAppInfo } from '../core/duelgame';
import { wrappedGifts } from '../core/rules';
import { useServerNow } from '../net/hooks';
import { Glyphs } from '../ui/icons';
import { useHost } from './HostContext';

const mins = (ms: number) => Math.max(0, Math.round(ms / 60_000));

export function BonusCard() {
  const { game, send } = useHost();
  const now = useServerNow(5000);
  const [pick, setPick] = useState('');
  if (!bonusGame(game) || game.phase !== 'main') return null;
  const length = lengthOf(game);
  const games = bonusGames(game);
  const out = bonusOutlook(game, now);
  const target = targetMinutes(game);
  const on = inBonus(game), queued = !!game.bonus?.queued, left = wrappedGifts(game);
  const players = Object.keys(game.players || {}).length;
  const value = length === 'auto' ? '-1' : length === 'off' ? '0' : String(length);
  const choices: [string, string][] = [['-1', `Automatic (about ${autoMinutes(players)} minutes)`], ...LENGTH_CHOICES.map((m): [string, string] => [String(m), m === 60 ? 'About an hour' : `About ${m} minutes`]),
    ...(typeof length === 'number' && !(LENGTH_CHOICES as readonly number[]).includes(length) ? [[String(length), `About ${length} minutes`] as [string, string]] : []), ['0', "Don't add games"]];
  return (
    <div className="card" id="bonus-card" data-testid="bonus-card">
      <div className="card-title"><Glyphs>⭐ Bonus rounds</Glyphs></div>
      <p className="bonus-line" data-testid="bonus-outlook">
        {!out ? 'The room adds a game for Party points when the gifts are going fast.'
          : target == null ? `${mins(out.elapsed)} minutes played. No bonus rounds: the game ends when the gifts do.`
          : `${mins(out.elapsed)} minutes played. On pace to finish at about ${mins(out.projected)}; aiming for ${target}.`}
      </p>
      <label className="label" htmlFor="bonus-length">Game length</label>
      <select id="bonus-length" className="select" data-testid="bonus-length" value={value} onChange={(e) => send({ type: 'bonus_length', minutes: parseInt(e.target.value) })}>
        {choices.map(([v, t]) => <option key={v} value={v}>{t}</option>)}
      </select>
      {on ? (
        <button className="btn btn-secondary" data-testid="bonus-cancel" onClick={() => send({ type: 'bonus_cancel' })}>Stop this bonus round (no points)</button>
      ) : queued ? (
        <p className="bonus-line" data-testid="bonus-queued">A bonus round starts when this turn is over.</p>
      ) : games.length && left > 0 ? (
        <div className="bonus-now">
          <select className="select" aria-label="Which game" data-testid="bonus-game" value={pick} onChange={(e) => setPick(e.target.value)}>
            <option value="">Any game</option>
            {games.map((a) => <option key={a} value={a}>{duelAppInfo(a)?.label ?? a}</option>)}
          </select>
          <button className="btn btn-gold" data-testid="bonus-now" onClick={() => send({ type: 'bonus_now', ...(pick ? { gameId: pick } : {}) })}>Play a bonus round now</button>
        </div>
      ) : (
        <p className="bonus-line">{left > 0 ? 'None of the ticked games can be a bonus round: it takes a game the whole table plays.' : 'Every gift is open: no more bonus rounds.'}</p>
      )}
    </div>
  );
}
