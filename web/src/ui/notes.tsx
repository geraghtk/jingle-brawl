// Rule blurbs generated from the game's settings and the duel at hand — never hard-coded,
// because the printed rules differ from many house settings.
import type { ReactNode } from 'react';
import { reprisalAllowed } from '../core/rules';
import { callWorth } from '../core/scoring';
import type { Config } from '../core/settings';
import type { Turn } from '../core/types';

export function dividendNote(cfg: Config, asDefender: boolean): ReactNode {
  const rule = cfg.loserDividendRule;
  const pays = rule === 'everyone' || (rule === 'defenders' && asDefender);
  return pays
    ? <>Get <strong>+{cfg.loserDividend} chip</strong> (Loser's Dividend)</>
    : <>No Loser's Dividend{rule === 'defenders' ? ' for attackers' : ''}</>;
}

export function taxNote(cfg: Config): string {
  if (cfg.taxThreshold >= 99 || cfg.maxWinnerPayout >= 99) return 'No Santa Tax this game';
  return `Santa Tax: pots of ${cfg.taxThreshold}+ pay the winner at most ${cfg.maxWinnerPayout} (rest → Bank)`;
}

export const reprisalNote = (cfg: Config, turn: Turn) => (reprisalAllowed(cfg, turn) ? ' + Reprisal chance!' : '');

/** What a spectator is told the loser of THIS duel gets. */
export function spectatorLoserNote(cfg: Config, turn: Turn): ReactNode {
  const noDividend = turn.isYieldDuel || turn.isMisfitDuel || turn.isTiebreak || cfg.loserDividendRule === 'nobody';
  const dividend = noDividend ? 'no dividend'
    : cfg.loserDividendRule === 'defenders' ? <><strong>+{cfg.loserDividend} chip</strong> if they were defending</>
    : <strong>+{cfg.loserDividend} chip</strong>;
  return <>Loser gets {dividend}{reprisalAllowed(cfg, turn) ? <> and a <strong>Reprisal</strong> chance</> : null}.</>;
}

/** What a right call adds, in words: "half a point", or "a quarter of a point" at a big table (core/scoring.ts `callWorth`). */
export const callWorthWords = (players: number): string => (callWorth(players) === 0.5 ? 'half a point' : 'a quarter of a point');

/** What a vote on someone else's duel is worth. */
export function voteStakeNote(cfg: Config, chips: number, betsOpen = true, players = 0): string {
  // bets are a house setting, and even then only open on some duels (enough spectators, none of them playing)
  if (!cfg.spectatorBets || !betsOpen) return `A correct call adds ${callWorthWords(players)} to your Party Score 🏅`;
  if (chips < 1) return 'No chips to bet, but your vote still counts for your Party Score 🏅';
  return 'With bets open, your call stakes 1 chip into the pool: the winner\'s backers share it, up to 3 back for 1. Correct calls also add to your Party Score 🏅';
}

/** A gift's name in a sentence: "the Fuzzy socks", but "A hand-knitted jumper" keeps the article it came with. */
export { theGift } from '../core/stakes';

/** What a bonus round is played for (core/bonus.ts). */
export const BONUS_FACTS = 'Party points only. No gift at stake.';
