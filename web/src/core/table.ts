// The table as people meet it: what each person (a player, or the host) can do right now, and
// doing it. Each offer is a button on that person's own screen (the phone, or the host's
// console), offered only when the app shows it enabled; perform() builds the same plan the
// button's click does. Simulated guests (sim/table.ts) and the live-app driver
// (agents/live.js) both act through these, so they press exactly what a person could.
//
// Some offers carry what the person did with their hands, filled in by whoever plays them:
//   whack   {score, final}   their Whack-an-Elf score so far (final: time's up)
//   sketch  {drawing}        their Sketch-Off / Draw Off drawing (an image data URL)
//   draw    {giftName, seed} the gift being opened; the seed lets the console name who is drawn first
import { finishUnwrap, giftsAhead, pledgeGift } from './pledge';
import { arenaOver } from './tiegame';
import * as A from './actions';
import { hideOnInvite, setGames } from './invite';
import { bonusGame, cancelBonus, inBonus, queueBonus, setBonusLength } from './bonus';
import { classicKeep, classicOpen, classicSteal, classicSwap, stealable, swappable } from './classic';
import * as D from './duel';
import { endIntro } from './standings';
import { endFilm, filmUp, mayPlayFilm, playFilm } from './film';
import * as DO from './drawoff';
import { readReview } from './criticVoice';
import { setCritic } from './criticSetup';
import type { CriticSetup } from './criticSetup';
import type { DrawOff } from './drawoff';
import { chooseDuelGame, duelAppWinner, duelGameStep, duelOptions, duelPicker, SPIN_MS, spinDuelGame, startDuelApp } from './duelgame';
import { arenaAct, arenaCountdown, arenaFill, arenaForReal, arenaOf, arenaOffers, arenaPause, arenaReady, arenaResume, arenaStop, canAct, fillOpen } from './minigames/runtime';
import { openCup, playCup } from './minigames/cup';
import { endLab, inLab, startLab, practiceSeats } from './minigames/lab';
import { addBot, removeBots, setBotSkill } from './bots';
import { canStart } from './botplay';
import { duelReady, mayReady } from './duelready';
import type { MatchMode } from './minigames/contracts';
import { GAMES } from './party';
import type { PartyGame } from './party';
import { advanceParty, reportWhack, sketchLive, submitSketch, voteSketch, partyReady } from './partyflow';
import { rng as seeded } from './rng';
import type { Rng } from './rng';
import { gambitTargets, rankedBids, reprisalTargets, stealTargets, topTiedBidders } from './rules';
import { betweenTurns, sitterOf } from './turn';
import { config, minCost } from './settings';
import { refuse } from './tx';
import type { Game, Plan, PlayerId } from './types';
import { closeVoting, voteStatus } from './voting';

export const HOST = 'host';
export type Who = PlayerId | typeof HOST;

export type Offer =
  // a phone
  | { type: 'bid'; amount: number }
  | { type: 'keep' }
  | { type: 'gambit'; giftId: string }
  | { type: 'fight' }
  | { type: 'yield' }
  | { type: 'pick_duel'; index: number; name: string }
  | { type: 'spin' }
  | { type: 'call_duel'; pick: PlayerId }
  | { type: 'reprisal'; giftId: string }
  | { type: 'skip_reprisal' }
  | { type: 'keep_gift'; take: boolean }   // after a lost duel: keep my own gift, or take the winner's old one (the other goes to the Misfit pile)
  | { type: 'path'; path: 'steal' | 'auction' }
  | { type: 'steal'; giftId: string }
  | { type: 'cancel_steal' }
  // a classic exchange (core/classic.ts): the one drawn or robbed opens a new gift or steals an open one; the first player's last swap
  | { type: 'classic_open' }
  | { type: 'classic_steal'; giftId: string }
  | { type: 'classic_keep' }
  | { type: 'classic_swap'; giftId: string }
  | { type: 'nobids_defender'; playerId: PlayerId }
  | { type: 'duel_ready' }
  | { type: 'pledge_gift'; name: string; photo?: string; about?: string }   // the lobby, gifts entered beforehand: what this player is giving
  | { type: 'skip_unwrap' }                                  // the host: on to the bids without waiting the unwrap out
  | { type: 'name_gift'; name?: string }   // the person drawn says what they unwrapped (or the host for them)   // a duelist is ready: the duel starts when both are (duelready.ts)
  | { type: 'party_ready' }   // a party game's rules are up: this player is ready
  | { type: 'whack'; score?: number; final?: boolean }
  | { type: 'sketch'; drawing?: string }
  | { type: 'drawoff_consent'; ok: boolean }   // AI Art Critic: may this duellist's drawing go to the critic's company?
  | { type: 'sketch_live'; drawing?: string }   // a snapshot of the pad so far, for the big screen (not in offers(): only a real pad sends it)
  | { type: 'vote_sketch'; pick: PlayerId }
  | { type: 'arena'; action: unknown; aid?: string; v?: number }   // a runtime mini-game's action (the game checks it)
  // the host's console
  | { type: 'start' }
  | { type: 'draw'; giftName?: string; seed?: number }
  | { type: 'reveal' }
  | { type: 'skip_bidding' }
  | { type: 'start_duel' }
  | { type: 'start_yield_duel' }
  | { type: 'host_spin' }
  | { type: 'close_voting' }
  | { type: 'start_duel_app' }
  | { type: 'duel_winner'; id: PlayerId }
  | { type: 'skip_party' }
  | { type: 'endgame' }
  | { type: 'reveal_auction' }
  | { type: 'skip_auction' }
  | { type: 'complete_drawoff' }
  | { type: 'intro_done' }        // the host: the opening word has been read, draw the first name
  | { type: 'film_play' } | { type: 'film_skip' }   // the host: the how-to-play film on the shared screen (core/film.ts): play it (lobby), or on with the game
  | { type: 'drawoff_again' }     // the host: the critic could not judge, send it the same drawings again
  | { type: 'drawoff_pick' }      // the host: leave the critic, I pick the winner
  | { type: 'review_voice'; on: boolean }   // the host: read the critic's review out again, or stop
  | { type: 'drawoff_go' }        // the host: start the Draw Off without waiting for a duellist's answer
  | { type: 'arena_pause' } | { type: 'arena_resume' } | { type: 'arena_cancel' } | { type: 'arena_no_contest' }
  | { type: 'arena_ready' }      // a player has read the instructions: ready to start
  | { type: 'arena_fill'; bot: boolean }   // the short team's captain: a bot to make up the numbers, or play one short
  | { type: 'arena_start_now' }  // the host: start the countdown without waiting for the rest
  | { type: 'arena_continue' }   // a finished mini-game's ending is on screen: on to the duel now, without waiting it out
  | { type: 'arena_skip_practice' }   // the host: enough practice, start the real game now
  | { type: 'cup_open' } | { type: 'cup_play'; index: number; lineup?: string[] }
  | { type: 'practice_start'; gameId: string }
  | ({ type: 'critic_setup' } & CriticSetup)   // AI Art Critic's judge and voice, from the console
  | { type: 'lab_start'; gameId: string; players: PlayerId[]; mode?: string; duelists?: PlayerId[]; draw?: 'phone' | 'paper' } | { type: 'lab_end' } | { type: 'lab_add_bot' } | { type: 'lab_remove_bots' }   // the Game Lab (lobby)
  // bonus rounds (core/bonus.ts): the host changes what the game aims to last (minutes; 0 off, -1 automatic), asks for a round, or stops one
  | { type: 'bonus_length'; minutes: number } | { type: 'bonus_now'; gameId?: string } | { type: 'bonus_cancel' }
  // the games before the start (core/invite.ts): the host sets the game list, or takes a game off the invitation
  | { type: 'set_games'; apps: string[]; room: string[] } | { type: 'invite_hide'; game: string; off: boolean }
  | { type: 'bot_skill'; level: number }   // the host: how well the bots play (core/bots.ts)
  | { type: 'auction_duel' }
  | { type: 'end' };

export const affordable = (game: Game, pid: PlayerId, targets: [string, { naughtyLevel?: number }][]) => {
  const cfg = config(game.settings);
  const chips = game.players?.[pid]?.chips || 0;
  return targets.filter(([, g]) => minCost(cfg, g.naughtyLevel || 0) <= chips).map(([id]) => id);
};

/** The wheel is still turning on every screen (results stay hidden until it stops). */
const spinning = (game: Game, now: number) => {
  const at = game.currentTurn?.wheel?.spunAt;
  return typeof at === 'number' && now < at + SPIN_MS;
};

/** Everything `who` could press right now. */
export function offers(game: Game, who: Who, now: number): Offer[] {
  return who === HOST ? hostOffers(game, now) : phoneOffers(game, who, now);
}

function phoneOffers(game: Game, me: PlayerId, now: number): Offer[] {
  const t = game.currentTurn;
  const p = game.players?.[me];
  if (p && game.phase === 'lobby' && !t && giftsAhead(game)) return [{ type: 'pledge_gift', name: '' }];
  if (!p || !t) return [];
  if (mayReady(game, me)) return [{ type: 'duel_ready' }];   // (a duel waits for its duelists: nothing else to press)
  const cfg = config(game.settings);
  const out: Offer[] = [];
  switch (t.phase) {
    case 'naming': return t.openerId === me ? [{ type: 'name_gift' }] : [];
    case 'bidding': case 'endgame_bidding': {
      if (me === sitterOf(t) || t.bids?.[me]) return [];
      const max = Math.min(p.chips, cfg.maxBid);
      for (let i = 0; i <= max; i++) out.push({ type: 'bid', amount: i });
      return out;
    }
    case 'reveal': {
      if (t.openerId !== me) return [];
      const bids = rankedBids(t);
      if (bids.length === 0) {
        out.push({ type: 'keep' });
        for (const id of affordable(game, me, gambitTargets(game, t.giftId, me))) out.push({ type: 'gambit', giftId: id });
        return out;
      }
      if (bids.length === 1) return [];  // the host starts the duel
      return [{ type: 'fight' }, { type: 'yield' }];
    }
    case 'yield_choice':
      return t.openerId === me ? [{ type: 'fight' }, { type: 'yield' }] : [];
    case 'duel': {
      const step = duelGameStep(game);
      if (step === 'picker') {
        if (duelPicker(game) !== me) return [];
        duelOptions(game).forEach((o, i) => out.push({ type: 'pick_duel', index: i, name: o.name }));
        out.push({ type: 'spin' });
        return out;
      }
      if (step || spinning(game, now) || t.isTiebreak) return [];
      if (me === t.challengerId || me === t.defenderId || t.duelVotes?.[me]) return [];
      if (!voteStatus(game, now).accepting || duelAppWinner(t)) return [];
      return [{ type: 'call_duel', pick: t.challengerId! }, { type: 'call_duel', pick: t.defenderId! }];
    }
    case 'keep_choice': return t.keep?.pid === me ? [{ type: 'keep_gift', take: false }, { type: 'keep_gift', take: true }] : [];
    case 'reprisal': {
      if (t.reprisalPlayerId !== me) return [];
      for (const id of affordable(game, me, reprisalTargets(game, t.excludedGiftId, me))) out.push({ type: 'reprisal', giftId: id });
      out.push({ type: 'skip_reprisal' });
      return out;
    }
    case 'classic_choice': return t.activePlayerId === me ? classicChoice(game) : [];
    case 'classic_final': return t.activePlayerId === me ? classicFinal(game) : [];
    case 'endgame_choice':
      if (t.activePlayerId !== me) return [];
      if (stealTargets(game, me).length) out.push({ type: 'path', path: 'steal' });
      out.push({ type: 'path', path: 'auction' });
      return out;
    case 'endgame_steal_select':
      if (t.activePlayerId !== me) return [];
      for (const id of affordable(game, me, stealTargets(game, me))) out.push({ type: 'steal', giftId: id });
      out.push({ type: 'cancel_steal' });
      return out;
    case 'endgame_nobids':
      if (t.activePlayerId !== me) return [];
      return Object.keys(game.players || {}).filter((id) => id !== me).map((id) => ({ type: 'nobids_defender', playerId: id }));
    case 'minigame_party': {
      const mg = game.minigame as PartyGame | undefined;
      if (!mg || !(mg.type in GAMES) || !mg.participants?.includes(me)) return [];
      if (mg.phase === 'intro') return mg.awaiting && !mg.ready?.[me] ? [{ type: 'party_ready' }] : [];
      if (mg.phase === 'playing' && mg.type === 'whack_elf' && !mg.scores?.[me]?.final && now < mg.phaseEndsAt) return [{ type: 'whack' }];
      if (mg.phase === 'playing' && mg.type === 'sketch_off' && !mg.submissions?.[me]) return [{ type: 'sketch' }];
      if (mg.phase === 'voting' && !mg.votes?.[me]) {
        return Object.keys(mg.submissions || {}).filter((id) => id !== me).map((id) => ({ type: 'vote_sketch', pick: id }));
      }
      return [];
    }
    case 'minigame_draw_off': {
      const mg = game.minigame as DrawOff | undefined;
      if (mg?.type !== 'draw_off' || !mg.participants.includes(me)) return [];
      // asked first (the critic is another company's), and no pad until they have said yes
      if (DO.mayConsent(mg, me)) return [{ type: 'drawoff_consent', ok: true }, { type: 'drawoff_consent', ok: false }];
      // the review is up until somebody has read it: either duellist (or the host) moves the duel on
      if (mg.phase === 'results' && mg.winners?.length) return t.lab ? [] : [{ type: 'complete_drawoff' }];
      return DO.mayHandIn(mg) && !mg.submissions?.[me] && DO.mayBeJudged(mg, me) ? [{ type: 'sketch' }] : [];
    }
    case 'minigame_arena': {
      const a = arenaOf(game);
      if (a?.lifecycle === 'briefing') {
        // the short team's captain may send the bot away, or have it back, until the count starts
        const swap: Offer[] = fillOpen(a) && a.fill!.captainId === me ? [{ type: 'arena_fill', bot: a.fill!.choice !== 'bot' }] : [];
        return [...swap, ...(a.participants.includes(me) && !a.briefing?.ready?.[me] ? [{ type: 'arena_ready' } as Offer] : [])];
      }
      return arenaOffers(game, me, now, seeded(now)).map((action): Offer => ({ type: 'arena', action }));
    }
    default:
      return [];
  }
}

/** What the chooser of a classic turn may press: open a new gift, or steal one of the gifts open to them. */
const classicChoice = (game: Game): Offer[] => [
  { type: 'classic_open' },
  ...stealable(game, game.currentTurn!.activePlayerId!).map(([id]): Offer => ({ type: 'classic_steal', giftId: id })),
];
/** The first player's last swap: keep what they have, or swap for another. */
const classicFinal = (game: Game): Offer[] => [
  { type: 'classic_keep' },
  ...swappable(game, game.currentTurn!.activePlayerId!).map(([id]): Offer => ({ type: 'classic_swap', giftId: id })),
];

/** AI Art Critic, for the host (a Game Lab test has no duel to go back to: its results stay up). */
function drawOffHost(game: Game): Offer[] {
  const mg = game.minigame as DrawOff | undefined;
  if (mg?.type !== 'draw_off') return [];
  if (mg.phase === 'consent') return [{ type: 'drawoff_go' }];
  if (mg.phase === 'stuck') return [{ type: 'drawoff_again' }, { type: 'drawoff_pick' }];
  if (mg.phase !== 'results' || !mg.winners?.length) return [];
  return [...(inLab(game) ? [] : [{ type: 'complete_drawoff' } as Offer]),
    ...(mg.voice?.state === 'ready' ? [{ type: 'review_voice', on: true } as Offer, { type: 'review_voice', on: false } as Offer] : [])];
}

function hostOffers(game: Game, now: number): Offer[] {
  const t = game.currentTurn;
  if (game.phase === 'lobby') {
    if (inLab(game)) {   // a Game Lab game: pause / resume (starting again and leaving are the lab's own buttons)
      const a = arenaOf(game);
      const mg = game.minigame as PartyGame | undefined;
      if (DO.isDrawOff(game.minigame)) return drawOffHost(game);
      if (mg && mg.type in GAMES) return mg.phase === 'results' ? [] : [{ type: 'skip_party' }];
      if (a?.lifecycle === 'briefing') return a.briefing?.goAt ? [] : [{ type: 'arena_start_now' }];
      return a?.lifecycle === 'active' ? [{ type: 'arena_pause' }] : a?.lifecycle === 'paused' ? [{ type: 'arena_resume' }] : [];
    }
    return [...(filmUp(game) ? [{ type: 'film_skip' } as Offer] : []), ...(canStart(game) ? [{ type: 'start' } as Offer] : [])];
  }
  if (game.phase === 'ended') return [];
  if (!t) {
    if (game.phase !== 'main') return [{ type: 'end' }];
    if (filmUp(game)) return [{ type: 'film_skip' }, { type: 'end' }];
    const out: Offer[] = [];
    const between = betweenTurns(game);
    if (typeof game.intro === 'number') out.push({ type: 'intro_done' });   // the opening word is up: on with the game
    if (between?.next === 'draw') out.push({ type: 'draw' });
    else if (between?.next === 'endgame' && between.misfits) out.push({ type: 'endgame' });
    out.push({ type: 'end' });
    return out;
  }
  switch (t.phase) {
    case 'naming': return [{ type: 'name_gift' }];   // (for a drawn player who cannot use their phone)
    case 'unwrapping': return [{ type: 'skip_unwrap' }];
    case 'bidding': return [{ type: 'reveal' }, { type: 'skip_bidding' }];
    // the console's Manual Override (for a player who can't use their phone): keep or a Gambit,
    // fight / yield, the Reprisal, the endgame path, the auction, a defender
    case 'reveal': {
      const n = rankedBids(t).length;
      if (n === 0) return [{ type: 'keep' }, ...affordable(game, t.openerId!, gambitTargets(game, t.giftId, t.openerId!)).map((id): Offer => ({ type: 'gambit', giftId: id }))];
      return n === 1 ? [{ type: 'start_duel' }] : [{ type: 'fight' }, { type: 'yield' }];
    }
    case 'yield_choice': return [{ type: 'fight' }, { type: 'yield' }];
    case 'classic_choice': return classicChoice(game);   // (for a player who cannot use their phone)
    case 'classic_final': return classicFinal(game);
    case 'keep_choice': return t.keep ? [{ type: 'keep_gift', take: false }, { type: 'keep_gift', take: true }] : [];   // (for a player who cannot use their phone)
    case 'reprisal': return [
      ...affordable(game, t.reprisalPlayerId!, reprisalTargets(game, t.excludedGiftId, t.reprisalPlayerId!)).map((id): Offer => ({ type: 'reprisal', giftId: id })),
      { type: 'skip_reprisal' },
    ];
    case 'endgame_choice': return [
      ...affordable(game, t.activePlayerId!, stealTargets(game, t.activePlayerId!)).map((id): Offer => ({ type: 'steal', giftId: id })),
      { type: 'path', path: 'auction' },
    ];
    case 'endgame_nobids': return Object.keys(game.players || {}).filter((id) => id !== t.activePlayerId).map((id) => ({ type: 'nobids_defender', playerId: id }));
    case 'duel_pending': return [{ type: 'start_duel' }];
    case 'yield_pending': return [{ type: 'start_yield_duel' }];
    case 'duel': {
      const step = duelGameStep(game);
      if (step === 'picker') return [{ type: 'host_spin' }];
      if (step || spinning(game, now) || duelAppWinner(t)) return [];
      const votes = voteStatus(game, now);
      const out: Offer[] = votes.accepting && votes.eligible.length ? [{ type: 'close_voting' }] : [];
      if (votes.blocking && !t.isTiebreak) return out;
      // an in-app game that couldn't decide (AI Art Critic: no critic, an error, a tie): the host picks
      if (t.duelGame?.kind === 'app' && !t.duelGameOutcome) return [...out, { type: 'start_duel_app' }];
      return [...out, { type: 'duel_winner', id: t.challengerId! }, { type: 'duel_winner', id: t.defenderId! }];
    }
    case 'minigame_party': return game.minigame && (game.minigame as PartyGame).type in GAMES ? [{ type: 'skip_party' }] : [];
    case 'endgame_bidding': return [{ type: 'reveal_auction' }, { type: 'skip_auction' }];
    case 'minigame_draw_off': return drawOffHost(game);
    case 'minigame_arena': {
      // the host's overrides: pause / resume, cancel, call it a no contest (all logged)
      const a = arenaOf(game);
      if (a?.lifecycle === 'briefing') return [...(a.briefing?.goAt ? [] : [{ type: 'arena_start_now' } as Offer]), { type: 'arena_cancel' }];
      if (a?.lifecycle === 'active') return [{ type: 'arena_pause' }, { type: 'arena_cancel' }, { type: 'arena_no_contest' }, ...(a.practice ? [{ type: 'arena_skip_practice' } as Offer] : [])];
      if (a?.lifecycle === 'paused') return [{ type: 'arena_resume' }, { type: 'arena_cancel' }, { type: 'arena_no_contest' }];
      if (a?.result) return a.practice && a.endedAt != null ? [{ type: 'arena_skip_practice' }] : [{ type: 'arena_continue' }];
      return [];
    }
    case 'endgame_reveal': return rankedBids(t).length ? [{ type: 'auction_duel' }] : [];
    default: return [];
  }
}

/** Fields a person fills in (not compared with what's offered). */
export const HAND_FILLED = ['score', 'final', 'drawing', 'giftName', 'seed', 'name', 'photo', 'about'];

/** Is this offer one of `who`'s right now? (Fields a player fills in aren't compared.) */
export function isOffered(game: Game, who: Who, offer: Offer, now: number): boolean {
  if (offer.type === 'cup_open') return !!game.settings?.practiceOnly && !game.cup && (who === HOST || !!game.players?.[who] && !game.players[who].isBot);
  if (offer.type === 'cup_play') return !!game.cup && game.cup.host === who;
  if (offer.type === 'practice_start') return !game.cup && !!game.settings?.practiceOnly && !!game.players?.[who] && !game.players[who].isBot && game.phase === 'lobby';
  if (offer.type === 'arena') return who !== HOST && canAct(game, who);   // the game itself checks the action
  if (offer.type === 'lab_start' || offer.type === 'lab_end' || offer.type === 'lab_add_bot' || offer.type === 'lab_remove_bots') return who === HOST && game.phase === 'lobby';   // the lab checks the rest (not in offers(): the simulated host never wanders in)
  if (offer.type === 'critic_setup') return who === HOST;   // (setCritic checks the rest)
  if (offer.type === 'film_play') return who === HOST && mayPlayFilm(game);   // (not in offers(): the simulated host never puts a film on)
  if (offer.type === 'bot_skill') return who === HOST;   // setBotSkill checks the level
  if (offer.type === 'set_games' || offer.type === 'invite_hide') return who === HOST && game.phase === 'lobby';
  if (offer.type === 'bonus_length' || offer.type === 'bonus_now') return who === HOST && bonusGame(game) && game.phase === 'main';   // (the action checks the rest)
  if (offer.type === 'bonus_cancel') return who === HOST && inBonus(game);
  if (offer.type === 'sketch_live') return who !== HOST && (game.currentTurn?.phase === 'minigame_party' || game.currentTurn?.phase === 'minigame_draw_off');   // sketchLive / drawOffLive check the rest
  if (offer.type === 'bid' && who !== HOST && changesBid(game, who, offer.amount)) return true;
  const fixed = (o: Offer) => JSON.stringify(Object.entries(o).filter(([k]) => !HAND_FILLED.includes(k)).sort());
  return offers(game, who, now).some((o) => fixed(o) === fixed(offer));
}

/** A sealed bid can be changed until the reveal (the phone's Change Bid; offers() lists only first bids). */
function changesBid(game: Game, me: PlayerId, amount: number): boolean {
  const t = game.currentTurn;
  const p = game.players?.[me];
  if (!t || !p || !t.bids?.[me] || (t.phase !== 'bidding' && t.phase !== 'endgame_bidding')) return false;
  return me !== sitterOf(t) && Number.isInteger(amount) && amount >= 0 && amount <= Math.min(p.chips, config(game.settings).maxBid);
}

/** The plan that pressing `offer` produces (the same action the button's click runs). */
export function perform(game: Game, who: Who, offer: Offer, ctx: { now: number; rng: Rng; giftName?: string }): Plan {
  if (!isOffered(game, who, offer, ctx.now)) return refuse(`${offer.type} isn't on ${who === HOST ? 'the host' : 'their'} screen now`);
  const t = game.currentTurn!;
  switch (offer.type) {
    case 'bid': return A.submitBid(game, who, offer.amount, ctx.now);
    case 'keep': return A.keepGift(game);
    case 'gambit': return A.gambit(game, offer.giftId);
    case 'fight': case 'yield': {
      const fight = offer.type === 'fight';
      if (who === HOST) return hostChoice(game, fight, ctx);
      if (t.phase === 'yield_choice') return fight ? A.openerFight(game, t.selectedC1!, t.selectedC2!, true, ctx.rng) : A.openerYield(game, t.selectedC1!, t.selectedC2!, ctx.rng);
      const tied = topTiedBidders(t);
      const [[c1], [c2]] = rankedBids(t);
      if (tied.length >= 3) return fight ? A.openerFight(game, null, null, true, ctx.rng) : A.openerYield(game, null, null, ctx.rng);
      return fight ? A.openerFight(game, c1, c2, tied.length === 2, ctx.rng) : A.openerYield(game, c1, c2, ctx.rng);
    }
    case 'pick_duel': return chooseDuelGame(game, who, offer.index, ctx.now);
    case 'spin': return spinDuelGame(game, ctx, who);
    case 'call_duel': return A.voteOnDuel(game, who, offer.pick, ctx.now);
    case 'reprisal': return D.chooseReprisal(game, offer.giftId, ctx.now);   // the phone's, or the host's for them
    case 'skip_reprisal': return D.skipReprisal(game);
    case 'keep_gift': return D.keepChoice(game, offer.take, ctx.now);
    case 'path': return offer.path === 'steal' ? D.chooseSteal(game) : D.startAuction(game);
    case 'steal': return D.executeSteal(game, offer.giftId);
    case 'cancel_steal': return D.cancelSteal(game);
    case 'classic_open': return classicOpen(game, ctx.now);
    case 'classic_steal': return classicSteal(game, offer.giftId, ctx.now);
    case 'classic_keep': return classicKeep(game);
    case 'classic_swap': return classicSwap(game, offer.giftId);
    case 'nobids_defender': return D.noBidsDuel(game, offer.playerId);
    case 'party_ready': return partyReady(game, who as PlayerId, ctx.now);
    case 'whack': return reportWhack(game, who, Math.round(Number(offer.score) || 0), !!offer.final, ctx.now);
    case 'sketch': return submitSketch(game, who, offer.drawing || 'data:,');
    case 'sketch_live': return game.currentTurn?.phase === 'minigame_draw_off' ? DO.drawOffLive(game, who, offer.drawing || 'data:,') : sketchLive(game, who, offer.drawing || 'data:,');
    case 'vote_sketch': return voteSketch(game, who, offer.pick);
    case 'start': return A.startGame(game, ctx.rng);
    case 'draw': return A.drawGift(game, offer.giftName || ctx.giftName || 'A gift', `gift_${ctx.now}`, offer.seed == null ? ctx : { ...ctx, rng: seeded(offer.seed) });
    case 'duel_ready': return duelReady(game, who, ctx.now);
    case 'pledge_gift': return who === HOST ? refuse('A gift is entered on its own phone') : pledgeGift(game, who, offer.name, offer.photo, offer.about);
    case 'skip_unwrap': return finishUnwrap(game, `gift_${ctx.now}`, ctx.now, true);
    case 'name_gift': return A.nameGift(game, offer.name || ctx.giftName || '', `gift_${ctx.now}`, ctx.now);
    case 'reveal': return A.revealBids(game);
    case 'skip_bidding': return A.skipBidding(game);
    case 'start_duel': {
      const c = t.phase === 'duel_pending' ? t.challengerId! : rankedBids(t)[0][0];
      return A.startDuel(game, c, t.openerId!);
    }
    case 'start_yield_duel': return A.startYieldDuel(game, t.yieldC1!, t.yieldC2!, false, ctx);
    case 'host_spin': return spinDuelGame(game, ctx);
    case 'close_voting': return closeVoting(game);
    case 'start_duel_app': return startDuelApp(game, ctx);
    case 'duel_winner': {
      if (t.isTiebreak) return A.recordTiebreakWinner(game, offer.id);
      const plan = D.resolveDuel(game, offer.id, ctx.now);
      if (t.duelGameOutcome && !plan.error) plan.events.unshift({ text: `⚖️ Host decision: ${t.duelGameOutcome.reason}, so the host picked the winner`, kind: 'duel' });
      return plan;
    }
    case 'skip_party': return advanceParty(game, (game.minigame as PartyGame).phase, ctx.now);
    case 'endgame': return D.startEndgame(game);
    case 'reveal_auction': return D.revealAuction(game);
    case 'skip_auction': return D.skipAuction(game);
    case 'complete_drawoff': return DO.completeDrawOff(game);
    case 'intro_done': return endIntro(game);
    case 'film_play': return playFilm(game);
    case 'film_skip': return endFilm(game, 'skipped');
    case 'drawoff_consent': return DO.drawOffConsent(game, who, offer.ok, ctx);
    case 'drawoff_again': return DO.judgeAgain(game, ctx.now);
    case 'review_voice': return readReview(game, offer.on, ctx.now);
    case 'drawoff_pick': return DO.hostPicksInstead(game);
    case 'drawoff_go': return DO.drawOffGo(game, ctx.now);
    case 'arena': return arenaAct(game, who, offer, ctx);
    case 'arena_pause': return arenaPause(game, ctx.now);
    case 'arena_resume': return arenaResume(game, ctx.now);
    case 'arena_cancel': return arenaStop(game, 'cancelled', ctx.now);
    case 'arena_no_contest': return arenaStop(game, 'no_contest', ctx.now);
    case 'arena_ready': return arenaReady(game, who as PlayerId, ctx.now);
    case 'arena_fill': return arenaFill(game, who as PlayerId, offer.bot, ctx);
    case 'arena_start_now': return arenaCountdown(game, ctx.now, true);
    case 'arena_continue': return arenaOver(game, ctx);
    case 'arena_skip_practice': return arenaForReal(game, ctx, true);
    case 'cup_open': return openCup(game, who === HOST ? undefined : who);
    case 'cup_play': return playCup(game, offer.index, offer.lineup, ctx);
    case 'practice_start': {
      const bots = Object.keys(game.players || {}).filter((id) => game.players?.[id]?.isBot);
      const count = practiceSeats(offer.gameId);
      if (!count || bots.length < count - 1) return refuse('This game is unavailable in practice');
      return startLab(game, { gameId: offer.gameId, players: [who, ...bots.slice(0, count - 1)] }, ctx);
    }
    case 'lab_start': return startLab(game, { gameId: offer.gameId, players: offer.players, mode: offer.mode as MatchMode | undefined, duelists: offer.duelists, draw: offer.draw }, ctx);
    case 'critic_setup': return setCritic(game, offer);
    case 'lab_end': return endLab(game);
    case 'lab_add_bot': return addBot(game, ctx);
    case 'lab_remove_bots': return removeBots(game);
    case 'bot_skill': return setBotSkill(game, offer.level);
    case 'set_games': return setGames(game, offer.apps, offer.room);
    case 'invite_hide': return hideOnInvite(game, offer.game, offer.off);
    case 'bonus_length': return setBonusLength(game, offer.minutes);
    case 'bonus_now': return queueBonus(game, offer.gameId, ctx);
    case 'bonus_cancel': return cancelBonus(game, ctx.now);
    case 'auction_duel': return D.auctionDuel(game, rankedBids(t)[0][0]);
    case 'end': return A.endGame(game);
  }
}

/** The host's override of the Opener's fight-or-yield (the console's buttons, not the phone's). */
function hostChoice(game: Game, fight: boolean, ctx: { now: number; rng: Rng }): Plan {
  const t = game.currentTurn!;
  if (t.phase === 'yield_choice') return fight ? A.startTiebreaker(game, t.selectedC1!, t.selectedC2!, ctx) : A.startYieldDuel(game, t.selectedC1!, t.selectedC2!, true, ctx);
  const tied = topTiedBidders(t);
  if (tied.length >= 2) return fight ? A.hostTieFight(game, ctx) : tied.length === 2 ? A.startYieldDuel(game, tied[0], tied[1], false, ctx) : A.hostTieYield(game, ctx);
  const [[c1], [c2]] = rankedBids(t);
  return fight ? A.startDuel(game, c1, t.openerId!) : A.startYieldDuel(game, c1, c2, false, ctx);
}
