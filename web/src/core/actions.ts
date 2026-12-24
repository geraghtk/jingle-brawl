// Every game action as a pure function: (game, …) → Plan (one atomic write + log lines).
// The room server runs these for every screen (core/intents.ts dispatch) and applies the plan.
// Ported rule-for-rule from the original host.html / player.html.
import { beginClassicTurn, endClassicOpen, isClassic, keepsScore } from './classic';
import { avatarOf, freeAvatar, isAvatar } from './avatars';
import { config, minCost, variableStartingChips } from './settings';
import type { Config } from './settings';
import type { Rng } from './rng';
import { pick, shuffle } from './rng';
import { gambitTargets, potAndTax, rankedBids, topTiedBidders, yieldPayment } from './rules';
import { sitterOf } from './turn';
import { nameOf } from './names';
import { refuse, SERVER_TIME, Tx } from './tx';
import { noteTurn } from './bonus';
import type { Game, Plan, Player, PlayerId, Settings, Turn } from './types';
import { startTieGame } from './tiegame';
import { filmAtStart } from './film';
import { dealPledges, giftsAhead, missingPledges, startUnwrap } from './pledge';
import { rng as seededFrom_ } from './rng';
import { voteStatus } from './voting';
import { betsOpen, duelGameStep } from './duelgame';
import { BETS } from './scoring';

export interface Ctx { now: number; rng: Rng }
/** A steady rng from some text (for a caller that has none: the same table deals the same way). */
const seededFrom = (text: string): Rng => { let h = 2166136261; for (let i = 0; i < text.length; i++) { h ^= text.charCodeAt(i); h = Math.imul(h, 16777619); } return seededFrom_((h >>> 0) || 1); };

const cfgOf = (game: Game): Config => config(game.settings);
const name = (game: Game, id: PlayerId | undefined) => nameOf(game, id, 'Someone');
const turnOf = (tx: Tx) => tx.get<Turn | null>('currentTurn');

// --- lobby -------------------------------------------------------------------------------

export function newGame(opts: { hostId: string; hostUid: string | null; settings: Settings; now: number }): Game {
  return {
    hostId: opts.hostId,
    ...(opts.hostUid ? { hostUid: opts.hostUid } : {}),
    settings: opts.settings,
    phase: 'lobby',
    createdAt: opts.now,
  };
}

/** The most letters a name may have (Kevin, 2026-11-23: at 60 a name had to go tiny, or break mid-word, in a duel corner on a small phone). */
export const NAME_MAX = 24;
/** Names are rendered in many places: strip tag brackets and cap the length. */
export const cleanName = (raw: string) => raw.trim().replace(/[<>]/g, '').slice(0, NAME_MAX).trim();

/** The most people one game seats (a big office party; it also bounds a room's size on the server). */
export const MAX_PLAYERS = 50;

export function joinPlayer(game: Game, p: { playerId: PlayerId; name: string; uid: string | null; now: number; age?: number | null; avatar?: string | null }): Plan {
  const nm = cleanName(p.name);
  if (!nm) return refuse('Please enter your name');
  if (Object.keys(game.players || {}).length >= MAX_PLAYERS) return refuse(`This game is full (${MAX_PLAYERS} players).`);
  const cfg = cfgOf(game);
  const player: Player = {
    name: nm,
    // Variable chips are settled at Start (the table size isn't known yet)
    chips: cfg.startingChips ?? variableStartingChips(Object.keys(game.players || {}).length + 1),
    connected: true,
    joinedAt: p.now,
    ...(p.uid ? { ownerUid: p.uid } : {}),
    // kept only for under-16s: it decides who picks the duel (the Under-16 Exception)
    ...(typeof p.age === 'number' && p.age >= 1 && p.age < 16 ? { age: Math.floor(p.age) } : {}),
    // their pick, else the one their name gives (or the next one nobody at the table has)
    avatar: isAvatar(p.avatar) ? p.avatar : freeAvatar(nm, Object.values(game.players || {}).map((q) => avatarOf(q.name, q.avatar).id)),
  };
  return new Tx(game).set(`players/${p.playerId}`, player).plan();
}

export function startGame(game: Game, r?: Rng): Plan {
  // Bots are for trying a mini-game in the lobby: they leave when the night starts. On a server set up for it
  // (`fullBots`, the operator's own switch) they stay and play the whole game (core/botplay.ts); a table still
  // needs a real person, and two seats.
  if (game.currentTurn) return refuse('Finish the Game Lab game first');
  const leaving = cfgOf(game).fullBots ? [] : Object.keys(game.players || {}).filter((id) => game.players![id].isBot);
  if (leaving.length) {
    const without: Game = { ...game, players: Object.fromEntries(Object.entries(game.players || {}).filter(([id]) => !leaving.includes(id))) };
    if (game.pledges) without.pledges = Object.fromEntries(Object.entries(game.pledges).filter(([id]) => !leaving.includes(id)));
    const started = startGame(without, r);
    if (started.error) return started;
    const tx = new Tx(game);
    for (const id of leaving) { tx.set(`players/${id}`, null); if (game.pledges?.[id]) tx.set(`pledges/${id}`, null); }
    for (const [path, v] of Object.entries(started.updates)) tx.set(path, v);
    return tx.event('🎄 Game started! Let the chaos begin!', 'gift').plan();
  }
  const all = Object.entries(game.players || {});
  const ids = all.map(([id]) => id);
  if (ids.length < 2) return refuse('Need at least 2 players to start!');
  if (!all.some(([, p]) => !p.isBot)) return refuse('A game needs at least one real player');
  // gifts entered beforehand: nobody starts without one, and everyone is dealt someone else's to open
  const waiting = giftsAhead(game) ? missingPledges(game) : [];
  if (waiting.length) return refuse(`Waiting for a gift from ${waiting.map((id) => name(game, id)).join(', ')}`);
  const tx = new Tx(game).set('phase', 'main').set('startedAt', SERVER_TIME);
  // the how-to-play film first, if the host wants it (core/film.ts); the opening word on the Party Score follows it
  // (core/standings.ts). Start pressed while the lobby is watching the film: they have seen it, so straight on
  if (filmAtStart(game) && !game.film) tx.set('film', { at: SERVER_TIME });
  else {
    if (game.film) tx.set('film', null).set('filmSeen', true);
    if (keepsScore(game)) tx.set('intro', SERVER_TIME);
  }
  if (giftsAhead(game)) dealPledges(tx, r ?? seededFrom(ids.join('|')));
  // Rules: 10 chips for up to 10 players, 12 for larger groups — for EVERYONE (joiners
  // used to get 10 or 12 depending on how many had joined before them).
  const cfg = cfgOf(game);
  if (cfg.startingChips === null) {
    const chips = variableStartingChips(ids.length);
    for (const id of ids) tx.set(`players/${id}/chips`, chips);
  }
  return tx.event('🎄 Game started! Let the chaos begin!', 'gift').plan();
}

export const endGame = (game: Game): Plan => new Tx(game).set('phase', 'ended').plan();

/** The night is over and the same people want another go: back to the lobby with everyone still in their
 *  seat (name, avatar, phone), and everything the last game left behind gone: gifts, chips, scores, the turn. */
export function playAgain(game: Game): Plan {
  if (game.phase !== 'ended') return refuse('The game is not over yet');
  const cfg = cfgOf(game);
  const ids = Object.keys(game.players || {});
  const chips = cfg.startingChips ?? variableStartingChips(ids.length);
  const tx = new Tx(game);
  for (const key of ['gifts', 'currentTurn', 'minigame', 'arena', 'lastDuel', 'betPool', 'undo', 'teamPairs', 'triedGames', 'satOut', 'pledges', 'pledgeFor', 'giftPhotos', 'givers', 'knocks', 'classicFirst', 'classicSwapped', 'bonus', 'startedAt', 'film'] as const) tx.set(key, null);
  for (const id of ids) {
    const p = game.players![id];
    const fresh: Player = { name: p.name, chips, connected: p.connected !== false, ...(p.joinedAt != null ? { joinedAt: p.joinedAt } : {}), ...(p.ownerUid ? { ownerUid: p.ownerUid } : {}),
      ...(p.age != null ? { age: p.age } : {}), ...(p.avatar ? { avatar: p.avatar } : {}) };
    tx.set(`players/${id}`, fresh);
  }
  return tx.set('phase', 'lobby').event('🎄 Same again! Everyone is back in the lobby for a new game.', 'gift').plan();
}

// --- opening a gift + sealed bids ----------------------------------------------------------

export function drawGift(game: Game, giftName: string, giftId: string, ctx: Ctx): Plan {
  const bag = Object.entries(game.players || {}).filter(([, p]) => !p.giftId).map(([id]) => id);
  if (!bag.length) return refuse('No players left in the bag!');
  if (game.currentTurn) return refuse('Finish the current turn first');
  const nm = giftName.trim();
  if (!nm) return refuse('Name the gift');
  if (giftsAhead(game) || isClassic(game)) return drawPlayer(game, ctx);   // the gift is already known: it is unwrapped on screen (or, in a classic game, the one drawn may steal instead)
  const opener = pick(bag, ctx.rng);
  return new Tx(game)
    .set(`gifts/${giftId}`, { name: nm, naughtyLevel: 0, ownerId: opener, createdAt: ctx.now })
    .set(`players/${opener}/giftId`, giftId)
    .set('currentTurn', { phase: 'bidding', activePlayerId: opener, openerId: opener, giftId })
    .event(`🎅 ${name(game, opener)} drawn from the bag!`, 'gift')
    .event(`📦 Opened "${nm}" - Bidding is open!`, 'gift')
    .plan();
}

/** The room draws the next name from the bag (settings.autoDraw): the turn waits in `naming` until the person drawn says
 *  what they unwrapped, on their phone (`nameGift`). The host's own Draw names it at once (`drawGift`). */
export function drawPlayer(game: Game, ctx: Ctx): Plan {
  const bag = Object.entries(game.players || {}).filter(([, p]) => !p.giftId).map(([id]) => id);
  if (!bag.length) return refuse('No players left in the bag!');
  if (game.currentTurn) return refuse('Finish the current turn first');
  const opener = pick(bag, ctx.rng);
  if (isClassic(game)) { const tx = new Tx(game); beginClassicTurn(tx, opener, ctx.now); return tx.plan(); }
  if (giftsAhead(game)) {
    const tx = new Tx(game);
    if (startUnwrap(tx, opener, ctx.now)) return tx.plan();
  }
  return new Tx(game).set('currentTurn', { phase: 'naming', activePlayerId: opener, openerId: opener })
    .event(`🎅 ${name(game, opener)} drawn from the bag!`, 'gift').plan();
}

/** The drawn player (or the host for them) names the gift they unwrapped: bidding opens. */
export function nameGift(game: Game, giftName: string, giftId: string, now: number): Plan {
  const t = game.currentTurn;
  if (t?.phase !== 'naming' || !t.openerId) return refuse('No gift to name');
  const nm = giftName.trim().slice(0, 40);
  if (!nm) return refuse('Name the gift');
  const opener = t.openerId;
  const tx = new Tx(game)
    .set(`gifts/${giftId}`, { name: nm, naughtyLevel: 0, ownerId: opener, createdAt: now })
    .set(`players/${opener}/giftId`, giftId);
  if (isClassic(game)) {   // nothing to bid on: the gift is theirs and the turn is over
    tx.event(`📦 ${name(game, opener)} opened "${nm}"`, 'gift');
    endClassicOpen(tx);
    return tx.plan();
  }
  return tx.set('currentTurn', { phase: 'bidding', activePlayerId: opener, openerId: opener, giftId })
    .event(`📦 Opened "${nm}" - Bidding is open!`, 'gift')
    .plan();
}

/** A sealed bid (main game or Misfit auction); 0 = pass. Re-submitting replaces it. */
export function submitBid(game: Game, playerId: PlayerId, amount: number, now: number): Plan {
  const t = game.currentTurn;
  if (!t || (t.phase !== 'bidding' && t.phase !== 'endgame_bidding')) return refuse('Bidding is closed');
  if (playerId === sitterOf(t)) return refuse("You can't bid on your own turn");
  const p = game.players?.[playerId];
  if (!p) return refuse('Not in this game');
  const max = Math.min(p.chips, cfgOf(game).maxBid);
  if (!Number.isInteger(amount) || amount < 0 || amount > max) return refuse(`Bid 0–${max}`);
  return new Tx(game).set(`currentTurn/bids/${playerId}`, { amount, submittedAt: now }).plan();
}

export const revealBids = (game: Game): Plan =>
  new Tx(game).set('currentTurn/phase', 'reveal').event('Bids revealed!', 'bid').plan();

export const skipBidding = (game: Game): Plan =>
  new Tx(game).set('currentTurn/phase', 'reveal').set('currentTurn/bids', null).plan();

/** Opener, nobody bid: keep the gift. */
export function keepGift(game: Game): Plan {
  const t = game.currentTurn;
  const tx = new Tx(game).set('currentTurn', null).event(`${name(game, t?.openerId)} keeps their gift!`, 'gift');
  noteTurn(tx, false);   // (a turn with no duel: the room would rather put a bonus round after it)
  return tx.plan();
}

/** Opener, nobody bid: Grump's Gambit — pay the Minimum Cost and duel for another gift. */
export function gambit(game: Game, targetGiftId: string): Plan {
  const t = game.currentTurn;
  if (!t?.openerId || t.phase !== 'reveal') return refuse('No Gambit now');
  const legal = gambitTargets(game, t.giftId, t.openerId).some(([id]) => id === targetGiftId);
  const target = game.gifts?.[targetGiftId];
  if (!legal || !target) return refuse("That gift can't be Gambited");
  const cost = minCost(cfgOf(game), target.naughtyLevel);
  const opener = game.players![t.openerId];
  if (opener.chips < cost) return refuse(`Not enough chips! Need ${cost}, have ${opener.chips}`);
  return new Tx(game)
    .add(`players/${t.openerId}/chips`, -cost)
    .set('currentTurn', {
      phase: 'duel', challengerId: t.openerId, defenderId: target.ownerId, giftId: targetGiftId,
      originalGiftId: t.giftId, pot: 0, isGambit: true,
    })
    .event(`😈 ${opener.name} uses Grump's Gambit on "${target.name}"!`, 'duel')
    .plan();
}

// --- the Opener's choice when challenged (phone) --------------------------------------------

/** Two of the tied bidders at random (3+ way tie). */
export function randomTiedPair(game: Game, r: Rng): [PlayerId, PlayerId] {
  const [a, b] = shuffle(topTiedBidders(game.currentTurn), r);
  return [a, b];
}

/** Fight: duel the top bidder — or, on a tie, let the tied bidders settle who does. */
export function openerFight(game: Game, c1: PlayerId | null, c2: PlayerId | null, isTie: boolean, r: Rng): Plan {
  if (isTie && !c1) [c1, c2] = randomTiedPair(game, r);
  const tx = new Tx(game).set('currentTurn/openerChoice', 'fight');
  if (isTie) tx.set('currentTurn/phase', 'tiebreaker_pending').set('currentTurn/tiebreakerC1', c1).set('currentTurn/tiebreakerC2', c2);
  else tx.set('currentTurn/phase', 'duel_pending').set('currentTurn/challengerId', c1);
  return tx.plan();
}

/** Yield: step aside; two challengers duel each other (both pay half). */
export function openerYield(game: Game, c1: PlayerId | null, c2: PlayerId | null, r: Rng): Plan {
  if (!c1) [c1, c2] = randomTiedPair(game, r);
  return new Tx(game)
    .set('currentTurn/openerChoice', 'yield').set('currentTurn/phase', 'yield_pending')
    .set('currentTurn/yieldC1', c1).set('currentTurn/yieldC2', c2)
    .plan();
}

// --- host: starting duels -------------------------------------------------------------------

function startDuelTx(tx: Tx, challengerId: PlayerId, defenderId: PlayerId) {
  tx.claim('currentTurn/duelStartedBy', challengerId);
  const t = turnOf(tx)!;
  const bid = t.bids?.[challengerId]?.amount || 0;
  tx.add(`players/${challengerId}/chips`, -bid);
  const { pot, tax } = potAndTax(cfgOf(tx.game), bid);
  if (tax > 0) tx.event(`Santa Tax: ${tax} chip${tax > 1 ? 's' : ''} to the Bank`, 'bid');
  tx.set('currentTurn/phase', 'duel').set('currentTurn/challengerId', challengerId).set('currentTurn/defenderId', defenderId)
    .set('currentTurn/pot', pot).set('currentTurn/tax', tax).set('currentTurn/isYieldDuel', false).set('currentTurn/isTiebreak', false)
    .event(`⚔️ ${name(tx.game, challengerId)} vs ${name(tx.game, defenderId)} - Duel!`, 'duel');
}

/** Sealed-bid duel: the challenger pays their full bid into the pot. */
export function startDuel(game: Game, challengerId: PlayerId, defenderId: PlayerId): Plan {
  if (!game.currentTurn) return refuse('No current turn');
  const tx = new Tx(game);
  startDuelTx(tx, challengerId, defenderId);
  return tx.plan();
}

function startYieldDuelTx(tx: Tx, c1: PlayerId, c2: PlayerId) {
  tx.claim('currentTurn/duelStartedBy', c1);
  const t = turnOf(tx)!;
  const pay1 = yieldPayment(t.bids?.[c1]?.amount || 0);
  const pay2 = yieldPayment(t.bids?.[c2]?.amount || 0);
  tx.add(`players/${c1}/chips`, -pay1).add(`players/${c2}/chips`, -pay2)
    .event(`${name(tx.game, c1)} pays ${pay1}, ${name(tx.game, c2)} pays ${pay2} (half bids, rounded down)`, 'bid');
  const { pot, tax } = potAndTax(cfgOf(tx.game), pay1 + pay2);
  if (tax > 0) tx.event(`Santa Tax: ${tax} chip${tax > 1 ? 's' : ''} to the Bank`, 'bid');
  tx.set('currentTurn/phase', 'duel').set('currentTurn/challengerId', c1).set('currentTurn/defenderId', c2)
    .set('currentTurn/pot', pot).set('currentTurn/tax', tax).set('currentTurn/isYieldDuel', true)
    .set('currentTurn/yieldingOpener', t.openerId)
    .event(`🏃 ${name(tx.game, t.openerId)} yields! ${name(tx.game, c1)} vs ${name(tx.game, c2)}`, 'duel');
}

/**
 * Yield duel. `challengersChosen` = a mini-game or random draw already picked the two —
 * never route back into a mini-game (that used to loop forever).
 */
export function startYieldDuel(game: Game, c1: PlayerId, c2: PlayerId, challengersChosen: boolean, ctx: Ctx): Plan {
  const t = game.currentTurn;
  if (!t) return refuse('No current turn');
  const tied = topTiedBidders(t);
  const tx = new Tx(game);
  if (!challengersChosen && tied.length >= 3) {
    startMinigameTiebreakTx(tx, 'pick_two', tied, 'yield', ctx);
  } else {
    startYieldDuelTx(tx, c1, c2);
  }
  return tx.plan();
}

/** A tied top bid, Opener fights: the whole table plays a party game; the best-placed tied
 *  bidder then duels the Opener. (p1/p2 only matter when the tie wasn't recorded on the turn.) */
export function startTiebreaker(game: Game, p1: PlayerId, p2: PlayerId, ctx: Ctx): Plan {
  const t = game.currentTurn;
  if (!t) return refuse('No current turn');
  const tied = t.tiedBidders && t.tiedBidders.length >= 2 ? t.tiedBidders
    : topTiedBidders(t).length >= 2 ? topTiedBidders(t) : [p1, p2];
  const tx = new Tx(game);
  startMinigameTiebreakTx(tx, 'pick_one', tied, 'fight', ctx);
  return tx.plan();
}

/** Winner of a tie-break duel (games saved before ties became party games) → duels the Opener. */
export function recordTiebreakWinner(game: Game, winnerId: PlayerId): Plan {
  const t = game.currentTurn;
  if (!t?.openerId) return refuse('No opener');
  const tx = new Tx(game).event(`${name(game, winnerId)} wins the tiebreaker!`, 'duel');
  startDuelTx(tx, winnerId, t.openerId);
  return tx.plan();
}

/** Host override for a tied top bid: Opener fights (the party game picks 1). */
export function hostTieFight(game: Game, ctx: Ctx): Plan {
  const tied = topTiedBidders(game.currentTurn);
  if (tied.length < 2) return refuse('Not enough tied bidders');
  const tx = new Tx(game);
  startMinigameTiebreakTx(tx, 'pick_one', tied, 'fight', ctx);
  return tx.plan();
}

/** Host override for a 3+ way tie: Opener yields (the party game picks 2). */
export function hostTieYield(game: Game, ctx: Ctx): Plan {
  const tied = topTiedBidders(game.currentTurn);
  if (tied.length < 3) return refuse('Need 3+ tied bidders for this scenario');
  const tx = new Tx(game);
  startMinigameTiebreakTx(tx, 'pick_two', tied, 'yield', ctx);
  return tx.plan();
}

/** Random pick of two from a 3+ way tie, then the Opener chooses fight or yield. */
export function randomTiebreaker(game: Game, r: Rng): Plan {
  const [c1, c2] = randomTiedPair(game, r);
  if (!c2) return refuse('Not enough tied bidders');
  return new Tx(game).set('currentTurn/phase', 'yield_choice').set('currentTurn/selectedC1', c1).set('currentTurn/selectedC2', c2).plan();
}

/** Hand a tie to one of the night's phone games that fits how many are tied (core/tiegame.ts). */
function startMinigameTiebreakTx(tx: Tx, goal: 'pick_one' | 'pick_two', tied: PlayerId[], choice: 'fight' | 'yield', ctx: Ctx) {
  tx.set('currentTurn/openerChoice', choice).set('currentTurn/minigameGoal', goal).set('currentTurn/tiedBidders', tied);
  startTieGame(tx, goal, tied, ctx);
}

/** Spectator vote on someone else's duel (it stakes a chip when bets are open on this duel: duelgame betsOpen). */
export function voteOnDuel(game: Game, voterId: PlayerId, votedFor: PlayerId, now: number): Plan {
  const t = game.currentTurn;
  if (!t || t.phase !== 'duel' || t.isTiebreak) return refuse('Cannot vote on this duel');
  if (votedFor !== t.challengerId && votedFor !== t.defenderId) return refuse('Invalid vote');
  if (voterId === t.challengerId || voterId === t.defenderId) return refuse("You can't vote on your own duel");
  if (t.duelVotes?.[voterId]) return refuse('You already voted!');
  if (duelGameStep(game)) return refuse('Wait until the duel is picked');
  if (!voteStatus(game, now).accepting) return refuse('Voting has closed');
  const chips = game.players?.[voterId]?.chips || 0;
  const stake = betsOpen(game, voterId) && chips >= BETS.stake ? BETS.stake : 0;
  return new Tx(game).set(`currentTurn/duelVotes/${voterId}`, { playerId: voterId, votedFor, stake, timestamp: now }).plan();
}

export { rankedBids };
