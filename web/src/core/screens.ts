// What the screens show, in words, for simulated guests: the TV everyone can see, and one
// person's own phone. Only what the app puts on that screen: sealed bids stay sealed until the
// reveal, a phone shows its own chips (everyone's only with public chips on), the tied names
// stay hidden until the party game settles them. (The live-app driver reads the real pages'
// text instead.)
import { isClassic } from './classic';
import { filmUp } from './film';
import { projectGame } from './projection';
import { duelGameStep, duelPicker, SPIN_MS } from './duelgame';
import { HANDOVER_SHOW_MS, handoverLines, handoverOf, myHandover } from './handover';
import { getDef } from './minigames/registry';
import { GAMES } from './party';
import type { PartyGame } from './party';
import { revealOutcome } from './reveal';
import { rankedBids } from './rules';
import { bidProgress, giftOnTable, sitterOf } from './turn';
import { config } from './settings';
import { nameOf } from './names';
import type { Game, PlayerId, Turn } from './types';
import { voteStatus } from './voting';

export interface Screen { title: string; lines: string[] }

/** The running phone game's name (it used to call every one of them Pass the Gremlin). */
const arenaTitle = (game: Game) => getDef(game.arenaView?.gameId)?.label ?? 'Mini-game';

const nm = (game: Game, id?: PlayerId | null) => nameOf(game, id, 'someone');
const giftName = (game: Game, id?: string | null) => (id && game.gifts?.[id]?.name) || 'a gift';
/** The gift this turn is about, in a sentence. */
const tableGift = (game: Game, t: Turn) => giftOnTable(game, t).named || 'the gift';

/** The last hand-over is still being said (the shared screen's strip is up). */
const handoverFresh = (game: Game, now: number) => { const h = handoverOf(game); return !!h && now - h.at < HANDOVER_SHOW_MS; };

/** The TV: the whole table sees it. */
export function tvScreen(full: Game, now: number): Screen {
  const game = projectGame(full, { kind: 'tv' }, now);     // only what the TV may know
  const t = game.currentTurn;
  const cfg = config(game.settings);
  const lines: string[] = [];
  const holdings = Object.entries(game.players || {}).map(([, p]) =>
    `${p.name}: ${p.giftId ? `holds ${giftName(game, p.giftId)}` : 'still in the bag'}${cfg.publicChips ? `, ${p.chips} chips` : ''}`);
  if (filmUp(game)) return { title: 'How to play YuleDuel: the film', lines: [] };
  if (game.phase === 'lobby') return { title: 'Waiting for players', lines: [`${Object.keys(game.players || {}).length} joined`] };
  if (game.phase === 'ended') return { title: 'Game over', lines: holdings };
  if (game.lastDuel && typeof game.lastDuel.at === 'number' && now - game.lastDuel.at < 6000) {
    lines.push(`${nm(game, game.lastDuel.winnerId)} beat ${nm(game, game.lastDuel.loserId)}${game.lastDuel.pot ? ` and took ${game.lastDuel.pot} chips` : ''}`);
  }
  if (handoverFresh(game, now)) lines.push(...handoverLines(game));
  if (!t) return { title: game.phase === 'endgame' ? 'Misfit Lottery' : 'Between turns', lines: [...lines, ...holdings] };
  const mg = game.minigame as PartyGame | undefined;
  switch (t.phase) {
    case 'unwrapping':
      return { title: `${nm(game, t.openerId)} is unwrapping a gift`, lines: [...lines, ...(isClassic(game) ? [] : ['The bidding opens when it is unwrapped']), ...holdings] };
    case 'bidding': {
      const { sitter, bidders, sealed } = bidProgress(game, t);
      return { title: `${nm(game, sitter)} opened ${tableGift(game, t)}`, lines: [...lines, `Sealed bids: ${sealed.length} of ${bidders.length} in`, ...holdings] };
    }
    case 'reveal': case 'yield_choice': case 'duel_pending': case 'yield_pending': case 'tiebreaker_pending': {
      const o = revealOutcome(game);
      lines.push(!o || o.kind === 'nobids' ? 'No bids' : o.kind === 'tie' ? `A ${o.n}-way tie at ${o.top} chips` : `Top bid: ${nm(game, o.leaders[0])}, ${o.top} chips`);
      if (t.phase === 'yield_pending') lines.push(`${nm(game, t.openerId)} yields: ${nm(game, t.yieldC1)} vs ${nm(game, t.yieldC2)}`);
      if (t.phase === 'duel_pending') lines.push(`${nm(game, t.openerId)} fights ${nm(game, t.challengerId)}`);
      return { title: `Bids revealed for ${tableGift(game, t)}`, lines };
    }
    case 'duel': {
      const step = duelGameStep(game);
      const at = t.wheel?.spunAt;
      const turning = typeof at === 'number' && now < at + SPIN_MS;
      lines.push(`${nm(game, t.challengerId)} (red) vs ${nm(game, t.defenderId)} (green)${t.giftId ? ` for ${tableGift(game, t)}` : ''}${t.pot ? `, ${t.pot} chips to the winner` : ''}`);
      if (step === 'picker') lines.push(`${nm(game, duelPicker(game))} is picking the duel`);
      else if (step === 'wheel' || turning) lines.push('The wheel is spinning');
      else if (t.duelGame) lines.push(`The duel: ${t.duelGame.name}`);
      const v = voteStatus(game, now);
      if (v.eligible.length && !turning && !step) lines.push(`${v.voted.length} of ${v.eligible.length} have called it${v.blocking ? ' (waiting for the rest: vote on your device)' : ''}`);
      return { title: 'Duel!', lines };
    }
    case 'reprisal':
      return { title: 'Reindeer Reprisal?', lines: [...lines, `${nm(game, t.reprisalPlayerId)} may strike back`] };
    case 'keep_choice':
      return { title: 'Which gift to keep?', lines: [...lines, `${nm(game, t.keep?.pid)} chooses: their own gift, or ${nm(game, t.keep?.from)}'s old one`, 'The other goes to the Misfit pile'] };
    case 'minigame_party': {
      if (!mg || !(mg.type in GAMES)) return { title: 'Party game', lines };
      const g = GAMES[mg.type];
      lines.push(mg.phase === 'intro' ? g.rules : mg.phase === 'playing' ? (mg.prompt ? `Draw: ${mg.prompt}` : 'Everyone is whacking elves')
        : mg.phase === 'voting' ? 'Vote for your favourite drawing' : '');
      if (mg.phase === 'results' && mg.results) {
        lines.push(`Winners: ${mg.results.winners.map((id) => nm(game, id)).join(' & ')}`);
        if (mg.results.bonus) lines.push(`Elf Bonus: ${nm(game, mg.results.bonus)} +1 chip`);
      }
      return { title: `${g.label} (${mg.phase})`, lines: lines.filter(Boolean) };
    }
    case 'minigame_arena': {
      const v = game.arenaView?.view as { holder?: string; danger?: string; round?: string; doomed?: string | null; out?: string[] } | undefined;
      if (!v) return { title: 'Mini-game', lines };
      if (game.arenaView!.gameId !== 'pass_the_gremlin') return { title: arenaTitle(game), lines };   // (only the Gremlin is told in words)
      lines.push(v.doomed ? `The Gremlin went berserk on ${nm(game, v.doomed)}` : `${nm(game, v.holder)} has the Gremlin (it looks ${v.danger})`);
      if (v.out?.length) lines.push(`Out: ${v.out.map((id) => nm(game, id)).join(', ')}`);
      if (v.round === 'sudden_death') lines.push('Sudden death: just the duellists');
      return { title: 'Pass the Gremlin', lines };
    }
    case 'classic_choice':
      return { title: `${nm(game, t.activePlayerId)}: open or steal?`, lines: [...lines, ...holdings] };
    case 'classic_final':
      return { title: `The last swap: ${nm(game, t.activePlayerId)} keeps or swaps`, lines: [...lines, ...holdings] };
    case 'endgame_choice': case 'endgame_steal_select': case 'endgame_nobids':
      return { title: 'Misfit Lottery', lines: [...lines, `${nm(game, t.activePlayerId)} draws the Misfit ${t.misfitName || ''}`.trim()] };
    case 'endgame_bidding': case 'endgame_reveal':
      return { title: `Auction for ${t.misfitName || 'the Misfit'}`, lines: [...lines, t.phase === 'endgame_reveal' ? `Top bid: ${nm(game, rankedBids(t)[0]?.[0])}` : 'Sealed bids going in'] };
    default:
      return { title: t.phase, lines };
  }
}

/** One person's phone. */
export function phoneScreen(full: Game, me: PlayerId, now: number): Screen {
  const game = projectGame(full, { kind: 'phone', pid: me }, now); // only what this phone may know
  const p = game.players?.[me];
  if (!p) return { title: 'Not in this game', lines: [] };
  const t = game.currentTurn;
  const lines = [`You have ${p.chips} chips${p.giftId ? ` and hold ${giftName(game, p.giftId)}` : ' and no gift yet'}`];
  if (game.phase !== 'ended' && handoverFresh(game, now)) lines.push(...myHandover(game, me));
  if (!t) return { title: game.phase === 'ended' ? 'Game over' : 'Watch the shared screen', lines };
  const mg = game.minigame as PartyGame | undefined;
  const bid = t.bids?.[me]?.amount;
  switch (t.phase) {
    case 'bidding': case 'endgame_bidding':
      if (me === sitterOf(t)) return { title: 'Your gift is up for grabs', lines: [...lines, 'Waiting for the bids'] };
      return { title: bid == null ? `Bid on ${giftOnTable(game, t).named || (t.phase === 'bidding' ? 'the gift' : 'the Misfit')}` : `Bid sealed: ${bid}`, lines };
    case 'reveal': case 'yield_choice': {
      const mine = t.openerId === me;
      const o = revealOutcome(game);
      if (mine && o?.kind === 'nobids') return { title: 'No challengers', lines: [...lines, "Keep your gift, or play Grump's Gambit on someone else's"] };
      if (mine && (o?.kind === 'tie' || o?.kind === 'second')) {
        return { title: 'Fight or yield?', lines: [...lines, o.kind === 'tie' ? `${o.n} tied at ${o.top}: fight and a party game picks who duels you; yield and they fight each other`
          : `${nm(game, o.challenger)} bid ${o.top}; second ${nm(game, o.second)}. Fight ${nm(game, o.challenger)}, or yield and they fight each other`] };
      }
      return { title: 'Bids revealed', lines: [...lines, bid ? `Your bid: ${bid}` : 'You passed'] };
    }
    case 'duel': {
      const fighting = me === t.challengerId || me === t.defenderId;
      const step = duelGameStep(game);
      if (step === 'picker' && duelPicker(game) === me) return { title: 'Pick the duel', lines: [...lines, `You're up against ${nm(game, me === t.challengerId ? t.defenderId : t.challengerId)}`] };
      if (fighting) return { title: `Duel: you vs ${nm(game, me === t.challengerId ? t.defenderId : t.challengerId)}`, lines: [...lines, t.duelGame ? `The duel: ${t.duelGame.name}` : 'Choosing the duel'] };
      const mine = t.duelVotes?.[me]?.votedFor;
      return { title: 'Call it', lines: [...lines, `${nm(game, t.challengerId)} vs ${nm(game, t.defenderId)}`, mine ? `You backed ${nm(game, mine)}` : voteStatus(game, now).accepting ? 'Tap who you think will win' : 'Voting is closed'] };
    }
    case 'keep_choice':
      return t.keep?.pid === me ? { title: 'Which gift do you keep?', lines: [...lines, 'Your own, or the one you are owed. The other goes to the Misfit pile'] } : { title: 'Which gift to keep?', lines: [...lines, `${nm(game, t.keep?.pid)} is choosing`] };
    case 'reprisal':
      return t.reprisalPlayerId === me ? { title: 'Reindeer Reprisal', lines: [...lines, 'Strike back at a gift, or skip'] } : { title: 'Reprisal', lines: [...lines, `${nm(game, t.reprisalPlayerId)} is deciding`] };
    case 'minigame_party': {
      if (!mg || !(mg.type in GAMES)) return { title: 'Party game', lines };
      const g = GAMES[mg.type];
      if (mg.phase === 'playing' && mg.type === 'sketch_off') lines.push(mg.submissions?.[me] ? 'Drawing handed in' : `Draw: ${mg.prompt}`);
      if (mg.phase === 'playing' && mg.type === 'whack_elf') lines.push(`Your score: ${mg.scores?.[me]?.score ?? 0}`);
      if (mg.phase === 'voting') lines.push(mg.votes?.[me] ? `You voted for ${nm(game, mg.votes[me])}'s drawing` : `Vote for a drawing: ${Object.keys(mg.submissions || {}).filter((id) => id !== me).map((id) => nm(game, id)).join(', ')}`);
      if (mg.phase === 'results' && mg.results) lines.push(`You placed ${mg.results.ranking.indexOf(me) + 1} of ${mg.results.ranking.length}`);
      return { title: `${g.label}: ${mg.phase}`, lines };
    }
    case 'minigame_arena': {
      const v = game.arenaView?.view as { holder?: string; prompt?: string; stage?: string; danger?: string } | undefined;
      if (!v) return { title: 'Mini-game', lines };
      if (game.arenaView!.gameId !== 'pass_the_gremlin') return { title: arenaTitle(game), lines };
      if (v.holder !== me) return { title: 'Pass the Gremlin', lines: [...lines, `${nm(game, v.holder)} has the Gremlin (it looks ${v.danger})`] };
      return { title: 'You have the Gremlin!', lines: [...lines, v.stage === 'pass_ready' ? 'Solved: pass it on!' : `Solve: ${v.prompt} = ?`] };
    }
    case 'classic_choice':
      return t.activePlayerId === me ? { title: 'Your go', lines: [...lines, 'Open a new gift, or steal one already open'] } : { title: 'Open or steal', lines: [...lines, `${nm(game, t.activePlayerId)} is choosing`] };
    case 'classic_final':
      return t.activePlayerId === me ? { title: 'The last swap is yours', lines: [...lines, 'Keep your gift, or swap it for another'] } : { title: 'The last swap', lines: [...lines, `${nm(game, t.activePlayerId)} is choosing`] };
    case 'endgame_choice': case 'endgame_steal_select': case 'endgame_nobids':
      return t.activePlayerId === me ? { title: 'Your Misfit Lottery turn', lines: [...lines, `The Misfit: ${t.misfitName || ''}`] } : { title: 'Misfit Lottery', lines: [...lines, `${nm(game, t.activePlayerId)} is choosing`] };
    default:
      return { title: 'Watch the shared screen', lines };
  }
}
