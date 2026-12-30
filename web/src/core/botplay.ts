// A bot's part in the main game (Kevin, 2026-11-24: "a full game with myself and multiple bots"). A bot is a
// phone that presses its own offers: `offers(game, id, now)` says what is on its screen, this file chooses as a
// so-so guest would, and `perform` builds the same plan a person's tap does. So a bot can never do what a
// player could not, and a new button a bot has no opinion on is simply left alone. The mini-games are played
// by `botMove` (core/bots.ts); the host's own steps (draw, name the gift, reveal, start a duel) stay the host's.
import { BOT_GIFTS } from './botPools';
import { doodle } from './doodle';
import { isDrawOff } from './drawoff';
import type { Rng } from './rng';
import { stealTargets } from './rules';
import { partyScore } from './scoring';
import { config } from './settings';
import { affordable, offers, perform } from './table';
import type { Offer } from './table';
import type { Game, Plan, PlayerId } from './types';

/** The chance a bot answers on one tick of the room's clock (150 ms): a couple of seconds on average, so its bid is
 *  not in before a person has read the gift's name, and a table of bots does not all answer at once. */
export const THINK = { bid: 0.035, choice: 0.05, call: 0.04, sketch: 0.012, lastSketch: 0.1 };

/** What a bot finds when it unwraps a gift. */

/** What a bot says it unwrapped: one nobody has opened in this game yet (any, once they all have). */
export function botGift(game: Game, rng: () => number): string {
  const opened = new Set(Object.values(game.gifts || {}).map((g) => g.name.trim().toLowerCase()));
  const fresh = BOT_GIFTS.filter((g) => !opened.has(g.toLowerCase()));
  const from = fresh.length ? fresh : BOT_GIFTS;
  return from[Math.floor(rng() * from.length)]!;
}

/** What a bot never presses here: the mini-games are `botMove`'s, and a bot is always ready. */
const NOT_MINE = new Set(['arena', 'whack', 'vote_sketch', 'party_ready', 'arena_ready', 'sketch_live', 'cancel_steal']);

/** A number from 0 to 1 that is always the same for this bot and this thing (its taste for a gift, its nerve). */
export function taste(id: PlayerId, what: string): number {
  let h = 2166136261;
  for (const ch of `${id}|${what}`) h = Math.imul(h ^ ch.charCodeAt(0), 16777619);
  return ((h >>> 0) % 10_000) / 10_000;
}

/** What this bot could decide now (its offers, less the mini-games'). */
export function botChoices(game: Game, id: PlayerId, now: number): Offer[] {
  if (!game.players?.[id]?.isBot || (game.phase === 'lobby' && game.currentTurn?.phase !== 'minigame_draw_off') || game.phase === 'ended' || !game.currentTurn) return [];
  const sketchOnlyInDrawOff = game.currentTurn.phase === 'minigame_draw_off';
  return offers(game, id, now).filter((o) => !NOT_MINE.has(o.type) && (o.type !== 'sketch' || sketchOnlyInDrawOff));
}

/** Which of its offers the bot presses, as a person of middling nerve would. Pure: the same `rng` gives the same choice. */
export function choose(game: Game, id: PlayerId, can: Offer[], rng: Rng): Offer | null {
  if (!can.length) return null;
  const t = game.currentTurn!;
  const of = <K extends Offer['type']>(type: K) => can.filter((o): o is Extract<Offer, { type: K }> => o.type === type);
  const any = <T,>(list: T[]): T => list[Math.floor(rng() * list.length)];

  // a sealed bid: how much it likes this gift, of what it may bid; no liking, no bid
  const bids = of('bid');
  if (bids.length) {
    const most = Math.max(...bids.map((b) => b.amount));
    const liking = taste(id, `gift|${t.giftId ?? ''}`);
    if (liking < 0.22) return bids.find((b) => b.amount === 0) || bids[0];
    const want = Math.max(1, Math.round(most * (0.25 + 0.75 * liking) * (0.75 + rng() * 0.4)));
    return bids.find((b) => b.amount === Math.min(most, want)) || bids[bids.length - 1];
  }
  // the opener, nobody bid: keep it, or now and then a Gambit at a gift it likes better
  if (of('keep').length) {
    const gambits = of('gambit').filter((g) => taste(id, `gift|${g.giftId}`) > 0.7);
    return gambits.length && rng() < 0.3 ? any(gambits) : of('keep')[0];
  }
  // the opener, challenged: fight a little more often than not (a bot with more nerve, more often)
  if (of('fight').length || of('yield').length) {
    const fights = rng() < 0.4 + 0.4 * taste(id, 'nerve');
    return (fights ? of('fight')[0] : of('yield')[0]) || of('fight')[0] || of('yield')[0];
  }
  // picking the duel: a game from the list, or let the wheel decide
  if (of('pick_duel').length || of('spin').length) return of('spin').length && rng() < 0.35 ? of('spin')[0] : any([...of('pick_duel'), ...of('spin')]);
  // calling a duel: whoever has done better tonight, mostly
  const calls = of('call_duel');
  if (calls.length) {
    const score = (pid: PlayerId) => partyScore(game.players?.[pid] || {});
    const [a, b] = calls;
    if (!b) return a;
    const favourite = score(a.pick) >= score(b.pick) ? a : b;
    return rng() < 0.62 ? favourite : favourite === a ? b : a;
  }
  // which gift to keep after a lost duel: the one it likes better
  const keeps = of('keep_gift');
  if (keeps.length) {
    const k = game.currentTurn?.keep;
    const take = !!k && taste(id, `gift|${k.theirs}`) > taste(id, `gift|${k.own}`);
    return keeps.find((o) => o.take === take) || keeps[0];
  }
  // a Reprisal: sometimes, at a gift it likes; else let it go
  if (of('skip_reprisal').length) {
    const liked = of('reprisal').filter((r) => taste(id, `gift|${r.giftId}`) > 0.55);
    return liked.length && rng() < 0.5 ? any(liked) : of('skip_reprisal')[0];
  }
  // the Misfit Lottery: steal, now and then, if it can pay for one, else the auction; then whom
  const paths = of('path');
  if (paths.length) return paths.find((p) => p.path === 'steal' && affordable(game, id, stealTargets(game, id)).length > 0 && rng() < 0.5) || paths.find((p) => p.path === 'auction') || paths[0];
  if (of('steal').length) return [...of('steal')].sort((x, y) => taste(id, `gift|${y.giftId}`) - taste(id, `gift|${x.giftId}`))[0];
  if (of('nobids_defender').length) return any(of('nobids_defender'));
  // a classic exchange: steal a gift it likes, some of the time, else open a new one; the last swap the same way
  if (of('classic_open').length) {
    const liked = of('classic_steal').filter((r) => taste(id, `gift|${r.giftId}`) > 0.55);
    return liked.length && rng() < 0.6 ? any(liked) : of('classic_open')[0];
  }
  if (of('classic_keep').length) {
    const liked = of('classic_swap').filter((r) => taste(id, `gift|${r.giftId}`) > 0.6);
    return liked.length && rng() < 0.5 ? any(liked) : of('classic_keep')[0];
  }
  // drawn from the sack: it says what it unwrapped
  if (of('name_gift').length) return { type: 'name_gift', name: botGift(game, rng) };
  // AI Art Critic: a scribble
  if (of('sketch').length) return { type: 'sketch', drawing: doodle(rng) };
  return null;
}

/** What one bot does on this tick in the main game, if anything (null: nothing to decide, or still thinking). */
export function botTurnMove(game: Game, id: PlayerId, ctx: { now: number; rng: Rng }): Plan | null {
  const can = botChoices(game, id, ctx.now);
  if (!can.length) return null;
  const kind = can[0].type;
  // AI Art Critic: nobody is kept waiting for a scribble once the other drawing is in
  const mg = game.minigame, waitedFor = isDrawOff(mg) && mg.participants.every((p) => p === id || mg.submissions?.[p]);
  const pace = kind === 'bid' ? THINK.bid : kind === 'call_duel' ? THINK.call : kind === 'sketch' ? (waitedFor ? THINK.lastSketch : THINK.sketch) : THINK.choice;
  if (ctx.rng() >= pace) return null;
  const pick = choose(game, id, can, ctx.rng);
  if (!pick) return null;
  const plan = perform(game, id, pick, ctx);
  return plan.error ? null : plan;
}

/** May the room start a real game: somebody real, and a table of two (the bots count as seats). */
export function canStart(game: Game): boolean {
  const all = Object.values(game.players || {});
  const real = all.filter((p) => !p.isBot).length;
  // bots leave at the start unless this server keeps them for the night (`fullBots`): then they are seats
  return config(game.settings).fullBots ? all.length >= 2 && real >= 1 : real >= 2;
}

/** (so a caller need not import settings for the one number) */
export const maxBidOf = (game: Game) => config(game.settings).maxBid;
