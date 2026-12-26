// A bot in the main game is a phone that presses its own offers: these pin what it chooses and that it can never
// press what was not on its screen.
import { describe, expect, it } from 'vitest';
import { botChoices, botGift, botTurnMove, canStart, choose, taste } from './botplay';
import { BOT_GIFTS, BOT_NAMES } from './botPools';
import { addBot } from './bots';
import { rng } from './rng';
import type { Offer } from './table';
import { apply, NOW, table } from './testkit';
import type { Game } from './types';

/** A table of `n` where the last `bots` seats are bots, in the middle of a bidding turn opened by p1. */
function bidding(n: number, bots: number): Game {
  const g = table(n);
  const ids = Object.keys(g.players!);
  for (const id of ids.slice(n - bots)) g.players![id] = { ...g.players![id], isBot: true, connected: true };
  g.phase = 'main';
  g.gifts = { g1: { name: 'Socks', ownerId: 'p1', naughtyLevel: 0 } } as Game['gifts'];
  g.players!.p1.giftId = 'g1';
  g.currentTurn = { phase: 'bidding', openerId: 'p1', activePlayerId: 'p1', giftId: 'g1', bids: {} } as Game['currentTurn'];
  return g;
}

describe('a bot in the main game', () => {
  it('a taste is always the same for the same bot and gift, and differs between them', () => {
    expect(taste('bot_a', 'gift|g1')).toBe(taste('bot_a', 'gift|g1'));
    const many = ['g1', 'g2', 'g3', 'g4', 'g5', 'g6'].map((g) => taste('bot_a', `gift|${g}`));
    expect(new Set(many).size).toBeGreaterThan(3);
    for (const v of many) { expect(v).toBeGreaterThanOrEqual(0); expect(v).toBeLessThan(1); }
  });

  it('it bids only what its phone offers: never more than its chips or the house limit, and sometimes nothing', () => {
    const g = bidding(6, 4);
    const bots = Object.keys(g.players!).filter((id) => g.players![id].isBot);
    const amounts: number[] = [];
    for (const id of bots) for (let seed = 1; seed <= 40; seed++) {
      const can = botChoices(g, id, NOW);
      expect(can.length).toBeGreaterThan(0);
      const pick = choose(g, id, can, rng(seed))!;
      expect(pick.type).toBe('bid');
      expect(can).toContainEqual(pick);
      amounts.push((pick as Extract<Offer, { type: 'bid' }>).amount);
    }
    expect(Math.max(...amounts)).toBeLessThanOrEqual(g.players![bots[0]].chips);
    expect(new Set(amounts).size).toBeGreaterThan(2);                      // not everybody bids the same
    // the opener has nothing to bid on its own gift, and a person is not a bot
    expect(botChoices({ ...g, players: { ...g.players, p1: { ...g.players!.p1, isBot: true } } }, 'p1', NOW)).toEqual([]);
    expect(botChoices(g, 'p2', NOW)).toEqual([]);
  });

  it('it thinks before it presses, then its bid is in; the same seed plays the same', () => {
    const g = bidding(4, 2);
    const bot = Object.keys(g.players!).find((id) => g.players![id].isBot)!;
    const run = (seed: number) => {
      const r = rng(seed);
      for (let tick = 0; tick < 400; tick++) { const plan = botTurnMove(g, bot, { now: NOW + tick * 150, rng: r }); if (plan) return { tick, bid: apply(g, plan).currentTurn!.bids![bot] }; }
      return null;
    };
    const a = run(11), b = run(11);
    expect(a).not.toBeNull();
    expect(a).toEqual(b);
    expect(a!.tick).toBeGreaterThan(0);                                    // not on the first tick it sees the gift
    expect(botTurnMove(apply(g, botTurnMove(g, bot, { now: NOW, rng: () => 0 })!), bot, { now: NOW, rng: () => 0 })).toBeNull();   // one bid: nothing more to press
  });

  it('every kind of choice a phone can be given has an answer, and it is always one of the offers', () => {
    const g = bidding(4, 2);
    const cases: Offer[][] = [
      [{ type: 'keep' }, { type: 'gambit', giftId: 'g9' }],
      [{ type: 'fight' }, { type: 'yield' }],
      [{ type: 'pick_duel', index: 0, name: 'Thumb war' }, { type: 'pick_duel', index: 1, name: 'Staring' }, { type: 'spin' }],
      [{ type: 'call_duel', pick: 'p1' }, { type: 'call_duel', pick: 'p2' }],
      [{ type: 'reprisal', giftId: 'g1' }, { type: 'skip_reprisal' }],
      [{ type: 'path', path: 'steal' }, { type: 'path', path: 'auction' }],
      [{ type: 'steal', giftId: 'g1' }, { type: 'steal', giftId: 'g2' }],
      [{ type: 'nobids_defender', playerId: 'p1' }, { type: 'nobids_defender', playerId: 'p2' }],
    ];
    for (const can of cases) for (let seed = 1; seed <= 25; seed++) {
      const pick = choose(g, 'p4', can, rng(seed));
      expect(pick).not.toBeNull();
      expect(can).toContainEqual(pick);
    }
    const sketch = choose(g, 'p4', [{ type: 'sketch' }], rng(1)) as Extract<Offer, { type: 'sketch' }>;
    expect(sketch.drawing).toMatch(/^data:image\/png;base64,/);            // AI Art Critic: a scribble of its own
    expect(choose(g, 'p4', [], rng(1))).toBeNull();
  });

  it('the Misfit Lottery: a bot that can pay for no gift never sets out to steal one (it stood there for ever)', () => {
    const g = table(3);
    g.phase = 'endgame';
    g.gifts = { g1: { name: 'Socks', ownerId: 'p2', naughtyLevel: 3 }, m1: { name: 'Mug', ownerId: 'misfit', misfitOrder: 1 } } as unknown as Game['gifts'];
    g.players!.p2.giftId = 'g1';
    g.currentTurn = { phase: 'endgame_choice', activePlayerId: 'p1', misfitId: 'm1', misfitName: 'Mug' };
    const paths: Offer[] = [{ type: 'path', path: 'steal' }, { type: 'path', path: 'auction' }];
    const picks = (chips: number) => { g.players!.p1.chips = chips; const r = rng(3); return new Set(Array.from({ length: 40 }, () => (choose(g, 'p1', paths, r) as { path: string }).path)); };
    expect([...picks(0)]).toEqual(['auction']);
    expect([...picks(50)].sort()).toEqual(['auction', 'steal']);
  });
  it('a game may start with one real person and bots for the rest, never with bots alone or one seat', () => {
    const one = table(1);
    expect(canStart(one)).toBe(false);
    const two = table(2);
    expect(canStart(two)).toBe(true);
    two.players!.p2 = { ...two.players!.p2, isBot: true };
    expect(canStart(two)).toBe(false);                      // bots leave at the start: one person is no table
    two.settings = { ...two.settings, fullBots: true };     // a server that keeps its bots for the night
    expect(canStart(two)).toBe(true);
    two.players!.p1 = { ...two.players!.p1, isBot: true };
    expect(canStart(two)).toBe(false);
  });
});

describe('what a bot says it unwrapped, and what it is called', () => {
  it('a gift nobody has opened in this game yet, until they have all been', () => {
    const g = table(2);
    const r = rng(7);
    const seen = new Set<string>();
    for (let i = 0; i < BOT_GIFTS.length; i++) {
      const name = botGift(g, r);
      expect(seen.has(name), name).toBe(false);
      seen.add(name);
      g.gifts![`x${i}`] = { name: name.toUpperCase(), ownerId: 'p1', naughtyLevel: 0 };   // (case does not matter)
    }
    expect(BOT_GIFTS).toContain(botGift(g, r));   // every one is open: any will do
  });
  it('every gift name fits the phone field', () => {
    for (const g of BOT_GIFTS) expect(g.length, g).toBeLessThanOrEqual(40);
  });
  it('bots in one room get different names from the list, and the same ids get the same names', () => {
    let g: Game = { ...table(1), phase: 'lobby' };
    const r = rng(11);
    for (let i = 0; i < 8; i++) g = apply(g, addBot(g, { now: NOW, rng: r }));
    const names = Object.values(g.players!).filter((p) => p.isBot).map((p) => p.name);
    expect(new Set(names).size).toBe(8);
    for (const n of names) expect(BOT_NAMES).toContain(n.replace(/^Bot /, ''));
    const again = apply({ ...table(1), phase: 'lobby' } as Game, addBot({ ...table(1), phase: 'lobby' } as Game, { now: NOW, rng: rng(11) }));
    expect(Object.values(again.players!).find((p) => p.isBot)!.name).toBe(names[0]);
  });
});
