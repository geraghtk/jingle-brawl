import { describe, expect, it } from 'vitest';
import type { Game, Turn } from '../core/types';
import { MISFIT } from '../core/types';
import { LOSER_DELAY_MS, OWN_SOUND, partySounds, STANDINGS_DELAY_MS, tapsOn, throttle } from './partySound';
import type { Listener, PartyCue, Seen, Tappable } from './partySound';
import { MOMENTS } from './sfx';
import type { MomentId } from './sfx';

const TV: Listener = { kind: 'tv' };
const phone = (me: string): Listener => ({ kind: 'phone', me });

/** A table of four in the main game: a holds g1, b holds g2, c and d are in the bag. */
function table(over: Partial<Game> = {}): Game {
  return {
    phase: 'main',
    settings: { voteWindow: 30 },
    players: {
      a: { name: 'Ann', chips: 10, giftId: 'g1' },
      b: { name: 'Bob', chips: 10, giftId: 'g2' },
      c: { name: 'Cat', chips: 10 },
      d: { name: 'Dan', chips: 10 },
    },
    gifts: { g1: { name: 'Socks', ownerId: 'a', naughtyLevel: 0 }, g2: { name: 'Mug', ownerId: 'b', naughtyLevel: 0 } },
    currentTurn: null,
    ...over,
  };
}
const withTurn = (g: Game, t: Turn | null): Game => ({ ...g, currentTurn: t });
const at = (game: Game, now = 1000): Seen => ({ game, now });
const ids = (cues: PartyCue[]) => cues.map((c) => c.id);
const tv = (was: Game, cur: Game, now = 1000, wasNow = now) => ids(partySounds(at(was, wasNow), at(cur, now), TV));
const ph = (me: string, was: Game, cur: Game) => partySounds(at(was), at(cur), phone(me));

const bidding = (bids: Turn['bids'] = {}): Turn => ({ phase: 'bidding', openerId: 'c', activePlayerId: 'c', giftId: 'g3', bids });
/** A duel the table is calling: c (challenger) against a, for g1; b and d may call. */
const duel = (over: Partial<Turn> = {}): Turn => ({
  phase: 'duel', challengerId: 'c', defenderId: 'a', giftId: 'g1', pot: 2, voteEndsAt: 5000,
  duelGame: { name: 'Thumb War', kind: 'table', via: 'picker' }, ...over,
});

describe('the first look never sounds', () => {
  it('a page opened mid-duel, mid-bidding or mid-lobby plays nothing', () => {
    for (const g of [withTurn(table(), duel()), withTurn(table(), bidding({ a: { amount: 2 } })), table({ phase: 'lobby' })]) {
      expect(partySounds(null, at(g), TV)).toEqual([]);
      expect(partySounds(null, at(g), phone('a'))).toEqual([]);
    }
  });
  it('the same state again plays nothing', () => {
    const g = withTurn(table({ lastDuel: { winnerId: 'a', loserId: 'c', pot: 2, dividend: 0, loserPaid: 0, at: 900 } }), duel({ duelVotes: { b: { votedFor: 'a' } } }));
    expect(tv(g, g)).toEqual([]);
    expect(ph('a', g, g)).toEqual([]);
  });
});

describe('the lobby', () => {
  const lobby = table({ phase: 'lobby', players: { a: { name: 'Ann', chips: 10 } }, gifts: {} });
  const joined = { ...lobby, players: { ...lobby.players, b: { name: 'Bob', chips: 10 }, c: { name: 'Cat', chips: 10 } } };
  it('someone joins: once, however many came in at once', () => expect(tv(lobby, joined)).toEqual(['party.join']));
  it('someone leaving is no join', () => expect(tv(joined, lobby)).toEqual([]));
  it('the game starts when the room leaves the lobby', () => expect(tv(joined, { ...joined, phase: 'main' })).toEqual(['party.gameStart']));
  it('a seat let in after the start is no lobby join', () => {
    const main = table();
    expect(tv(main, { ...main, players: { ...main.players, e: { name: 'Eve', chips: 10 } } })).not.toContain('party.join');
  });
  it('a phone hears none of it', () => {
    expect(ph('a', lobby, joined)).toEqual([]);
    expect(ph('a', joined, { ...joined, phase: 'main' })).toEqual([]);
  });
});

describe('bids', () => {
  const g = table();
  it('bidding opens on a new gift (from the draw, or from naming it)', () => {
    expect(tv(g, withTurn(g, bidding()))).toEqual(['party.bidsOpen']);
    expect(tv(withTurn(g, { phase: 'naming', openerId: 'c', activePlayerId: 'c' }), withTurn(g, bidding()))).toEqual(['party.bidsOpen']);
  });
  it('a bid coming in is not the bidding opening again', () => {
    expect(tv(withTurn(g, bidding()), withTurn(g, bidding({ a: { amount: 0, sealed: true } })))).toEqual([]);
  });
  it('a Misfit auction opens its bidding too', () => {
    const choice: Turn = { phase: 'endgame_choice', activePlayerId: 'c', misfitId: 'g2', misfitName: 'Mug' };
    expect(tv(withTurn(g, choice), withTurn(g, { ...choice, phase: 'endgame_bidding' }))).toEqual(['party.bidsOpen']);
  });
  it('the bids are revealed: main game, Misfit auction, and an auction nobody bid in', () => {
    expect(tv(withTurn(g, bidding({ a: { amount: 2 } })), withTurn(g, { ...bidding({ a: { amount: 2 } }), phase: 'reveal' }))).toEqual(['party.bidsRevealed']);
    const auction: Turn = { phase: 'endgame_bidding', activePlayerId: 'c', misfitId: 'g2' };
    expect(tv(withTurn(g, auction), withTurn(g, { ...auction, phase: 'endgame_reveal' }))).toEqual(['party.bidsRevealed']);
    expect(tv(withTurn(g, auction), withTurn(g, { ...auction, phase: 'endgame_nobids' }))).toEqual(['party.bidsRevealed']);
  });

  it('a phone hears its own bid land, once, and a changed bid again', () => {
    const open = withTurn(g, bidding());
    const placed = withTurn(g, bidding({ a: { amount: 2, submittedAt: 10 } }));
    expect(ids(ph('a', open, placed))).toEqual(['party.bidPlaced']);
    expect(ph('a', placed, placed)).toEqual([]);
    expect(ids(ph('a', placed, withTurn(g, bidding({ a: { amount: 3, submittedAt: 20 } }))))).toEqual(['party.bidPlaced']);
  });
  it('a pass lands a little lower', () => {
    expect(ph('a', withTurn(g, bidding()), withTurn(g, bidding({ a: { amount: 0, submittedAt: 10 } })))).toEqual([{ id: 'party.bidPlaced', pitch: 0.85 }]);
  });
  it("someone else's bid is not mine, and the shared screen never hears a bid land", () => {
    const placed = withTurn(g, bidding({ b: { amount: 2, submittedAt: 10 } }));
    expect(ph('a', withTurn(g, bidding()), placed)).toEqual([]);
    expect(tv(withTurn(g, bidding()), placed)).not.toContain('party.bidPlaced');
  });
  it('a bid already in when the turn changes is not a new one', () => {
    const other: Turn = { ...bidding({ a: { amount: 1, submittedAt: 5 } }), giftId: 'g9' };
    expect(ph('a', withTurn(g, other), withTurn(g, bidding({ a: { amount: 2, submittedAt: 10 } })))).toEqual([]);
  });

  describe('outbid, at the reveal (bids are sealed until then)', () => {
    const before = withTurn(g, bidding({ a: { amount: 2 }, b: { amount: 0, sealed: true }, d: { amount: 0, sealed: true } }));
    const revealed = withTurn(g, { ...bidding({ a: { amount: 2 }, b: { amount: 3 }, d: { amount: 2 } }), phase: 'reveal' });
    it('someone bid more than me', () => expect(ids(ph('a', before, revealed))).toEqual(['party.outbid']));
    it('the top bidder, a tie at mine and a pass are not outbid', () => {
      expect(ph('b', before, revealed)).toEqual([]);
      const tied = withTurn(g, { ...bidding({ a: { amount: 2 }, d: { amount: 2 } }), phase: 'reveal' });
      expect(ph('a', before, tied)).toEqual([]);
      const passed = withTurn(g, { ...bidding({ a: { amount: 0 }, b: { amount: 3 } }), phase: 'reveal' });
      expect(ph('a', before, passed)).toEqual([]);
    });
    it('not again after the reveal, and never on the shared screen', () => {
      expect(ph('a', revealed, revealed)).toEqual([]);
      expect(tv(before, revealed)).not.toContain('party.outbid');
    });
  });
});

describe('the duel is called', () => {
  const g = table();
  const reveal = withTurn(g, { phase: 'reveal', openerId: 'a', activePlayerId: 'a', giftId: 'g1', bids: { c: { amount: 2 } } });
  const pending = withTurn(g, { ...reveal.currentTurn!, phase: 'duel_pending', openerChoice: 'fight', challengerId: 'c' });
  it('the two face off once: pending, then the duel itself, its game and back', () => {
    expect(tv(reveal, pending)).toEqual(['party.duelCalled']);
    const on = withTurn(g, { ...pending.currentTurn!, ...duel() });
    expect(tv(pending, on)).toEqual([]);
    const arena = withTurn(g, { ...on.currentTurn!, phase: 'minigame_arena', voteClosed: true });
    expect(tv(on, arena)).not.toContain('party.duelCalled');
    expect(tv(arena, withTurn(g, { ...arena.currentTurn!, phase: 'duel', duelGameWinner: 'c' }))).not.toContain('party.duelCalled');
  });
  it('a duel after a tie game is called when its two are known', () => {
    const tie = withTurn(g, { ...reveal.currentTurn!, phase: 'minigame_party', tiedBidders: ['c', 'd'], openerChoice: 'fight' });
    expect(tv(tie, withTurn(g, { ...tie.currentTurn!, ...duel() }))).toEqual(['party.duelCalled']);
  });
  it('the Opener yields: the yield, not the duel called, and not again when it starts', () => {
    const y = withTurn(g, { ...reveal.currentTurn!, phase: 'yield_pending', openerChoice: 'yield', yieldC1: 'c', yieldC2: 'd' });
    expect(tv(reveal, y)).toEqual(['party.yield']);
    expect(tv(y, withTurn(g, { ...y.currentTurn!, phase: 'duel', challengerId: 'c', defenderId: 'd', isYieldDuel: true }))).toEqual([]);
  });
  it("Grump's Gambit", () => {
    const nobids = withTurn(g, { phase: 'reveal', openerId: 'c', activePlayerId: 'c', giftId: 'g3' });
    expect(tv(nobids, withTurn(g, { phase: 'duel', challengerId: 'c', defenderId: 'a', giftId: 'g1', originalGiftId: 'g3', pot: 0, isGambit: true }))).toEqual(['party.gambit']);
  });
  it('Reindeer Reprisal: a duel, or a Misfit claimed outright; a skip is silent', () => {
    const offer = withTurn(g, { phase: 'reprisal', reprisalPlayerId: 'b', excludedGiftId: 'g1', reprisalDepth: 1 });
    expect(tv(offer, withTurn(g, { phase: 'duel', challengerId: 'b', defenderId: 'a', giftId: 'g1', pot: 0, isReprisal: true }))).toEqual(['party.reprisal']);
    const pile = table({ gifts: { ...g.gifts, g3: { name: 'Hat', ownerId: MISFIT, naughtyLevel: 0, misfitOrder: 1 } } });
    const before = withTurn(pile, offer.currentTurn!);
    const claimed = withTurn({ ...pile, players: { ...pile.players, b: { ...pile.players!.b, giftId: 'g3' } }, gifts: { ...pile.gifts, g2: { ...pile.gifts!.g2, ownerId: MISFIT }, g3: { ...pile.gifts!.g3, ownerId: 'b' } } }, null);
    expect(tv(before, claimed)).toEqual(['party.reprisal']);
    expect(tv(before, withTurn(pile, null))).toEqual([]);
  });
  it('a Game Lab game is no duel', () => {
    const lab = table({ phase: 'lobby' });
    expect(tv(lab, withTurn(lab, { phase: 'minigame_arena', challengerId: 'a', defenderId: 'b', lab: { gameId: 'x', players: ['a', 'b'], mode: 'duel' } }))).toEqual([]);
  });
});

describe('the calls', () => {
  const g = table();
  const open = withTurn(g, duel());
  const one = withTurn(g, duel({ duelVotes: { b: { votedFor: 'a' } } }));
  const both = withTurn(g, duel({ duelVotes: { b: { votedFor: 'a' }, d: { votedFor: 'c' } } }));
  it('a call comes in', () => expect(tv(open, one)).toEqual(['party.callIn']));
  it('the last call closes the calls (no call-in on top)', () => expect(tv(one, both)).toEqual(['party.callsClose']));
  it('the window runs out on the clock, with no change to the room', () => {
    expect(tv(open, open, 4000, 3500)).toEqual([]);
    expect(tv(open, open, 5200, 4700)).toEqual(['party.callsClose']);
    expect(tv(open, open, 5700, 5200)).toEqual([]);
  });
  it('the host closes them, or the duel game starts', () => {
    expect(tv(open, withTurn(g, duel({ voteClosed: true })))).toEqual(['party.callsClose']);
    expect(tv(open, withTurn(g, { ...duel(), phase: 'minigame_arena', voteClosed: true }))).toEqual(['party.callsClose']);
  });
  it('not while the duel is still being picked', () => {
    const picking = withTurn(g, duel({ duelGame: undefined }));
    expect(tv(picking, withTurn(g, duel({ duelGame: undefined, voteClosed: true })))).not.toContain('party.callsClose');
  });
  it('the verdict is not the calls closing', () => {
    expect(tv(one, withTurn({ ...g, lastDuel: { winnerId: 'a', loserId: 'c', pot: 2, dividend: 0, loserPaid: 0, at: 1200 } }, null))).not.toContain('party.callsClose');
  });
  it('a phone does not hear the calls of others', () => expect(ph('a', open, one)).toEqual([]));

  it('a burst of calls is one call-in, then one again after a beat', () => {
    const last: Partial<Record<MomentId, number>> = {};
    const call: PartyCue[] = [{ id: 'party.callIn' }];
    expect(throttle(call, last, 1000)).toHaveLength(1);
    expect(throttle(call, last, 1200)).toHaveLength(0);
    expect(throttle(call, last, 1600)).toHaveLength(0);
    expect(throttle(call, last, 1800)).toHaveLength(1);
  });
  it('the throttle leaves other moments alone', () => {
    const last: Partial<Record<MomentId, number>> = { 'party.callIn': 1000 };
    expect(ids(throttle([{ id: 'party.callIn' }, { id: 'party.duelWon' }], last, 1100))).toEqual(['party.duelWon']);
    expect(ids(throttle([{ id: 'party.duelWon' }], last, 1150))).toEqual(['party.duelWon']);
  });

  describe('a phone hears how its call went', () => {
    const before = withTurn(g, duel({ duelVotes: { b: { votedFor: 'a' }, d: { votedFor: 'c' } } }));
    const after = withTurn({ ...g, lastDuel: { winnerId: 'a', loserId: 'c', pot: 2, dividend: 0, loserPaid: 0, at: 1200 },
      players: { ...g.players, b: { ...g.players!.b, votingWins: 1 }, d: { ...g.players!.d, votingLosses: 1 } } }, null);
    it('right, wrong, or nothing for a duellist', () => {
      expect(ids(ph('b', before, after))).toEqual(['party.callRight']);
      expect(ids(ph('d', before, after))).toEqual(['party.callWrong']);
      expect(ph('a', before, after)).toEqual([]);
    });
    it('once', () => expect(ph('b', after, after)).toEqual([]));
    it('the shared screen hears neither', () => {
      expect(tv(before, after)).not.toContain('party.callRight');
      expect(tv(before, after)).not.toContain('party.callWrong');
    });
  });
});

describe('the verdict', () => {
  const g = table();
  const verdict = (over: Partial<Game['lastDuel']> = {}) => ({ winnerId: 'c', loserId: 'a', pot: 2, dividend: 0, loserPaid: 2, at: 2000, ...over });
  const resolved = (t: Turn, v = verdict()) => [withTurn(g, t), withTurn({ ...g, lastDuel: v }, null)] as const;
  it('a duel is won, once', () => {
    const [a, b] = resolved(duel());
    expect(tv(a, b)).toContain('party.duelWon');
    expect(tv(b, b)).toEqual([]);
  });
  it('the loser has a voice of their own a beat later, and the one choosing a gift to keep is heard once', () => {
    const [a, b] = resolved(duel());
    expect(partySounds(at(a, 1000), at(b, 1000), TV).find((c) => c.id === 'party.loser')?.delay).toBe(LOSER_DELAY_MS);
    const [x, y] = resolved(duel(), verdict({ announced: true }));
    expect(tv(x, y)).not.toContain('party.loser');
    const asking = withTurn(g, { ...duel(), phase: 'keep_choice' } as Turn);
    expect(tv(withTurn(g, duel()), asking)).toContain('party.keep');
    expect(tv(asking, asking)).not.toContain('party.keep');
  });
  it('not when the game\'s ending card already announced it', () => {
    const [a, b] = resolved(duel(), verdict({ announced: true }));
    expect(tv(a, b)).not.toContain('party.duelWon');
  });
  it('a Gambit, a Reprisal or a Lottery Steal won by the challenger is a steal, not a duel won', () => {
    for (const flag of [{ isGambit: true }, { isReprisal: true }, { isEndgameSteal: true, isMisfitDuel: true, misfitId: 'g2' }]) {
      const [a, b] = resolved(duel(flag));
      const heard = tv(a, b);
      expect(heard).toContain('party.stolen');
      expect(heard).not.toContain('party.duelWon');
      expect(heard).not.toContain('party.lotteryResult');
    }
  });
  it('the defender keeping their gift is a duel won', () => {
    const [a, b] = resolved(duel({ isGambit: true }), verdict({ winnerId: 'a', loserId: 'c' }));
    expect(tv(a, b)).toContain('party.duelWon');
    expect(tv(a, b)).not.toContain('party.stolen');
  });
  it('a phone hears no verdict sound of its own', () => {
    const [a, b] = resolved(duel());
    expect(ph('c', a, b)).toEqual([]);
  });
});

describe('the Misfit Lottery', () => {
  const g = table({ phase: 'endgame' });
  const drawn: Turn = { phase: 'endgame_choice', activePlayerId: 'c', misfitId: 'g2', misfitName: 'Mug' };
  it('a name is drawn', () => expect(tv(withTurn(g, null), withTurn(g, drawn))).toEqual(['party.lotterySpin']));
  it('going back from picking a gift to steal is not a new draw', () => {
    expect(tv(withTurn(g, { ...drawn, phase: 'endgame_steal_select' }), withTurn(g, drawn))).toEqual([]);
  });
  it('the next name, or the same name for the next Misfit, is a new draw', () => {
    expect(tv(withTurn(g, drawn), withTurn(g, { ...drawn, activePlayerId: 'd' }))).toEqual(['party.lotterySpin']);
    expect(tv(withTurn(g, drawn), withTurn(g, { ...drawn, misfitId: 'g9' }))).toEqual(['party.lotterySpin']);
  });
  it('its duel settled is the result, not a duel won', () => {
    const t = duel({ challengerId: 'c', defenderId: 'b', giftId: 'g2', misfitId: 'g2', isNoBidsDuel: true, isMisfitDuel: true });
    const heard = tv(withTurn(g, t), withTurn({ ...g, lastDuel: { winnerId: 'b', loserId: 'c', pot: 0, dividend: 0, loserPaid: 0, at: 3000 } }, null));
    expect(heard).toContain('party.lotteryResult');
    expect(heard).not.toContain('party.duelWon');
  });
});

describe('the standings', () => {
  const g = table();
  const scored = (pts: Record<string, number>): Game => ({ ...g, players: Object.fromEntries(Object.entries(g.players!).map(([id, p]) => [id, { ...p, partyPoints: pts[id] || 0 }])) });
  it('the order changes: once, a beat after the change', () => {
    const cues = partySounds(at(scored({})), at(scored({ d: 1 })), TV);
    expect(cues).toEqual([{ id: 'party.standingsMove', delay: STANDINGS_DELAY_MS }]);
  });
  it('a point that moves nobody past anybody is silent', () => {
    expect(tv(scored({ a: 3, b: 1 }), scored({ a: 4, b: 1 }))).toEqual([]);
    expect(tv(scored({ a: 3, b: 1 }), scored({ a: 4, b: 2 }))).toEqual([]);
  });
  it('someone joining or leaving does not count as a move', () => {
    const more = scored({ a: 3 });
    expect(tv(more, { ...more, players: { ...more.players, zed: { name: 'Zed', chips: 10, partyPoints: 9 } } })).toEqual([]);
  });
  it('not at the end (the finale has its own) and not on a phone', () => {
    expect(tv(scored({}), { ...scored({ d: 1 }), phase: 'ended' })).toEqual([]);
    expect(ph('d', scored({}), scored({ d: 1 }))).toEqual([]);
  });
});

describe('each moment on its own screen', () => {
  it('a whole turn heard on both sides: the shared screen only hears tv moments, a phone only phone moments', () => {
    const g = table();
    const steps: Game[] = [
      table({ phase: 'lobby', players: {}, gifts: {} }), table({ phase: 'lobby', gifts: {} }), withTurn(g, null),
      withTurn(g, bidding()), withTurn(g, bidding({ a: { amount: 2, submittedAt: 1 }, b: { amount: 3, submittedAt: 2 } })),
      withTurn(g, { ...bidding({ a: { amount: 2 }, b: { amount: 3 } }), phase: 'reveal' }),
      withTurn(g, { ...bidding({ a: { amount: 2 }, b: { amount: 3 } }), phase: 'duel_pending', challengerId: 'b' }),
      withTurn(g, duel({ challengerId: 'b', defenderId: 'c', giftId: 'g3' })),
      withTurn(g, duel({ challengerId: 'b', defenderId: 'c', giftId: 'g3', duelVotes: { a: { votedFor: 'b' } } })),
      withTurn({ ...g, lastDuel: { winnerId: 'b', loserId: 'c', pot: 3, dividend: 1, loserPaid: 0, at: 4000 },
        players: { ...g.players, a: { ...g.players!.a, votingWins: 1, callPoints: 0.5 }, b: { ...g.players!.b, duelsFought: 1 }, c: { ...g.players!.c, duelsFought: 1 } } }, null),
    ];
    const heard = { tv: new Set<MomentId>(), phone: new Set<MomentId>() };
    for (let i = 1; i < steps.length; i++) {
      for (const c of partySounds(at(steps[i - 1]), at(steps[i]), TV)) heard.tv.add(c.id);
      for (const me of ['a', 'b', 'c', 'd']) for (const c of partySounds(at(steps[i - 1]), at(steps[i]), phone(me))) heard.phone.add(c.id);
    }
    for (const id of heard.tv) expect(MOMENTS[id].where, id).not.toBe('phone');
    for (const id of heard.phone) expect(MOMENTS[id].where, id).not.toBe('tv');
    expect([...heard.tv]).toEqual(expect.arrayContaining(['party.join', 'party.gameStart', 'party.bidsOpen', 'party.bidsRevealed', 'party.duelCalled', 'party.callIn', 'party.duelWon', 'party.standingsMove']));
    expect([...heard.phone]).toEqual(expect.arrayContaining(['party.bidPlaced', 'party.outbid', 'party.callRight']));
  });
});

describe('the tap', () => {
  /** A made-up element: its own classes, inside its parents. */
  function el(cls: string, parent: Tappable | null = null, tag = 'div', disabled = false): Tappable {
    const node: Tappable & { cls: string; tag: string } = { cls, tag, disabled,
      closest(sel: string) {
        const hit = (n: typeof node) => sel.split(',').map((s) => s.trim()).some((s) => (s === n.tag) || (s.startsWith('.') && n.cls.split(' ').includes(s.slice(1))) || (s === '[data-own-sound]' && n.cls.includes('own')));
        for (let n: (typeof node) | null = node; n; n = (n as unknown as { parent: typeof node | null }).parent) if (hit(n)) return n;
        return null;
      } };
    (node as unknown as { parent: Tappable | null }).parent = parent;
    return node;
  }
  it('a button, or a thing inside one, taps', () => {
    const btn = el('btn', el('card'), 'button');
    expect(tapsOn(btn)).toBe(true);
    expect(tapsOn(el('icon', btn, 'span'))).toBe(true);
  });
  it('not off a button, not on a disabled one', () => {
    expect(tapsOn(el('card'))).toBe(false);
    expect(tapsOn(el('btn', null, 'button', true))).toBe(false);
    expect(tapsOn(null)).toBe(false);
  });
  it("not in a game's own card, which sounds its own presses", () => {
    expect(OWN_SOUND).toContain('.ap');
    expect(tapsOn(el('nk-pad', el('ap nk-controller'), 'button'))).toBe(false);
    expect(tapsOn(el('whack-cell', el('whack-grid'), 'button'))).toBe(false);
    expect(tapsOn(el('x', el('own'), 'button'))).toBe(false);
  });
});

describe('the board and the Misfit pile have voices', () => {
  const heard = (a: Game, b: Game) => ids(partySounds(at(a), at(b, 2000), TV));
  it('the standings go up: a plain sound, or the leader\'s when somebody new is at the top', () => {
    const g = table();
    expect(heard(g, { ...g, standings: { at: 1500, now: { a: 2 } } })).toContain('party.leader');                       // the first leader
    const led = { ...g, standings: { at: 1500, now: { a: 2 } } };
    expect(heard(led, { ...g, standings: { at: 9000, was: { a: 2 }, now: { a: 3, b: 1 } } })).toContain('party.board');     // same leader
    expect(heard(led, { ...g, standings: { at: 9000, was: { a: 2 }, now: { a: 2, b: 4 } } })).toContain('party.leader');    // overtaken
    expect(heard(led, led)).not.toContain('party.board');                                                               // nothing new
  });
  it('a gift going to the Misfit pile is heard once, as it goes', () => {
    const g = table();
    const piled = { ...g, gifts: { ...g.gifts, g2: { ...g.gifts!.g2, ownerId: MISFIT } } };
    expect(heard(g, piled)).toContain('party.misfit');
    expect(heard(piled, piled)).not.toContain('party.misfit');
  });
  it('they are the shared screen\'s, not a phone\'s', () => {
    for (const id of ['party.board', 'party.leader', 'party.misfit'] as const) expect(MOMENTS[id]).toBeTruthy();
    const g = table();
    expect(ids(partySounds(at(g), at({ ...g, standings: { at: 1500, now: { a: 2 } } }, 2000), phone('a')))).not.toContain('party.leader');
  });
});
