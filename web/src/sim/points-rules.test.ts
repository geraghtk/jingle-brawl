// Pricing a night again under other reward rules (sim/points-rules.ts) and judging the rules (sim/points-rebalance.ts).
// Where the engine can play the rule, the pricing is held to a night played with it; where it cannot (the rule does
// not exist yet), to the night's own records worked out another way, or to a night written out by hand.
import { describe, expect, it } from 'vitest';
import { placeRewards } from '../core/minigames/scoring';
import { PEOPLE, TABLES } from './arena-sim';
import { callsAt, mvps, playNight, scores, sourcesOf, summarize, topThree } from './points';
import type { ArenaRecord, DuelRecord, Night } from './points';
import { EventPool, Pool } from './points-pool';
import type { EventKey } from './points-pool';
import { callFactor, callsKind, drift, judge, measure, mvpByCalls, option, OPTIONS, packages, quick, rulesWith, sweep, TARGET } from './points-rebalance';
import { gameLines, LADDER, paidCalls, TODAY } from './points-rules';
import type { Rules } from './points-rules';

const pool = new Pool({ size: 3 });
const nightsOf = (players: number, seeds: number[], o: Partial<Parameters<typeof playNight>[0]> = {}): Night[] => seeds.map((seed) => playNight({ players, seed, pool, ...o }));
const SEEDS = [1, 2, 3, 4, 5, 6, 7, 8];
const six = nightsOf(6, SEEDS), five = nightsOf(5, SEEDS.slice(0, 4)), ten = nightsOf(10, SEEDS);
const every = [...six, ...five, ...ten];
const total = (o: Record<string, number | undefined>) => Object.values(o).reduce((a: number, b) => a + (b || 0), 0);
const rules = (change: Partial<Rules>): Rules => ({ ...TODAY, ...change });
const gamePoints = (night: Night, r: Rules) => gameLines(night, r).reduce((s, l) => s + l.points, 0);
const callPoints = (night: Night, r: Rules) => total(Object.fromEntries(night.ids.map((id) => [id, sourcesOf(night, { rules: r })[id].call])));
const duelPoints = (night: Night, r: Rules) => total(Object.fromEntries(night.ids.map((id) => [id, sourcesOf(night, { rules: r })[id].duel])));

/** A night written out by hand: only what the pricing reads. */
function byHand(o: { players: number; duels?: Partial<DuelRecord>[]; lines?: Night['lines']; arenas?: Partial<ArenaRecord>[]; parties?: Night['parties'] }): Night {
  const ids = Array.from({ length: o.players }, (_, i) => `p${i}`);
  const duels = (o.duels || []).map((d, index) => ({ index, kind: 'sealed', game: 'room', duelists: ['p0', 'p1'], winner: 'p0', by: 'room', rounds: 1, callers: [], paid: {}, players: [], ...d }) as DuelRecord);
  const arenas = (o.arenas || []).map((a) => ({ duel: 0, use: 'duel', gameId: 'reindeer_ring_toss', kind: 'place', duelists: null, scores: {}, settled: true, mode: 'party_with_duelists', round: 1, participants: ids, bot: null, botRecommended: 0, status: 'resolved', rewards: {}, levelExtra: 0, ...a }) as ArenaRecord);
  return { seed: 0, ids, final: {}, by: {}, kinds: {}, duels, ties: [], arenas, parties: o.parties || [], lines: o.lines || [], whatIfs: [], callRate: 1, accuracy: 0.9, chips: null as unknown as Night['chips'] };
}
/** A caller who calls and is right (draws under any rate and accuracy), or is wrong. */
const right = (id: string) => ({ id, u1: 0, u2: 0 }), wrong = (id: string) => ({ id, u1: 0, u2: 0.99 });

describe('what a night keeps for pricing it again', () => {
  it('every payment of game points is a line, and the lines are each player\'s game points exactly', () => {
    for (const night of every) {
      const sums: Record<string, Record<string, number>> = Object.fromEntries(night.ids.map((id) => [id, {}]));
      for (const l of night.lines) sums[l.id][`game:${l.game}`] = (sums[l.id][`game:${l.game}`] || 0) + l.points;
      for (const id of night.ids) expect(sums[id], `seed ${night.seed} ${id}`).toEqual(Object.fromEntries(Object.entries(night.by[id]).filter(([k]) => k.startsWith('game:'))));
      for (const l of night.lines) {
        expect(l.kind).toBe(night.kinds[l.game]);
        if (l.use === 'duel') expect(l.duelist).toBe(night.duels[l.at].duelists.includes(l.id));
        else expect(night.ties[l.at]).toBeDefined();
      }
    }
    expect(ten.some((n) => n.lines.some((l) => l.round > 1))).toBe(true);        // a series paid more than one round
    expect(six.some((n) => n.lines.some((l) => l.duelist))).toBe(true);
  });

  it('a duel knows who played in its game: nobody in the room, its game\'s players on the phones', () => {
    for (const night of every) for (const d of night.duels) {
      if (d.game === 'room') { expect(d.players).toEqual([]); continue; }
      const inArena = night.arenas.filter((a) => a.use === 'duel' && a.duel === d.index).flatMap((a) => a.participants).filter((id) => night.ids.includes(id));
      if (inArena.length) expect([...d.players].sort()).toEqual([...new Set(inArena)].sort());
      else expect(d.players.length).toBeGreaterThan(2);                            // Whack-an-Elf, Sketch-Off: the table
      for (const id of d.duelists) expect(d.players).toContain(id);
      for (const id of Object.keys(d.paid)) expect(d.players).toContain(id);      // whoever a game paid was in it
    }
  });
});

describe('today\'s rules, priced again', () => {
  it('give exactly the engine\'s points, source by source', () => {
    for (const night of every) {
      expect(sourcesOf(night, { rules: TODAY }), `seed ${night.seed}`).toEqual(night.by);
      expect(scores(night, { rules: TODAY })).toEqual(scores(night));
      for (const id of night.ids) expect(scores(night, { rules: TODAY })[id].score).toBe(night.final[id].score);
      expect(gameLines(night, TODAY)).toBe(night.lines);
    }
    expect(summarize(ten, { rules: TODAY }).bySource).toEqual(summarize(ten).bySource);
    expect(rulesWith([])).toEqual(expect.objectContaining({ callCap: null, series: 'every', ringTie: false, duelistPlaces: 'asNow', reprisalStarter: true, winBonus: 0 }));
  });

  it('with another call rate and accuracy equal a night played with them', () => {
    for (const [callRate, accuracy] of [[1, 0.75], [0.6, 0.5]]) {
      const played = nightsOf(6, SEEDS, { callRate, accuracy });
      played.forEach((n, i) => {
        expect(scores(six[i], { rules: TODAY, calls: { rate: callRate, accuracy } })).toEqual(scores(n));
        expect(sourcesOf(six[i], { rules: TODAY, calls: { rate: callRate, accuracy } })).toEqual(n.by);
      });
    }
  });

  it('the place points the model would pay are the ones the engine paid: Ring Toss from its scores, a party game from its ranking', () => {
    let rings = 0, parties = 0;
    for (const night of every) {
      for (const a of night.arenas) {
        if (a.gameId !== 'reindeer_ring_toss' || a.mode !== 'party_with_duelists' || !a.settled) continue;
        rings += 1;
        const paid = Object.fromEntries(placeRewards(a.scores, a.participants.filter((id) => !a.duelists!.includes(id)), LADDER, '').map((r) => [r.playerId, r.points]));
        expect(paid, `seed ${night.seed}`).toEqual(a.rewards);
      }
      for (const p of night.parties) {
        parties += 1;
        const paid = Object.fromEntries(p.ranking.filter((id) => (p.scoreOf[id] ?? 0) > 0).slice(0, 3).map((id, i) => [id, LADDER[i]]));
        const lines = Object.fromEntries(night.lines.filter((l) => l.use === p.use && l.at === p.at && l.game === p.type).map((l) => [l.id, l.points]));
        expect(lines, `seed ${night.seed} ${p.type}`).toEqual(paid);
      }
    }
    expect(rings).toBeGreaterThan(3);
    expect(parties).toBeGreaterThan(10);
  });
});

describe('calls', () => {
  it('half a point: a call is worth half, nothing is rounded, and a half ranks between the whole numbers', () => {
    const half = rules({ call: () => 0.5 });
    for (const night of every) for (const id of night.ids) {
      const now = scores(night)[id], then = scores(night, { rules: half })[id];
      expect(then.calls).toBe(now.calls / 2);
      expect(then.score).toBe(now.score - now.calls / 2);
      expect([then.game, then.duels]).toEqual([now.game, now.duels]);
    }
    expect(every.some((n) => n.ids.some((id) => scores(n, { rules: half })[id].score % 1 === 0.5))).toBe(true);
    // by hand: three duels among p0, p1 and p3 (2 points each for fighting); p2 calls all three right and has 1 game point
    const callers = [right('p2')];
    const night = byHand({
      players: 4, duels: [{ duelists: ['p0', 'p1'], callers }, { duelists: ['p0', 'p3'], callers }, { duelists: ['p1', 'p3'], winner: 'p1', callers: [...callers, wrong('p0')] }],
      lines: [{ use: 'duel', at: 0, game: 'whack_elf', kind: 'place', round: 1, id: 'p2', points: 1, duelist: false }],
    });
    const l = scores(night, { rules: half });
    expect(night.ids.map((id) => l[id].score)).toEqual([2, 2, 2.5, 2]);
    expect(mvps(l)).toEqual(['p2']);                                                                      // 2.5 beats 2
    expect(night.ids.map((id) => scores(night, { rules: TODAY })[id].score)).toEqual([2, 2, 4, 2]);         // a whole point each
    const noGames = scores(night, { rules: half, without: (x) => x.startsWith('game:') });
    expect(noGames.p2.score).toBe(1.5);                                                                    // and 1.5 loses to 2
    expect(mvps(noGames)).toEqual(['p0', 'p1', 'p3']);
    expect(topThree(noGames)).toEqual(['p0', 'p1', 'p3']);
  });

  it('a call\'s worth can follow the table\'s size', () => {
    const stepped = rulesWith([option('half9')]), two = rulesWith([option('half9quarter13')]);
    expect([6, 8, 9, 12, 13, 15].map(stepped.call)).toEqual([1, 1, 0.5, 0.5, 0.5, 0.5]);
    expect([6, 8, 9, 12, 13, 15].map(two.call)).toEqual([1, 1, 0.5, 0.5, 0.25, 0.25]);
    for (const night of six) expect(sourcesOf(night, { rules: stepped })).toEqual(night.by);
    for (const night of ten) expect(callPoints(night, stepped)).toBe(callPoints(night, TODAY) / 2);
  });

  it('a cap pays a player at most that many correct calls a night, and no other point moves', () => {
    for (const cap of [0, 2, 3, 99]) for (const night of every) {
      const capped = scores(night, { rules: rules({ callCap: cap }) });
      for (const id of night.ids) {
        expect(capped[id].calls).toBe(Math.min(night.final[id].votingWins, cap));
        expect([capped[id].game, capped[id].duels]).toEqual([scores(night)[id].game, scores(night)[id].duels]);
      }
    }
    expect(ten.some((n) => n.ids.some((id) => n.final[id].votingWins > 3))).toBe(true);
    // with half points the cap counts calls, not points
    const night = byHand({ players: 3, duels: [1, 2, 3, 4].map(() => ({ callers: [right('p2')] })) });
    expect(scores(night, { rules: rules({ callCap: 3, call: () => 0.5 }) }).p2.calls).toBe(1.5);
  });

  it('only while watching: a call pays nobody who played in that duel\'s game', () => {
    const watching = rules({ callWatchingOnly: true });
    let fewer = 0;
    for (const night of every) {
      const paid = paidCalls(night, watching, night.callRate, night.accuracy), all = callsAt(night, night.callRate, night.accuracy);
      const expected: Record<string, number> = Object.fromEntries(night.ids.map((id) => [id, 0]));
      for (const d of night.duels) for (const c of d.callers) {
        if (c.u1 >= night.callRate || c.u2 >= night.accuracy) continue;
        const played = d.game !== 'room' && (night.arenas.some((a) => a.use === 'duel' && a.duel === d.index && a.participants.includes(c.id)) || night.parties.some((p) => p.use === 'duel' && p.at === d.index && p.ranking.includes(c.id)));
        if (!played) expected[c.id] += 1;
      }
      expect(paid, `seed ${night.seed}`).toEqual(expected);
      for (const id of night.ids) { expect(paid[id]).toBeLessThanOrEqual(all[id]); fewer += all[id] - paid[id]; }
      // a night of room duels only: every call is made watching
      if (night.duels.every((d) => d.game === 'room')) expect(paid).toEqual(all);
    }
    expect(fewer).toBeGreaterThan(10);
    const night = byHand({ players: 4, duels: [{ game: 'mecha', players: ['p0', 'p1', 'p2'], callers: [right('p2'), right('p3')] }, { callers: [right('p2'), wrong('p3')] }] });
    expect(paidCalls(night, watching, 1, 0.9)).toEqual({ p0: 0, p1: 0, p2: 1, p3: 1 });
    expect(paidCalls(night, TODAY, 1, 0.9)).toEqual({ p0: 0, p1: 0, p2: 2, p3: 1 });
  });
});

describe('games', () => {
  it('a team series that pays only its deciding round pays that round\'s winning team and nothing for the rounds before', () => {
    const deciding = rules({ series: 'deciding' });
    let series = 0;
    for (const night of ten) {
      let dropped = 0;
      for (const d of night.duels) {
        const rounds = night.arenas.filter((a) => a.use === 'duel' && a.duel === d.index && a.kind === 'team');
        if (rounds.length < 2) continue;
        series += 1;
        expect(d.rounds).toBe(rounds.length);
        const last = rounds[rounds.length - 1];
        const kept = Object.fromEntries(gameLines(night, deciding).filter((l) => l.use === 'duel' && l.at === d.index).map((l) => [l.id, l.points]));
        expect(kept, `seed ${night.seed} duel ${d.index}`).toEqual(last.rewards);
        if (d.by === 'game') expect(Object.keys(kept)).toContain(d.winner);          // the round that decides it is the winner's
        dropped += rounds.slice(0, -1).reduce((s, a) => s + total(a.rewards), 0);
      }
      expect(gamePoints(night, deciding)).toBe(gamePoints(night, TODAY) - dropped);
      expect(callPoints(night, deciding)).toBe(callPoints(night, TODAY));
    }
    expect(series).toBeGreaterThan(3);
    // a table of eight or fewer has no series: nothing changes
    for (const night of six) expect(sourcesOf(night, { rules: deciding })).toEqual(night.by);
  });

  it('Ring Toss settling a tie of three or more pays 3 / 2 / 1 by score, level scores alike, and only there', () => {
    const tie = rules({ ringTie: true });
    const many = [...ten, ...nightsOf(10, [9, 10, 11, 12, 13, 14, 15, 16])];
    let seen = 0;
    for (const night of many) {
      let added = 0;
      for (const a of night.arenas) {
        if (a.use !== 'tie' || a.mode !== 'free_for_all') continue;
        seen += 1;
        expect(a.rewards).toEqual({});                                               // today it pays nothing
        expect(night.ties[a.tie!].tied).toBeGreaterThan(2);
        added += placeRewards(a.scores, a.participants, LADDER, '').reduce((s, r) => s + r.points, 0);
      }
      expect(gamePoints(night, tie)).toBe(gamePoints(night, TODAY) + added);
      expect(duelPoints(night, tie)).toBe(duelPoints(night, TODAY));
    }
    expect(seen).toBeGreaterThan(2);
    // by hand: four tied, scores 5, 5, 3, 0: two level firsts take 3 each, the third place 1 (Ring Toss's own rule), no score no point
    const night = byHand({ players: 4, arenas: [{ use: 'tie', tie: 0, mode: 'free_for_all', scores: { p0: 5, p1: 5, p2: 3, p3: 0 } }] });
    expect(sourcesOf(night, { rules: tie })).toEqual({ p0: { 'game:reindeer_ring_toss': 3 }, p1: { 'game:reindeer_ring_toss': 3 }, p2: { 'game:reindeer_ring_toss': 1 }, p3: {} });
    expect(sourcesOf(night, { rules: TODAY })).toEqual({ p0: {}, p1: {}, p2: {}, p3: {} });
    // a tie the game could not decide was played again as Whack-an-Elf: its points are not paid
    const undecided = byHand({ players: 4, arenas: [{ use: 'tie', tie: 0, mode: 'free_for_all', settled: false, scores: { p0: 5, p1: 5, p2: 3, p3: 0 } }] });
    expect(gameLines(undecided, tie)).toEqual([]);
  });

  it('no placing game pays a duelist: the places go to the next best, and a tied bid\'s game is left alone', () => {
    const none = rules({ duelistPlaces: 'none' });
    let moved = 0;
    for (const night of every) {
      const lines = gameLines(night, none);
      for (const p of night.parties) {
        const now = night.lines.filter((l) => l.use === p.use && l.at === p.at && l.game === p.type), then = lines.filter((l) => l.use === p.use && l.at === p.at && l.game === p.type);
        if (p.use === 'tie') { expect(then).toEqual(now); continue; }
        const duelists = night.duels[p.at].duelists;
        for (const l of then) expect(duelists).not.toContain(l.id);
        const rest = p.ranking.filter((id) => (p.scoreOf[id] ?? 0) > 0 && !duelists.includes(id));
        expect(then.map((l) => [l.id, l.points])).toEqual(rest.slice(0, 3).map((id, i) => [id, LADDER[i]]));
        if (now.some((l) => l.duelist)) moved += 1;
      }
      // every other game's lines are as they were
      const other = (l: { game: string; use: string }) => l.use === 'tie' || !['whack_elf', 'sketch_off'].includes(l.game);
      expect(lines.filter(other)).toEqual(night.lines.filter(other).map((l) => expect.objectContaining({ id: l.id, points: l.points, game: l.game })));
    }
    expect(moved).toBeGreaterThan(3);
    // by hand: the duelists p0 and p1 came first and third; the places pass to p2, p3, p4
    const night = byHand({
      players: 5, duels: [{ game: 'whack_elf', players: ['p0', 'p1', 'p2', 'p3', 'p4'] }],
      parties: [{ use: 'duel', at: 0, type: 'whack_elf', ranking: ['p0', 'p2', 'p1', 'p3', 'p4'], scoreOf: { p0: 9, p2: 8, p1: 7, p3: 6, p4: 0 }, prize: 'points_chips' }],
      lines: [['p0', 3], ['p2', 2], ['p1', 1]].map(([id, points]) => ({ use: 'duel' as const, at: 0, game: 'whack_elf', kind: 'place' as const, round: 1, id: id as string, points: points as number, duelist: id !== 'p2' })),
    });
    expect(sourcesOf(night, { rules: none })).toEqual({ p0: { duel: 1 }, p1: { duel: 1 }, p2: { 'game:whack_elf': 3 }, p3: { 'game:whack_elf': 2 }, p4: {} });   // no score, no point
  });

  it('every placing game pays a duelist: Ring Toss places the two with everyone else', () => {
    const all = rules({ duelistPlaces: 'all' });
    let toDuelists = 0;
    for (const night of every) {
      const lines = gameLines(night, all);
      for (const a of night.arenas) {
        if (a.gameId !== 'reindeer_ring_toss' || a.mode !== 'party_with_duelists' || !a.settled) continue;
        const at = a.use === 'duel' ? a.duel : a.tie!;
        const then = Object.fromEntries(lines.filter((l) => l.use === a.use && l.at === at && l.game === a.gameId).map((l) => [l.id, l.points]));
        expect(then, `seed ${night.seed}`).toEqual(Object.fromEntries(placeRewards(a.scores, a.participants, LADDER, '').map((r) => [r.playerId, r.points])));
        toDuelists += a.duelists!.reduce((s, id) => s + (then[id] || 0), 0);
      }
      // Whack-an-Elf, Sketch-Off, the Gremlin and the team games are as they were
      const other = (l: { game: string }) => l.game !== 'reindeer_ring_toss';
      expect(lines.filter(other).map((l) => [l.id, l.game, l.points])).toEqual(night.lines.filter(other).map((l) => [l.id, l.game, l.points]));
    }
    expect(toDuelists).toBeGreaterThan(3);
  });
});

describe('fighting', () => {
  it('no point for starting a Reprisal: the one who started it goes without, their opponent does not', () => {
    const none = rules({ reprisalStarter: false });
    let reprisals = 0;
    for (const night of every) {
      const then = sourcesOf(night, { rules: none });
      for (const id of night.ids) {
        const started = night.duels.filter((d) => d.kind === 'reprisal' && d.duelists[0] === id).length;
        reprisals += started;
        expect(then[id].duel || 0).toBe(night.final[id].duelsFought - started);
      }
    }
    expect(reprisals).toBeGreaterThan(10);
    expect(six[0].chips.reprisals).toBeGreaterThanOrEqual(six[0].duels.filter((d) => d.kind === 'reprisal').length);
  });

  it('a win bonus goes to each duel\'s winner, on top of the point for fighting', () => {
    const bonus = rules({ winBonus: 1 });
    for (const night of every) {
      const then = sourcesOf(night, { rules: bonus });
      for (const id of night.ids) expect(then[id].duel || 0).toBe(night.final[id].duelsFought + night.duels.filter((d) => d.winner === id).length);
      expect(duelPoints(night, bonus)).toBe(3 * night.duels.length);
    }
  });
});

describe('judging rules', () => {
  it('the packages are today\'s rules and every choice of at most one change of a kind', () => {
    const all = packages(OPTIONS, 3);
    expect(all[0]).toEqual([]);
    for (const p of all) { expect(p.length).toBeLessThanOrEqual(3); expect(new Set(p.map((o) => o.dimension)).size).toBe(p.length); }
    expect(all.filter((p) => p.length === 1)).toHaveLength(OPTIONS.length);
    expect(new Set(all.map((p) => p.map((o) => o.key).join('+'))).size).toBe(all.length);
    expect(new Set(OPTIONS.map((o) => o.key)).size).toBe(OPTIONS.length);
    const both = rulesWith([option('cap3'), option('once')]);
    expect([both.callCap, both.series, both.ringTie]).toEqual([3, 'deciding', false]);
    expect([callsKind([]), callsKind([option('cap3')]), callsKind([option('half9'), option('once')]), callsKind([option('watching')])]).toEqual(['as now', 'cap', 'worth', 'watching']);
    for (const o of OPTIONS) expect(o.says).not.toContain('—');
  });

  it('the measures: shares add to one, playing is everything but calls, and the engine\'s own nights have no unpaid call', () => {
    const m = measure(ten), s = summarize(ten);
    expect(m.shares.fighting + m.shares.calls + m.shares.games).toBeCloseTo(1, 9);
    expect(m.playing).toBeCloseTo(1 - m.shares.calls, 9);
    expect(m.score).toBeCloseTo(s.total, 9);
    expect(m.points.calls).toBeCloseTo(s.bySource.call, 9);
    expect(m.unpaidCalls).toBe(0);
    expect(measure(ten, { rules: TODAY })).toEqual(m);
    expect(quick(ten)).toEqual({ score: m.score, points: m.points, shares: m.shares, playing: m.playing, byCalls: m.byCalls });
    const capped = measure(ten, { rules: rules({ callCap: 3 }) });
    expect(capped.unpaidCalls).toBeGreaterThan(0.1);
    expect(capped.shares.calls).toBeLessThan(m.shares.calls);
    expect(capped.points.games).toBeCloseTo(m.points.games, 9);
  });

  it('the best caller is the MVP over the best player: by hand', () => {
    // p2 only calls (4 right); p0 fights four times and wins nothing else: 4 points from playing, level on score
    const callers = [right('p2'), wrong('p3')];
    const night = byHand({ players: 4, duels: [{ callers }, { callers }, { callers }, { callers }, { duelists: ['p0', 'p3'], callers: [right('p2')] }] });
    const now = { rules: TODAY };
    expect(scores(night, now).p2).toEqual({ game: 0, calls: 5, duels: 0, score: 5 });
    expect(scores(night, now).p0.score).toBe(5);
    expect(mvpByCalls(night, now)).toBe(false);                                      // the MVP is shared with the best player
    expect(mvpByCalls(night, { rules: rules({ winBonus: 1 }) })).toBe(false);
    expect(mvpByCalls(night, { ...now, without: (s) => s === 'duel' })).toBe(false); // nobody has more from playing
    const more = byHand({ players: 4, duels: [...night.duels, { duelists: ['p1', 'p3'], winner: 'p1', callers: [right('p2')] }] });
    expect(mvps(scores(more, now))).toEqual(['p2']);
    expect(mvpByCalls(more, now)).toBe(true);
    expect(mvpByCalls(more, { rules: rules({ call: () => 0.5 }) })).toBe(false);
    expect(mvpByCalls(more, { rules: rules({ callCap: 3 }) })).toBe(false);
  });

  it('drift, the verdict and the call factor: by hand', () => {
    const at = (fighting: number, calls: number, games: number, byCalls = 0) => ({ shares: { fighting, calls, games }, playing: fighting + games, byCalls, points: { fighting: fighting * 10, calls: calls * 10, games: games * 10 } });
    const small = at(0.3, 0.3, 0.4);
    expect(drift(small, at(0.2, 0.4, 0.4))).toBeCloseTo(0.2, 9);
    expect(drift(small, small)).toBe(0);
    expect(judge({ 6: small, 10: at(0.25, 0.3, 0.45), 15: at(0.25, 0.35, 0.4) })).toEqual({ meets: true, fails: [], drift: { 10: expect.closeTo(0.1, 9), 15: expect.closeTo(0.1, 9) }, worstDrift: expect.closeTo(0.1, 9) });
    const bad = judge({ 6: at(0.3, 0.3, 0.4, 0.2), 10: at(0.2, 0.4, 0.4), 15: at(0.15, 0.5, 0.35) });
    expect(bad.meets).toBe(false);
    expect(bad.fails).toEqual(['MVP by calls 20% at 6', 'playing 60% at 10', 'playing 50% at 15', 'drift 40 at 15']);
    expect(TARGET.playing + TARGET.byCalls + TARGET.drift).toBeGreaterThan(0);
    // calls are 30% at the small table; at the big one 6 points of calls against 7 of everything else: half a point each keeps 30%
    const big = { points: { fighting: 3, calls: 6, games: 4 } };
    expect(callFactor(small, big)).toBeCloseTo(0.5, 9);
    expect((6 * 0.5) / (6 * 0.5 + 7)).toBeCloseTo(0.3, 9);
  });

  it('the sweep prices the same nights for every call rate and accuracy', () => {
    const swept = sweep({ 6: six, 10: ten }, TODAY);
    expect(swept).toHaveLength(9);
    for (const x of swept) expect(x.bySize[6]).toEqual(quick(six, { rules: TODAY, calls: x.calls }));
    const lo = swept.find((x) => x.calls.rate === 0.6 && x.calls.accuracy === 0.5)!, hi = swept.find((x) => x.calls.rate === 1 && x.calls.accuracy === 0.75)!;
    expect(hi.bySize[10].shares.calls).toBeGreaterThan(lo.bySize[10].shares.calls);
  });
});

describe('the snowboard pool seats its people afresh for each event', () => {
  const field: EventKey = { a: 8, b: 8, bot: true };
  const table = TABLES.family.map((n) => PEOPLE[n]);

  it('the riders are the table\'s people, the bot keeps its seat, and no seat is the same hand every time', () => {
    const events = new EventPool({ size: 1 });
    const seatings = Array.from({ length: 30 }, (_, i) => events.seated(field, i));
    for (const who of seatings) {
      expect(Object.keys(who)).toHaveLength(16);
      expect(who.b8).toBe(PEOPLE.steady);
      const people = Object.entries(who).filter(([id]) => id !== 'b8').map(([, p]) => p);
      const count = (list: unknown[], p: unknown) => list.filter((x) => x === p).length;
      for (const p of new Set(table)) expect(count(people, p)).toBe(count(Array.from({ length: 15 }, (_, j) => table[j % table.length]), p));
    }
    for (const seat of ['a1', 'b1', 'a8']) expect(new Set(seatings.map((who) => who[seat])).size, seat).toBeGreaterThan(2);
    expect(events.seated(field, 7)).toEqual(new EventPool({ size: 1 }).seated(field, 7));
    // an even field: everyone is one of the table's people
    const even = events.seated({ a: 3, b: 3, bot: false }, 0);
    expect(Object.keys(even).sort()).toEqual(['a1', 'a2', 'a3', 'b1', 'b2', 'b3']);
    const sorted = (list: unknown[]) => list.map((x) => JSON.stringify(x)).sort();
    expect(sorted(Object.values(even))).toEqual(sorted(table.slice(0, 6)));
  });

  it('the pooled events are ridden by the people seated: quick hands against slow ones win', () => {
    const events = new EventPool({ size: 4 });
    events.seated = (k) => Object.fromEntries([...Array.from({ length: k.a }, (_, i) => [`a${i + 1}`, PEOPLE.gamer]), ...Array.from({ length: k.b }, (_, i) => [`b${i + 1}`, PEOPLE.grandparent])]);
    const kept = events.all({ a: 2, b: 2, bot: false });
    expect(kept).toHaveLength(4);
    expect(kept.filter((e) => e.winnerTeam === 'A').length).toBeGreaterThanOrEqual(3);
    for (const e of kept) expect(e.podium[0][0]).toBe('a');
  });
});
