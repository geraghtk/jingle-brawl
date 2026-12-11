// The points model (sim/points.ts): whole nights with the wheel, the calls and the phone games on. Quick checks
// here; the slow one (pooled endings against games played out) is points.balance.ts.
import { describe, expect, it } from 'vitest';
import { partyScore } from '../core/scoring';
import type { Rng } from '../core/rng';
import { callsAt, MEDAL_OPTIONS, medalPoints, mvps, playNight, RANDOM_KNOCKOUT, scores, summarize, withMedals } from './points';
import type { Night, WhatIfGame } from './points';
import { EVENT_BOT, EventPool, Pool, snowboardEvent } from './points-pool';
import type { PooledEvent } from './points-pool';
import { playGame } from './simulate';
import { aggressive, passive, random, valueScaled } from './strategies';

// a few endings a game are enough to check the bookkeeping (the report and the balance file use full pools)
const pool = new Pool({ size: 3 });
const nightsOf = (players: number, seeds: number[], o: Partial<Parameters<typeof playNight>[0]> = {}): Night[] => seeds.map((seed) => playNight({ players, seed, pool, ...o }));
const SEEDS = [1, 2, 3, 4, 5, 6, 7, 8];
const total = (o: Record<string, number | undefined>) => Object.values(o).reduce((a: number, b) => a + (b || 0), 0);

describe('the chip model is untouched by the night hooks', () => {
  // Captured from simulate.ts as it stood before the hooks were added: a digest of each whole result (every seat,
  // duel and ledger line), then its duels, steps and chips left. A changed draw anywhere changes the digest.
  const fnv = (s: string) => { let h = 0x811c9dc5; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 0x01000193); } return (h >>> 0).toString(16).padStart(8, '0'); };
  const mixes = { mixed6: [aggressive(2), passive, aggressive(4), valueScaled, random, aggressive(1)], random8: Array(8).fill(random), bid4x4: Array(4).fill(aggressive(4)), scaled10: Array(10).fill(valueScaled) };
  const GOLDEN: Record<string, string> = {
  'mixed6|1|d': 'bbb706f4 6 37 51',
  'mixed6|1|e': '1e30bed1 8 46 49',
  'mixed6|7|d': 'dbc3e45e 7 34 52',
  'mixed6|7|e': '0542246f 9 39 50',
  'mixed6|42|d': '235442c0 8 35 48',
  'mixed6|42|e': '059f2d38 9 36 44',
  'mixed6|700021|d': 'f860a6ca 9 38 41',
  'mixed6|700021|e': '6807c6f0 9 38 47',
  'mixed6|100003|d': 'dca133dd 10 40 40',
  'mixed6|100003|e': 'cb235182 10 40 48',
  'random8|1|d': '878167fc 11 51 67',
  'random8|1|e': '2f1e4b15 11 51 75',
  'random8|7|d': '529ba858 10 55 69',
  'random8|7|e': '01cbabf7 10 55 72',
  'random8|42|d': '11bd2b6f 11 48 75',
  'random8|42|e': '200b0f09 11 48 83',
  'random8|700021|d': '9af56fb9 8 51 76',
  'random8|700021|e': '2f2d6b00 8 51 79',
  'random8|100003|d': 'a0900df9 10 54 71',
  'random8|100003|e': 'e90bbc11 10 54 72',
  'bid4x4|1|d': 'e46b42d1 6 33 27',
  'bid4x4|1|e': '892105f6 5 32 33',
  'bid4x4|7|d': 'f7e4e9fd 5 31 31',
  'bid4x4|7|e': '24ddc7de 5 31 34',
  'bid4x4|42|d': 'eb2523b4 5 35 30',
  'bid4x4|42|e': 'a290fb67 5 35 34',
  'bid4x4|700021|d': '54884e75 5 35 31',
  'bid4x4|700021|e': 'eb197dd0 6 37 31',
  'bid4x4|100003|d': 'e14eca9e 4 32 34',
  'bid4x4|100003|e': '86178326 4 32 35',
  'scaled10|1|d': '14bac45a 18 83 66',
  'scaled10|1|e': '39630898 18 82 73',
  'scaled10|7|d': '2e20b0bb 16 91 79',
  'scaled10|7|e': '1e9396fd 17 89 81',
  'scaled10|42|d': '64953481 14 80 80',
  'scaled10|42|e': 'fface9d5 16 79 81',
  'scaled10|700021|d': 'adeb4aae 16 85 70',
  'scaled10|700021|e': '76c86094 15 80 87',
  'scaled10|100003|d': '9a2b16ca 15 79 87',
  'scaled10|100003|e': '883ce318 15 77 90',
  };
  it('the same seeds give the same games as before the hooks', () => {
    const now: Record<string, string> = {};
    for (const [name, strategies] of Object.entries(mixes)) for (const seed of [1, 7, 42, 700021, 100003]) for (const [sn, settings] of [['d', {}], ['e', { loserDividendRule: 'everyone' as const, baseCost: 0 }]] as const) {
      const r = playGame({ strategies, seed, settings });
      now[`${name}|${seed}|${sn}`] = `${fnv(JSON.stringify(r))} ${r.duels.length} ${r.steps} ${r.ledger.end}`;
    }
    expect(now).toEqual(GOLDEN);
  });
});

describe('a whole night', () => {
  const six = nightsOf(6, SEEDS), five = nightsOf(5, SEEDS);

  it('every point is accounted for: the sources add up to each player\'s Party Score exactly', () => {
    for (const night of [...six, ...five]) for (const id of night.ids) {
      const f = night.final[id];
      expect(f.score).toBe(partyScore(f));
      expect(total(night.by[id]), `seed ${night.seed} ${id}`).toBe(f.score);
      expect(night.by[id].duel || 0).toBe(f.duelsFought);
      expect(night.by[id].call || 0).toBe(f.callPoints);
      expect(f.callPoints).toBe(f.votingWins * 0.5);   // (a table of six: half a point a call)
      expect(scores(night)[id].score).toBe(f.score);
    }
    // (and the nights are whole ones: phone games, calls and ties all came up)
    const games = new Set(six.flatMap((n) => n.duels.map((d) => d.game)));
    expect(games.size).toBeGreaterThan(5);
    expect(six.some((n) => n.ties.length > 0)).toBe(true);
    expect(total(Object.fromEntries(six.map((n, i) => [i, total(Object.fromEntries(n.ids.map((id) => [id, n.by[id].call])))])))).toBeGreaterThan(0);
  });

  it('fighting a duel is a point each: the table\'s duel points are twice its duels', () => {
    for (const night of [...six, ...five]) {
      expect(night.duels.length).toBe(night.chips.duels.length);
      expect(night.duels.length).toBeGreaterThan(0);
      expect(night.ids.reduce((s, id) => s + night.final[id].duelsFought, 0)).toBe(2 * night.duels.length);
    }
  });

  it('the chips still balance on a whole night', () => {
    for (const night of [...six, ...five]) {
      const l = night.chips.ledger;
      expect(night.chips.ended).toBe(true);
      expect(l.end).toBe(l.start - l.taxBurned - l.costsBurned + l.dividendsMinted + l.elfBonusMinted);
    }
  });

  it('accuracy 1: every call cast is right; accuracy 0: none is', () => {
    const cast = (n: Night) => n.duels.reduce((s, d) => s + d.callers.filter((c) => c.u1 < n.callRate).length, 0);
    const wins = (n: Night) => n.ids.reduce((s, id) => s + n.final[id].votingWins, 0);
    const right = nightsOf(6, SEEDS, { accuracy: 1 }), wrong = nightsOf(6, SEEDS, { accuracy: 0 }), silent = nightsOf(6, SEEDS, { callRate: 0 });
    for (const n of right) { expect(cast(n)).toBeGreaterThan(0); expect(wins(n)).toBe(cast(n)); }
    for (const n of wrong) { expect(cast(n)).toBeGreaterThan(0); expect(wins(n)).toBe(0); }
    for (const n of silent) { expect(cast(n)).toBe(0); expect(wins(n)).toBe(0); }
    // a duelist never calls their own duel
    for (const n of right) for (const d of n.duels) for (const c of d.callers) expect(d.duelists).not.toContain(c.id);
  });

  it('calls worked out afresh for a rate and accuracy equal a night played with them (nothing else moves)', () => {
    const base = nightsOf(6, SEEDS);
    for (const [callRate, accuracy] of [[1, 0.75], [0.6, 0.5], [0.85, 1]]) {
      const played = nightsOf(6, SEEDS, { callRate, accuracy });
      played.forEach((n, i) => {
        expect(callsAt(base[i], callRate, accuracy)).toEqual(Object.fromEntries(n.ids.map((id) => [id, n.final[id].votingWins])));
        expect(scores(base[i], { calls: { rate: callRate, accuracy } })).toEqual(scores(n));
        expect(n.duels.map((d) => [d.kind, d.game, d.winner])).toEqual(base[i].duels.map((d) => [d.kind, d.game, d.winner]));
      });
    }
  });

  it('the same seed gives the same night, another seed another', () => {
    const again = nightsOf(6, SEEDS);
    expect(again).toEqual(six);
    expect(six[0].final).not.toEqual(six[1].final);
  });

  it('a bot filling in on a short team is never paid, and its seat costs no player a point', () => {
    const withBot = five.flatMap((n) => n.arenas.map((a) => ({ n, a }))).filter(({ a }) => a.bot);
    expect(withBot.length).toBeGreaterThan(3);
    expect(withBot.some(({ a }) => a.botRecommended > 0)).toBe(true);      // it was on a winning team: the game recommended it a point
    for (const { n, a } of withBot) {
      expect(a.participants).toContain(a.bot);
      expect(n.ids).not.toContain(a.bot);
      expect(Object.keys(a.rewards)).not.toContain(a.bot);
      expect(Object.keys(n.final)).toEqual(n.ids);
    }
    // what the games' results recommended to people at the table is what the table was paid, to the point
    for (const n of five) {
      const recommended = n.arenas.reduce((s, a) => s + total(a.rewards), 0);
      const paid = n.ids.reduce((s, id) => s + total(Object.fromEntries(Object.entries(n.by[id]).filter(([k]) => k.startsWith('game:') && !['game:whack_elf', 'game:sketch_off'].includes(k)))), 0);
      expect(paid).toBe(recommended);
    }
  });

  it('a duel nobody may call (and no room game) still pays its duelists a point each and nobody else', () => {
    const quiet = nightsOf(6, [1, 2, 3], { callRate: 0, settings: { duelTableGames: 'off' } });
    for (const n of quiet) for (const id of n.ids) expect(Object.keys(n.by[id]).filter((k) => k !== 'duel' && !['game:whack_elf'].includes(k))).toEqual([]);
  });
});

describe('the what-if seam', () => {
  const whatIf = RANDOM_KNOCKOUT;
  const MORE = Array.from({ length: 20 }, (_, k) => k + 1);   // the game is one of fifteen on the wheel
  const base = nightsOf(6, MORE, { whatIf });

  it('the game comes up on the real wheel, pays nothing by itself, and its winner takes the duel', () => {
    const events = base.flatMap((n) => n.whatIfs.map((e) => ({ n, e })));
    expect(events.length).toBeGreaterThan(2);
    for (const { n, e } of events) {
      const d = n.duels[e.duel];
      expect(d.game).toBe('whatif');
      expect(d.winner).toBe(e.winnerDuelist);
      expect(d.paid).toEqual({});
      expect(e.podium.length).toBe(3);
      expect(new Set(e.podium).size).toBe(3);
      for (const id of e.podium) expect(e.participants).toContain(id);
      expect(e.teamMembers).toContain(e.winnerDuelist);
      expect(e.teams[0][0]).toBe(d.duelists[0]);
      expect(e.teams[1][0]).toBe(d.duelists[1]);
    }
  });

  it('a medal table laid over a night equals a night played with that table paid in', () => {
    for (const option of [MEDAL_OPTIONS[0], MEDAL_OPTIONS[3], MEDAL_OPTIONS[7]]) {
      const paid = nightsOf(6, MORE, { whatIf, pay: option });
      let medals = 0;
      paid.forEach((n, i) => {
        const laid = withMedals(base[i], option);
        for (const id of n.ids) {
          expect(laid[id].score, `${option.label} seed ${n.seed} ${id}`).toBe(n.final[id].score);
          expect(laid[id].game).toBe(n.final[id].partyPoints);
          medals += n.by[id]['game:whatif'] || 0;
        }
        expect(mvps(laid)).toEqual(mvps(scores(n)));
        expect(n.duels.map((d) => [d.game, d.winner])).toEqual(base[i].duels.map((d) => [d.game, d.winner]));   // points change nobody's play
      });
      expect(medals).toBe(base.reduce((s, n) => s + n.whatIfs.reduce((m, e) => m + total(medalPoints(e, option)), 0), 0));
      expect(medals).toBeGreaterThan(0);
    }
  });

  it('another outcome generator plugs in, and only its own dice move', () => {
    const seen: { participants: string[]; teams: [string[], string[]] }[] = [];
    const first: WhatIfGame = { name: whatIf.name, generate: (participants, teams, rng: Rng) => { rng(); seen.push({ participants, teams }); return { winnerDuelist: teams[0][0], podium: participants.slice(0, 3), teamMembers: teams[0] }; } };
    const plugged = nightsOf(6, MORE, { whatIf: first });
    expect(seen.length).toBeGreaterThan(2);
    for (const s of seen) { expect(s.participants.slice(0, 2)).toEqual([s.teams[0][0], s.teams[1][0]]); expect([...s.teams[0], ...s.teams[1]].sort()).toEqual([...s.participants].sort()); }
    for (const n of plugged) for (const e of n.whatIfs) expect(n.duels[e.duel].winner).toBe(n.duels[e.duel].duelists[0]);
    // up to the first time it comes up, the night is the random knockout's night
    plugged.forEach((n, i) => {
      const at = n.whatIfs[0]?.duel ?? n.duels.length;
      expect(n.duels.slice(0, at).map((d) => [d.game, d.winner, d.callers])).toEqual(base[i].duels.slice(0, at).map((d) => [d.game, d.winner, d.callers]));
    });
  });
});

describe('the snowboard event, from real simulated events', () => {
  // two real events a field are enough for the bookkeeping (the report keeps a full pool)
  const events = new EventPool({ size: 2 });
  const whatIf = snowboardEvent(events);
  const MORE = Array.from({ length: 24 }, (_, k) => k + 1);
  const five = nightsOf(5, MORE, { whatIf });
  const all = five.flatMap((n) => n.whatIfs.map((e) => ({ n, e })));

  it('is the real game, simulated: a field is played once and kept, and a team one short rides with a bot', () => {
    expect(all.length).toBeGreaterThan(2);
    expect(events.keys()).toEqual(['north_pole_snowboard_cross|3v3|bot']);
    expect(events.stuck).toEqual({});
    const kept = events.all({ a: 3, b: 3, bot: true });
    expect(kept).toHaveLength(2);
    for (const k of kept) { expect(k.podium).toHaveLength(3); expect(['A', 'B', null]).toContain(k.winnerTeam); }
    expect(events.all({ a: 3, b: 3, bot: true })).toBe(kept);
  });

  it('the winner is one of the two duelists, and the podium is people in the event or the bot', () => {
    for (const { n, e } of all) {
      const d = n.duels[e.duel];
      expect(d.game).toBe('whatif');
      expect(d.duelists).toContain(e.winnerDuelist);
      expect(d.winner).toBe(e.winnerDuelist);
      expect(d.by).toBe(e.hostDecided ? 'host' : 'game');
      expect(d.paid).toEqual({});
      expect(e.bot).toBe(EVENT_BOT);
      expect(e.participants).toHaveLength(5);
      expect(e.podium).toHaveLength(3);
      expect(new Set(e.podium).size).toBe(3);
      for (const id of e.podium) expect([...e.participants, EVENT_BOT]).toContain(id);
      // the winning team is one of the two as dealt, its people only
      const team = e.teams.find((t) => t[0] === e.winnerDuelist)!;
      expect(e.teamMembers).toEqual(e.hostDecided ? [] : team);
      // (gold rode for the team that won)
      if (!e.hostDecided && e.podium[0] !== EVENT_BOT) expect(team).toContain(e.podium[0]);
    }
  });

  // one event each way by hand, through the generator's own mapping: the pool is put in place of the simulated one
  const fixed = (one: PooledEvent) => { const p = new EventPool({ size: 1 }); p.all = () => [one]; return p.generate; };
  const dice = () => { let k = 0; return () => ((k += 1) * 0.37) % 1; };
  const teams5: [string[], string[]] = [['p0', 'p2'], ['p1', 'p3', 'p4']], everyone = ['p0', 'p1', 'p2', 'p3', 'p4'];

  it('a bot is never paid: its medal goes to nobody, and its team\'s point only to the people', () => {
    // the short team (p0's) is the pool's team B, and its last seat is the bot
    const out = fixed({ winnerTeam: 'B', podium: ['b3', 'a1', 'b1'] })(everyone, teams5, dice());
    expect(out).toEqual({ winnerDuelist: 'p0', podium: [EVENT_BOT, 'p1', 'p0'], teamMembers: ['p0', 'p2'], bot: EVENT_BOT });
    for (const option of MEDAL_OPTIONS) {
      const paid = medalPoints(out, option);
      expect(Object.keys(paid)).not.toContain(EVENT_BOT);
      expect(total(paid)).toBe(option.ladder[1] + option.ladder[2] + 2 * option.team);    // gold is not passed down
    }
    // and in whole nights: every point paid went to somebody at the table, and a bot's medal is missing from the sum
    const option = MEDAL_OPTIONS[1];
    for (const { n, e } of all) {
      const paid = medalPoints(e, option);
      for (const id of Object.keys(paid)) expect(n.ids).toContain(id);
      const medals = e.podium.reduce((s, id, i) => s + (id === EVENT_BOT ? 0 : option.ladder[i]), 0);
      expect(total(paid)).toBe(medals + e.teamMembers.length * option.team);
    }
    expect(summarize(five, { medals: option }).bySource['game:whatif'] * five.length * 5).toBeCloseTo(all.reduce((s, { e }) => s + total(medalPoints(e, option)), 0), 9);
  });

  it('even teams ride with no bot, and a final dead level between the teams is the host\'s coin and pays no team', () => {
    const teams6: [string[], string[]] = [['p0', 'p2', 'p4'], ['p1', 'p3', 'p5']];
    const six = [...everyone, 'p5'];
    const won = fixed({ winnerTeam: 'A', podium: ['a1', 'a2', 'b1'] })(six, teams6, dice());
    expect(won.bot).toBeUndefined();
    expect(['p0', 'p1']).toContain(won.winnerDuelist);
    expect(won.podium[0]).toBe(won.winnerDuelist);                                     // the captain's seat is the captain
    expect(won.teamMembers).toEqual(teams6.find((t) => t[0] === won.winnerDuelist));
    expect(won.teamMembers).toContain(won.podium[1]);                                   // a crew stays on its own team
    const level = fixed({ winnerTeam: null, podium: ['a1', 'b1', 'a2'] })(six, teams6, dice());
    expect(level.hostDecided).toBe(true);
    expect(['p0', 'p1']).toContain(level.winnerDuelist);
    expect(level.teamMembers).toEqual([]);
    expect(level.podium).toHaveLength(3);
  });

  it('the same seed gives the same events, another seed another', () => {
    const again = nightsOf(5, MORE, { whatIf: snowboardEvent(new EventPool({ size: 2 })) });
    expect(again.map((n) => n.whatIfs)).toEqual(five.map((n) => n.whatIfs));
    expect(again).toEqual(five);
    expect(new Set(all.map(({ e }) => JSON.stringify([e.podium, e.winnerDuelist]))).size).toBeGreaterThan(1);
  });

  it('a medal table laid over the real event\'s nights equals nights played with that table paid in', () => {
    for (const option of [MEDAL_OPTIONS[1], MEDAL_OPTIONS[7]]) {
      const paid = nightsOf(5, MORE, { whatIf, pay: option });
      let medals = 0;
      paid.forEach((n, i) => {
        const laid = withMedals(five[i], option);
        for (const id of n.ids) {
          expect(laid[id].score, `${option.label} seed ${n.seed} ${id}`).toBe(n.final[id].score);
          medals += n.by[id]['game:whatif'] || 0;
        }
        expect(Object.keys(n.final)).toEqual(n.ids);                                    // the bot is nobody at the table
        expect(n.whatIfs).toEqual(five[i].whatIfs);
      });
      expect(medals).toBe(all.reduce((s, { e }) => s + total(medalPoints(e, option)), 0));
      expect(medals).toBeGreaterThan(0);
    }
  });
});

describe('reading nights', () => {
  it('the summary\'s sources add up to the mean Party Score', () => {
    const nights = nightsOf(6, SEEDS);
    const s = summarize(nights);
    const meanScore = nights.reduce((a, n) => a + n.ids.reduce((b, id) => b + n.final[id].score, 0), 0) / (nights.length * 6);
    expect(s.total).toBeCloseTo(meanScore, 9);
    expect(s.bySource.duel).toBeCloseTo((2 * s.duels) / 6, 9);
  });
});
