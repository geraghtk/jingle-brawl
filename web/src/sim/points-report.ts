// npm run analyze:points: whole nights on the real engine, and where every Party point came from
// (GAMES=n nights per table size, POOL=n endings kept per phone game, EVENTS=n snowboard events kept per field,
// REPORT_OUT=path to also save it,
// `-- --real N`: N nights more per size with every phone game played press by press, beside the same nights pooled;
// `-- --table KEY`: the calls table to set beside the packages in section 10, in place of the one the report picks:
// a key of LADDER_OPTIONS, with `+once` for a series that pays its deciding round, e.g. `table:321:split:1+once`).
import { writeFileSync } from 'node:fs';
import { duelAppInfo } from '../core/duelgame';
import { getDef } from '../core/minigames/registry';
import { callWorth } from '../core/scoring';
import type { Settings } from '../core/types';
import { ACCURACY, CALL_RATE, MEDAL_OPTIONS, decides, mean, medalPoints, mvps, playNights, scores, sumOf, summarize } from './points';
import type { Night, Source, WhatIfEvent } from './points';
import { EventPool, Pool, snowboardEvent } from './points-pool';
import { CALL_SWEEP, LADDERS, LADDER_OPTIONS, OPTIONS, TARGET, callFactor, callsKind, duelistHandicap, judge, measure, mvpByCalls, option, packages, quick, rulesWith, sweep, topOfCalls } from './points-rebalance';
import type { Measures, Option, Verdict } from './points-rebalance';
import { aggressive, passive, valueScaled } from './strategies';

const GAMES = Number(process.env.GAMES || 200);
const POOL = Number(process.env.POOL || 40);
const EVENTS = Number(process.env.EVENTS || 200);
const realAt = process.argv.indexOf('--real');
const REAL = realAt >= 0 ? Number(process.argv[realAt + 1]) || 20 : 0;
const tableAt = process.argv.indexOf('--table');
const TABLE_KEY = tableAt >= 0 ? process.argv[tableAt + 1] : '';
const SIZES = [6, 10, 15];
const out: string[] = [];
const say = (s = '') => { out.push(s); console.log(s); };
const t0 = Date.now();

const f1 = (x: number) => x.toFixed(1), f2 = (x: number) => x.toFixed(2), pc = (x: number) => `${Math.round(x * 100)}%`;
const row = (cells: (string | number)[]) => say(`| ${cells.join(' | ')} |`);
const head = (cells: string[]) => { row(cells); say(`|${cells.map(() => '---').join('|')}|`); };
const label = (game: string) => (game === 'room' ? 'a duel in the room' : game === 'whatif' ? SNOWBOARD.name : duelAppInfo(game)?.label ?? game);
const sourceLabel = (s: string) => (s === 'duel' ? 'fighting a duel' : s === 'call' ? 'a correct call' : label(s.slice(5)));
const isGame = (s: Source) => s.startsWith('game:');
const share = (k: number, n: number) => (n ? k / n : 0);
const isTeam = (game: string) => !!getDef(game)?.supportedModes.includes('captain_teams');

const pool = new Pool({ size: POOL });
const events = new EventPool({ size: EVENTS });
const SNOWBOARD = snowboardEvent(events);
const nightsOf = (players: number, o: { nights?: number; settings?: Settings; whatIf?: boolean; all?: 'value' | 'bid3' | 'passive'; real?: boolean } = {}) => playNights({
  players, nights: o.nights ?? GAMES, pool, settings: o.settings, real: o.real,
  ...(o.whatIf ? { whatIf: SNOWBOARD } : {}),
  ...(o.all ? { strategies: Array.from({ length: players }, () => (o.all === 'value' ? valueScaled : o.all === 'bid3' ? aggressive(3) : passive)) } : {}),
});
const base: Record<number, Night[]> = Object.fromEntries(SIZES.map((n) => [n, nightsOf(n)]));
const sums = Object.fromEntries(SIZES.map((n) => [n, summarize(base[n])]));
const gamesSeen = [...new Set(SIZES.flatMap((n) => Object.keys(sums[n].games)))].sort((a, b) => (a === 'room' ? -1 : b === 'room' ? 1 : label(a).localeCompare(label(b))));
const sourcesSeen = [...new Set(SIZES.flatMap((n) => Object.keys(sums[n].bySource)))].filter((s) => s !== 'duel' && s !== 'call').sort((a, b) => sourceLabel(a).localeCompare(sourceLabel(b)));
const cols = SIZES.map((n) => `${n} players`);

say(`# YuleDuel: the points economy (${GAMES} nights per table size; ${POOL} pooled endings per phone game)`);
say();
say('Party Score = party points + half a point per correct call (a quarter at 13 or more) + 1 per duel fought. Every number below is read off the real engine:');
say('each night is played whole (draws, bids, the wheel, calls, phone games, ties, Reprisals, the Misfit Lottery) and each');
say('player\'s three counters are compared before and after every step.');
say();
say('Assumptions:');
say('- Bidding: a mixed table (three in eight bid what a gift is worth to them, the rest bid a flat 1, 2, 3 or 4 on anything better');
say('  than what they hold, one never bids), turned by a seat each night. A table that all bid alike ties on nearly every gift,');
say('  which no real table does; the last table of section 1 shows what other tables do to the count of duels.');
say('- The duel\'s game: the wheel, even over the default list (six room duels and every phone game but AI Art Critic).');
say('  A defender who picks is taken to pick evenly.');
say('- A duel in the room is a coin. A phone game ends as one of a pool of real simulated games of that game, mode and size did');
say('  (a mixed table of simulated people), dealt onto the players at random.');
say(`- Calls: each player who may call does so ${pc(CALL_RATE)} of the time and is right ${pc(ACCURACY)} of the time (section 6 varies both).`);
say('- Nobody is better than anybody else from one duel or game to the next: no lasting skill. Real tables have some, so the');
say('  spread between first and last is understated here.');
say('- No spectator bets, no bots at the table (a bot filling in on a short team is there and is never paid), no under-16 picks,');
say('  nobody leaves. A practice round pays nothing and is not played.');
const noise = (n: number) => { const xs = base[n].flatMap((night) => night.ids.map((id) => night.final[id].score)), m = mean(xs); return 1.96 * Math.sqrt(mean(xs.map((x) => (x - m) ** 2)) / base[n].length); };
say(`- Noise (95%): a share measured over ${GAMES} nights is good to about ±${Math.round(196 * Math.sqrt(0.25 / GAMES))} points of a hundred; a player's mean Party Score to about ±${SIZES.map((n) => f2(noise(n))).join(' / ')} (${SIZES.join(' / ')} players).`);
say();

// ---- 1 ----
say('## 1. Duels in a night');
say();
head(['', ...cols]);
row(['duels', ...SIZES.map((n) => f1(sums[n].duels))]);
for (const k of ['sealed', 'yield', 'reprisal', 'gambit', 'steal', 'auction', 'nobids']) row([`of them: ${k}`, ...SIZES.map((n) => f1(sums[n].kinds[k] || 0))]);
row(['tied bids settled by a game', ...SIZES.map((n) => f1(mean(base[n].map((x) => x.ties.length))))]);
row(['of them: three or more tied', ...SIZES.map((n) => f1(mean(base[n].map((x) => x.ties.filter((t) => t.tied >= 3).length))))]);
say();
say('What the wheel lands on (share of duels):');
say();
head(['the duel is', ...cols]);
for (const g of gamesSeen) row([label(g), ...SIZES.map((n) => pc(share(sums[n].games[g] || 0, sums[n].duels)))]);
say();
say('What settles a tied bid (share of ties):');
say();
const tieGames = [...new Set(SIZES.flatMap((n) => base[n].flatMap((x) => x.ties.map((t) => t.game))))].sort((a, b) => label(a).localeCompare(label(b)));
head(['the tie\'s game', ...cols]);
for (const g of tieGames) row([label(g), ...SIZES.map((n) => { const ties = base[n].flatMap((x) => x.ties); return pc(share(ties.filter((t) => t.game === g).length, ties.length)); })]);
say();
say('Other tables (duels a night, and Party points a player a night):');
say();
head(['everyone at the table', ...cols]);
row(['the mixed table (this report)', ...SIZES.map((n) => `${f1(sums[n].duels)} duels, ${f1(sums[n].total)} points`)]);
for (const [name, all] of [['bids what the gift is worth to them', 'value'], ['bids 3', 'bid3'], ['never bids (Gambits only)', 'passive']] as const) {
  row([name, ...SIZES.map((n) => { const s = summarize(nightsOf(n, { nights: Math.max(40, Math.round(GAMES / 4)), all })); return `${f1(s.duels)} duels, ${f1(s.total)} points`; })]);
}
say();

// ---- 2 ----
say('## 2. Points a player a night, by source');
say();
head(['source', ...cols.flatMap((c) => [c, 'share'])]);
const srcRow = (name: string, get: (n: number) => number) => row([name, ...SIZES.flatMap((n) => [f2(get(n)), pc(share(get(n), sums[n].total))])]);
srcRow('fighting a duel (1 each)', (n) => sums[n].bySource.duel || 0);
srcRow('a correct call (half, a quarter at 13+)', (n) => sums[n].bySource.call || 0);
for (const s of sourcesSeen) srcRow(`${sourceLabel(s)} (${kindOf(s)})`, (n) => sums[n].bySource[s] || 0);
srcRow('all phone games', (n) => sourcesSeen.reduce((a, s) => a + (sums[n].bySource[s] || 0), 0));
srcRow('**Party Score**', (n) => sums[n].total);
say();
say('(team: a point to each member of the winning team; place: 3 / 2 / 1 by score; survive: a point for not being caught.)');
say();
function kindOf(source: string): string {
  for (const n of SIZES) for (const night of base[n]) { const k = night.kinds[source.slice(5)]; if (k) return k; }
  return '';
}

// ---- 3 ----
say('## 3. The spread');
say();
head(['', ...cols]);
row(['first place', ...SIZES.map((n) => f1(sums[n].spread.first))]);
row(['the middle of the table', ...SIZES.map((n) => f1(sums[n].spread.median))]);
row(['last place', ...SIZES.map((n) => f1(sums[n].spread.last))]);
row(['first to last', ...SIZES.map((n) => f1(sums[n].spread.firstToLast))]);
row(['first to the middle', ...SIZES.map((n) => f1(sums[n].spread.firstToMedian))]);
row(['the MVP is shared', ...SIZES.map((n) => pc(sums[n].spread.sharedMvp))]);
say();

// ---- 4 ----
say('## 4. What decides the result');
say('Take one source away from everybody and see whether the MVP changes, and whether the top three do.');
say();
head(['without', ...cols.flatMap((c) => [`${c}: MVP changes`, 'top three change'])]);
const dec = (name: string, without: (s: Source) => boolean) => row([name, ...SIZES.flatMap((n) => { const d = decides(base[n], without); return [pc(d.mvp), pc(d.top3)]; })]);
dec('the point for fighting a duel', (s) => s === 'duel');
dec('correct calls', (s) => s === 'call');
dec('all phone games\' points', isGame);
for (const s of sourcesSeen) dec(`${sourceLabel(s)}'s points`, (x) => x === s);
say();

// ---- 5 ----
say('## 5. Playing against watching');
say();
head(['a player a night', ...cols.flatMap((c) => [c, 'share'])]);
srcRow('for fighting duels', (n) => sums[n].bySource.duel || 0);
srcRow('for playing phone games', (n) => sourcesSeen.reduce((a, s) => a + (sums[n].bySource[s] || 0), 0));
srcRow('for watching (calls)', (n) => sums[n].bySource.call || 0);
say();
say('One duel, for the two in it and for everyone else (points each, the phone game\'s included):');
say();
const perDuel = (n: number, pick: (g: string) => boolean) => {
  let duelist = 0, other = 0, k = 0;
  for (const night of base[n]) for (const d of night.duels) {
    if (!pick(d.game)) continue;
    k += 1;
    const right = d.callers.filter((c) => c.u1 < night.callRate && c.u2 < night.accuracy).length;
    const toDuelists = d.duelists.reduce((s, id) => s + (d.paid[id] || 0), 0);
    duelist += (2 + toDuelists) / 2;
    other += (right * callWorth(n) + sumOf(d.paid) - toDuelists) / (n - 2);   // (a right call pays what it is worth at this table)
  }
  return k ? `${f2(duelist / k)} / ${f2(other / k)}` : 'n/a';
};
head(['a duelist / anyone else', ...cols]);
row(['any duel', ...SIZES.map((n) => perDuel(n, () => true))]);
row(['a duel in the room', ...SIZES.map((n) => perDuel(n, (g) => g === 'room'))]);
row(['a duel on the phones', ...SIZES.map((n) => perDuel(n, (g) => g !== 'room'))]);
say();
const fightShare = (n: number) => mean(base[n].map((night) => { const l = scores(night), m = mvps(l)[0]; return m ? share(l[m].duels, l[m].score) : 0; }));
row(['the MVP\'s own score: share from fighting', ...SIZES.map((n) => pc(fightShare(n)))]);
say();

// ---- 6 ----
say('## 6. Calls: how often, and how well');
say('The same nights, with the calls worked out again for each rate and accuracy (nothing else changes).');
say('"MVP by calls": the MVP has the most correct calls and somebody else has more points from playing.');
say();
head(['calls / right', ...cols.flatMap((c) => [`${c}: calls a player`, 'share of points', 'MVP changes without calls', 'MVP by calls'])]);
for (const accuracy of [0.5, 0.6, 0.75]) for (const rate of [0.6, 0.85, 1]) {
  row([`${pc(rate)} / ${pc(accuracy)}`, ...SIZES.flatMap((n) => {
    const lens = { calls: { rate, accuracy } };
    const s = summarize(base[n], lens);
    const byCalls = base[n].filter((night) => mvpByCalls(night, lens)).length;
    return [f2(s.bySource.call || 0), pc(share(s.bySource.call || 0, s.total)), pc(decides(base[n], (x) => x === 'call', lens).mvp), pc(byCalls / base[n].length)];
  })]);
}
say();

// ---- 7 ----
say('## 7. The oddities');
say();
say('### Who a duel pays, by its game');
say('Points for one duel settled that way, beyond the point each duelist gets for fighting: to the two duelists together, and');
say('to everyone else together (and how many of them).');
say();
head(['the duel is', ...cols.map((c) => `${c}: duelists / others (paid)`)]);
for (const g of gamesSeen) row([label(g), ...SIZES.map((n) => {
  let k = 0, toD = 0, toO = 0, paidO = 0;
  for (const night of base[n]) for (const d of night.duels) {
    if (d.game !== g) continue;
    k += 1;
    for (const [id, pts] of Object.entries(d.paid)) { if (d.duelists.includes(id)) toD += pts; else { toO += pts; paidO += 1; } }
  }
  return k ? `${f2(toD / k)} / ${f2(toO / k)} (${f1(paidO / k)})` : 'n/a';
})]);
say();

say('### Team games: one game at a table of eight or fewer, a best of three above');
say('A table bigger than the game holds plays a series with a new crew each round, and every round pays its winning team.');
say();
const TEAM_SIZES = [6, 8, 9, 10, 15];
const teamNights: Record<number, Night[]> = Object.fromEntries(TEAM_SIZES.map((n) => [n, base[n] ?? nightsOf(n, { nights: Math.max(40, Math.round(GAMES / 2)) })]));
head(['', ...TEAM_SIZES.map((n) => `${n} players`)]);
const teamDuels = (n: number) => teamNights[n].flatMap((night) => night.duels.filter((d) => isTeam(d.game)).map((d) => ({ night, d })));
row(['rounds in a team-game duel', ...TEAM_SIZES.map((n) => f2(mean(teamDuels(n).map((x) => x.d.rounds))))]);
row(['points one team-game duel pays', ...TEAM_SIZES.map((n) => f1(mean(teamDuels(n).map((x) => sumOf(x.d.paid)))))]);
row(['the most one player takes from it', ...TEAM_SIZES.map((n) => f2(mean(teamDuels(n).map((x) => Math.max(0, ...Object.values(x.d.paid))))))]);
row(['team-game points a player a night', ...TEAM_SIZES.map((n) => f2(mean(teamNights[n].map((night) => night.duels.filter((d) => isTeam(d.game)).reduce((s, d) => s + sumOf(d.paid), 0) / n))))]);
row(['all points a player a night', ...TEAM_SIZES.map((n) => f1(summarize(teamNights[n]).total))]);
say();

say('### With the party prize off (`partyPrize: \'none\'`)');
say('The setting stops Whack-an-Elf and Sketch-Off paying. Everything else still pays.');
say();
const none = Object.fromEntries(SIZES.map((n) => [n, summarize(nightsOf(n, { nights: Math.max(40, Math.round(GAMES / 2)), settings: { partyPrize: 'none' } }))]));
head(['a player a night', ...cols.flatMap((c) => [`${c}: prize on`, 'prize off'])]);
row(['fighting and calls', ...SIZES.flatMap((n) => [f2((sums[n].bySource.duel || 0) + (sums[n].bySource.call || 0)), f2((none[n].bySource.duel || 0) + (none[n].bySource.call || 0))])]);
row(['Whack-an-Elf and Sketch-Off', ...SIZES.flatMap((n) => [f2((sums[n].bySource['game:whack_elf'] || 0) + (sums[n].bySource['game:sketch_off'] || 0)), f2((none[n].bySource['game:whack_elf'] || 0) + (none[n].bySource['game:sketch_off'] || 0))])]);
const others = (s: { bySource: Record<string, number> }) => Object.entries(s.bySource).filter(([k]) => k.startsWith('game:') && k !== 'game:whack_elf' && k !== 'game:sketch_off').reduce((a, [, v]) => a + v, 0);
row(['the other phone games', ...SIZES.flatMap((n) => [f2(others(sums[n])), f2(others(none[n]))])]);
row(['Party Score', ...SIZES.flatMap((n) => [f2(sums[n].total), f2(none[n].total)])]);
say();

say('### A tie of three or more: Ring Toss pays nothing, the party games pay 3 / 2 / 1');
say('Only a game that scores everyone can settle a tie of three or more: Whack-an-Elf, Sketch-Off, and Ring Toss as a');
say('free-for-all, which recommends no points in that mode.');
say();
head(['ties of three or more', ...cols]);
const big = (n: number) => base[n].flatMap((x) => x.ties.filter((t) => t.tied >= 3));
row(['a night', ...SIZES.map((n) => f2(big(n).length / base[n].length))]);
row(['settled by Ring Toss', ...SIZES.map((n) => pc(share(big(n).filter((t) => t.game === 'reindeer_ring_toss').length, big(n).length)))]);
row(['points a Ring Toss tie paid', ...SIZES.map((n) => f1(mean(big(n).filter((t) => t.game === 'reindeer_ring_toss').map((t) => sumOf(t.paid)))))]);
row(['points a party-game tie paid', ...SIZES.map((n) => f1(mean(big(n).filter((t) => t.game !== 'reindeer_ring_toss').map((t) => sumOf(t.paid)))))]);
row(['a tie of two settled by Ring Toss paid', ...SIZES.map((n) => f1(mean(base[n].flatMap((x) => x.ties.filter((t) => t.tied === 2 && t.game === 'reindeer_ring_toss' && !t.fallback)).map((t) => sumOf(t.paid)))))]);
row(['ties that fell back to Whack-an-Elf', ...SIZES.map((n) => pc(share(base[n].flatMap((x) => x.ties).filter((t) => t.fallback).length, base[n].flatMap((x) => x.ties).length)))]);
say();

say('### Level places in Ring Toss each take the full value');
say('`placeRewards` gives level scores the same place, so two level seconds are 3 + 2 + 2. The party games split level scores by a coin.');
say();
head(['a Ring Toss the table plays along with', ...cols]);
const rings = (n: number) => base[n].flatMap((x) => x.arenas.filter((a) => a.gameId === 'reindeer_ring_toss' && a.mode === 'party_with_duelists'));
row(['pays more than 6', ...SIZES.map((n) => pc(share(rings(n).filter((a) => a.levelExtra > 0).length, rings(n).length)))]);
row(['points it pays', ...SIZES.map((n) => f2(mean(rings(n).map((a) => sumOf(a.rewards)))))]);
row(['extra points a game', ...SIZES.map((n) => f2(mean(rings(n).map((a) => a.levelExtra))))]);
row(['extra points a night', ...SIZES.map((n) => f2(rings(n).reduce((s, a) => s + a.levelExtra, 0) / base[n].length))]);
say();

say('### Who fights the duels');
say();
head(['', ...cols]);
const fights = (n: number) => base[n].map((night) => night.ids.map((id) => night.final[id].duelsFought));
row(['duels fought, a player', ...SIZES.map((n) => f2(mean(fights(n).flat())))]);
row(['the night\'s busiest duelist', ...SIZES.map((n) => f1(mean(fights(n).map((xs) => Math.max(...xs)))))]);
row(['the night\'s least busy', ...SIZES.map((n) => f1(mean(fights(n).map((xs) => Math.min(...xs)))))]);
row(['players who fought none', ...SIZES.map((n) => pc(share(fights(n).flat().filter((x) => x === 0).length, fights(n).flat().length)))]);
row(['duels that are Reprisals', ...SIZES.map((n) => pc(share(sums[n].kinds.reprisal || 0, sums[n].duels)))]);
row(['the busiest duelist is an MVP', ...SIZES.map((n) => pc(mean(base[n].map((night) => { const top = Math.max(...night.ids.map((id) => night.final[id].duelsFought)); return mvps(scores(night)).some((id) => night.final[id].duelsFought === top) ? 1 : 0; }))))]);
say();

// ---- 8 ----
say('## 8. A medal table for the snowboard event (the real event, simulated)');
say(`"${SNOWBOARD.name}" is put on the wheel as a fifteenth choice. Each time it comes up the room's own rules say who rides`);
say('(the whole table up to 16, the duelists captain two teams, a team one short takes a bot), and it ends as one of a pool of');
say(`real simulated events of that field did (${EVENTS} a field, the same mixed table of simulated people as the other games), dealt`);
say('onto the riders at random: the winning team\'s captain takes the duel, and the podium is the event\'s own. A bot on the');
say('podium keeps its place and is paid nothing. Each event seats the simulated people afresh, so neither captain is the same');
say('hand every time. Every option is worked out on the same nights; the game\'s rule is 3 / 2 / 1 and 1 to each member of the');
say('winning team. "Biggest swing": the most one player took from the event in any one night, against a player\'s average');
say('score for a night.');
say();
const wi: Record<number, Night[]> = Object.fromEntries(SIZES.map((n) => [n, nightsOf(n, { whatIf: true })]));
const rides = (n: number): WhatIfEvent[] => wi[n].flatMap((x) => x.whatIfs);
// (a bot rides for the short team)
const teamOf = (e: WhatIfEvent, id: string) => (id === e.bot ? (e.teams[0].length < e.teams[1].length ? 0 : 1) : e.teams[0].includes(id) ? 0 : 1);
const of = (n: number, f: (e: WhatIfEvent) => boolean) => pc(share(rides(n).filter(f).length, rides(n).length));
head(['the event', ...cols]);
row(['comes up, a night', ...SIZES.map((n) => f2(rides(n).length / wi[n].length))]);
row(['events in these nights', ...SIZES.map((n) => rides(n).length)]);
row(['riders (teams)', ...SIZES.map((n) => { const e = rides(n)[0]; if (!e) return 'n/a'; const [a, b] = e.teams.map((t) => t.length).sort((x, y) => y - x); return e.bot ? `${a + b + 1} (${a} v ${b} and a bot)` : `${a + b} (${a} v ${b})`; })]);
row(['gold and silver are team-mates (the duel is settled before the final)', ...SIZES.map((n) => of(n, (e) => e.podium.length > 1 && teamOf(e, e.podium[0]) === teamOf(e, e.podium[1])))]);
row(['all three medals to one team', ...SIZES.map((n) => of(n, (e) => e.podium.length > 2 && new Set(e.podium.map((id) => teamOf(e, id))).size === 1))]);
row(['a medal goes to the bot, unpaid', ...SIZES.map((n) => of(n, (e) => !!e.bot && e.podium.includes(e.bot)))]);
row(['of them: gold', ...SIZES.map((n) => of(n, (e) => !!e.bot && e.podium[0] === e.bot))]);
row(['the short team (with its bot) wins', ...SIZES.map((n) => (rides(n).some((e) => e.bot) ? of(n, (e) => !e.hostDecided && e.teams.find((t) => t[0] === e.winnerDuelist)!.length < e.teams.find((t) => t[0] !== e.winnerDuelist)!.length) : 'n/a'))]);
row(['the first duelist wins', ...SIZES.map((n) => of(n, (e) => e.winnerDuelist === e.teams[0][0]))]);
row(['dead level between the teams: the host decides (a coin)', ...SIZES.map((n) => of(n, (e) => !!e.hostDecided))]);
row(['medals to the duelists (of three)', ...SIZES.map((n) => f2(mean(rides(n).map((e) => e.podium.filter((id) => id === e.teams[0][0] || id === e.teams[1][0]).length))))]);
row(['by chance (two riders of the field)', ...SIZES.map((n) => { const e = rides(n)[0]; return e ? f2(6 / (e.participants.length + (e.bot ? 1 : 0))) : 'n/a'; })]);
say();
const GAME_RULE = '3 / 2 / 1 + team 1';
head(['medals', ...cols.flatMap((c) => [`${c}: points a night`, 'share of all points', 'MVP changes', 'biggest swing'])]);
for (const option of MEDAL_OPTIONS) {
  row([option.label === GAME_RULE ? `${option.label} (the game's rule)` : option.label, ...SIZES.flatMap((n) => {
    const s = summarize(wi[n], { medals: option }), plain = summarize(wi[n]);
    const added = (s.total - plain.total) * n;
    const d = decides(wi[n], (x) => x === 'game:whatif', { medals: option });
    let swing = 0;
    for (const night of wi[n]) {
      const got: Record<string, number> = {};
      for (const e of night.whatIfs) for (const [id, pts] of Object.entries(medalPoints(e, option))) got[id] = (got[id] || 0) + pts;
      swing = Math.max(swing, ...Object.values(got));
    }
    return [f1(added), pc(share(added, s.total * n)), pc(d.mvp), `${swing} (${pc(swing / s.total)} of ${f1(s.total)})`];
  })]);
}
say();

// ---- 9 ----
say('## 9. Rebalancing: the same nights under other reward rules');
say('Each row prices the same nights again under one changed rule (nothing is played again: points change nobody\'s');
say('decisions here). Three figures in a cell are for 6 / 10 / 15 players.');
say();
say('The target (a proposal):');
say(`- playing (phone games and fighting) is at least ${pc(TARGET.playing)} of all points at every table size, so calls are at most ${pc(1 - TARGET.playing)};`);
say(`- the night's best caller is the MVP while somebody else has more points from playing in at most ${pc(TARGET.byCalls)} of nights at every size;`);
say(`- the table keeps its character as it grows: the shares of points from fighting, calls and games at 10 and at 15 players are`);
say(`  within ${Math.round(TARGET.drift * 100)} points of a hundred of those at 6, their three differences added up ("drift").`);
say();
const tri = (f: (n: number) => string) => SIZES.map(f).join(' / ');
const pcs = (get: (n: number) => number) => tri((n) => String(Math.round(get(n) * 100)));
type Judged = { p: Option[]; m: Record<number, ReturnType<typeof quick>>; v: Verdict };
const judged = (p: Option[]): Judged => { const rules = rulesWith(p); const m = Object.fromEntries(SIZES.map((n) => [n, quick(base[n], { rules })])); return { p, m, v: judge(m) }; };
const nameOf = (p: Option[]) => (p.length ? p.map((o) => o.label).join('; ') : 'today\'s rules');
const driftCell = (v: Verdict) => SIZES.slice(1).map((n) => Math.round(v.drift[n] * 100)).join(' / ');
const quickRow = (j: Judged, extra: string[] = []) => row([nameOf(j.p), tri((n) => f1(j.m[n].score)), pcs((n) => j.m[n].shares.fighting), pcs((n) => j.m[n].shares.games), pcs((n) => j.m[n].shares.calls), pcs((n) => j.m[n].playing), pcs((n) => j.m[n].byCalls), driftCell(j.v), j.v.meets ? 'yes' : `no: ${j.v.fails.join(', ')}`, ...extra]);
const QUICK_HEAD = ['rules', 'Party Score', 'fighting %', 'games %', 'calls %', 'playing %', 'best caller is MVP %', 'drift at 10 / 15', 'meets the target'];
say('### One change at a time');
say();
head(QUICK_HEAD);
const today = judged([]);
quickRow(today);
for (const o of OPTIONS) quickRow(judged([o]));
say();
const factor = (j: Judged) => SIZES.slice(1).map((n) => `${f2(callFactor(today.m[SIZES[0]], j.m[n]))} at ${n}`).join(', ');
say(`What a call would have to be worth, as a multiple of what it is worth today, for calls to stay the share of points they are at ${SIZES[0]} players (${pc(today.m[SIZES[0]].shares.calls)}): ${factor(today)};`);
say(`with a team series paying only its deciding round: ${factor(judged([option('once')]))}.`);
say();
say('What each change does to the result (full measures):');
say();
const fullOf = (p: Option[]): Record<number, Measures> => Object.fromEntries(SIZES.map((n) => [n, measure(base[n], { rules: rulesWith(p) })]));
const FULL_HEAD = ['rules', 'first to last', 'MVP shared %', 'MVP changes without fighting %', 'without calls %', 'without games %', 'correct calls that pay nothing %'];
const fullRow = (p: Option[], m = fullOf(p)) => row([nameOf(p), tri((n) => f1(m[n].firstToLast)), pcs((n) => m[n].sharedMvp), pcs((n) => m[n].mvpWithout.fighting), pcs((n) => m[n].mvpWithout.calls), pcs((n) => m[n].mvpWithout.games), pcs((n) => m[n].unpaidCalls)]);
head(FULL_HEAD);
fullRow([]);
for (const o of OPTIONS) fullRow([o]);
say();

say('### Packages');
const MOST = 3;
const all = packages(OPTIONS, MOST).map(judged);
const passing = all.filter((j) => j.v.meets);
// how much of the call sweep each passing package holds across
const holds = new Map(passing.map((j) => [j, sweep(base, rulesWith(j.p)).filter((x) => x.verdict.meets).length]));
passing.sort((a, b) => a.p.length - b.p.length || holds.get(b)! - holds.get(a)! || a.v.worstDrift - b.v.worstDrift);
say(`Every package of up to ${MOST} changes, at most one of a kind (${all.length} of them); ${passing.length} meet the target. In order: fewest changes,`);
say(`then how many of the ${CALL_SWEEP.length} call assumptions of section 6 it still meets the target under, then least drift.`);
say();
head([...QUICK_HEAD.slice(0, -1), `holds in (of ${CALL_SWEEP.length})`]);
for (const j of passing.slice(0, 24)) row([nameOf(j.p), tri((n) => f1(j.m[n].score)), pcs((n) => j.m[n].shares.fighting), pcs((n) => j.m[n].shares.games), pcs((n) => j.m[n].shares.calls), pcs((n) => j.m[n].playing), pcs((n) => j.m[n].byCalls), driftCell(j.v), holds.get(j)!]);
if (passing.length > 24) say(`(and ${passing.length - 24} more)`);
say();
const pick = passing[0], second = pick ? passing.find((j) => callsKind(j.p) !== callsKind(pick.p)) ?? passing[1] : undefined;
if (pick) {
  say(`**Recommended** (the fewest changes that meet the target): ${nameOf(pick.p)}.`);
  for (const o of pick.p) say(`- ${o.says}`);
  if (second) {
    say(`**Runner-up** (the best that treats calls another way): ${nameOf(second.p)}.`);
    for (const o of second.p) say(`- ${o.says}`);
  }
  say();
  const three: [string, Option[]][] = [['today', []], ['recommended', pick.p], ...(second ? [['runner-up', second.p] as [string, Option[]]] : [])];
  const full = three.map(([name, p]) => ({ name, p, m: fullOf(p), v: judged(p).v }));
  head(['', ...SIZES.flatMap((n) => full.map((f) => `${n}: ${f.name}`))]);
  const side = (name: string, get: (m: Measures) => string) => row([name, ...SIZES.flatMap((n) => full.map((f) => get(f.m[n])))]);
  side('Party Score, a player', (m) => f1(m.score));
  side('points from fighting', (m) => `${f2(m.points.fighting)} (${pc(m.shares.fighting)})`);
  side('points from phone games', (m) => `${f2(m.points.games)} (${pc(m.shares.games)})`);
  side('points from calls', (m) => `${f2(m.points.calls)} (${pc(m.shares.calls)})`);
  side('share from playing', (m) => pc(m.playing));
  side('the best caller is the MVP over the best player', (m) => pc(m.byCalls));
  side('the MVP changes without fighting', (m) => pc(m.mvpWithout.fighting));
  side('the MVP changes without calls', (m) => pc(m.mvpWithout.calls));
  side('the MVP changes without games', (m) => pc(m.mvpWithout.games));
  side('first to last', (m) => f1(m.firstToLast));
  side('the MVP is shared', (m) => pc(m.sharedMvp));
  side('correct calls that pay nothing', (m) => pc(m.unpaidCalls));
  row(['drift from 6 players', ...SIZES.flatMap((n) => full.map((f) => (n === SIZES[0] ? '' : String(Math.round(f.v.drift[n] * 100)))))]);
  say();
  say('Across the call assumptions (players who call / calls that are right): share of points from calls at 6 / 10 / 15, the best');
  say('caller as MVP, and whether the target is met.');
  say();
  head(['calls / right', ...full.flatMap((f) => [`${f.name}: calls %`, 'best caller is MVP %', 'meets'])]);
  const swept = full.map((f) => sweep(base, rulesWith(f.p)));
  CALL_SWEEP.forEach((c, i) => row([`${pc(c.rate)} / ${pc(c.accuracy)}`, ...swept.flatMap((sw) => { const x = sw[i]; return [pcs((n) => x.bySize[n].shares.calls), pcs((n) => x.bySize[n].byCalls), x.verdict.meets ? 'yes' : `no: ${x.verdict.fails.join(', ')}`]; })]));
  say();
} else say('No package of these changes meets the target.');

// ---- 10 ----
say('## 10. The calls table: a place in it pays, not each call');
say('A correct call pays no point of its own. At the end the players are ranked by how many duels they called right, and a');
say('place in that table pays Party points down a ladder, as a placing game does. Everyone at the table is ranked. The same');
say('nights again, as in section 9.');
say();
say('### How often the top of the calls table is level');
say('Correct calls are small whole numbers, so callers are level often.');
say();
const tops = Object.fromEntries(SIZES.map((n) => [n, topOfCalls(base[n])]));
head(['callers level at the top', ...cols]);
for (const k of [1, 2, 3]) row([k === 1 ? 'one, alone' : String(k), ...SIZES.map((n) => pc(tops[n].levelAt[k] || 0))]);
row(['4 or more', ...SIZES.map((n) => pc(Object.entries(tops[n].levelAt).filter(([k]) => Number(k) >= 4).reduce((a, [, v]) => a + v, 0)))]);
row(['nobody called a duel right', ...SIZES.map((n) => pc(tops[n].levelAt[0] || 0))]);
row(['**two or more level at the top**', ...SIZES.map((n) => pc(tops[n].shared))]);
row(['callers at the top, on average', ...SIZES.map((n) => f2(tops[n].level))]);
row(['the top caller\'s correct calls', ...SIZES.map((n) => f1(tops[n].best))]);
row(['two level somewhere in the first three places', ...SIZES.map((n) => pc(tops[n].topThree))]);
say();
head(['calls / right', ...cols.flatMap((c) => [`${c}: level at the top`, 'level in the first three places', 'the top caller\'s calls'])]);
for (const c of CALL_SWEEP) row([`${pc(c.rate)} / ${pc(c.accuracy)}`, ...SIZES.flatMap((n) => { const t = topOfCalls(base[n], c); return [pc(t.shared), pc(t.topThree), f1(t.best)]; })]);
say();

say('### What fighting costs a caller');
say('A duelist cannot call their own duel. The busiest duelist of each night against the least busy (several level: their average).');
say('"Place": in the calls table, level callers sharing the better place.');
say();
const handicap = Object.fromEntries(SIZES.map((n) => [n, duelistHandicap(base[n])]));
head(['', ...cols.flatMap((c) => [`${c}: busiest duelist`, 'least busy', 'everyone'])]);
const hrow = (name: string, get: (l: ReturnType<typeof duelistHandicap>['busiest']) => string) => row([name, ...SIZES.flatMap((n) => [get(handicap[n].busiest), get(handicap[n].quietest), get(handicap[n].everyone)])]);
hrow('duels fought', (l) => f1(l.duels));
hrow('duels they could call', (l) => f1(l.chances));
hrow('correct calls', (l) => f2(l.right));
hrow('place in the calls table', (l) => f1(l.place));
hrow('at the top of it', (l) => pc(l.top));
hrow('in its first three places', (l) => pc(l.paid));
say();

say('### The ladders');
say();
head(['ladder', ...SIZES.map((n) => `${n} players`), 'as a person says it']);
for (const l of LADDERS) row([l.label, ...SIZES.map((n) => `${l.places(n).join(' / ')} (${l.places(n).reduce((a, b) => a + b, 0)} in all)`), l.says]);
say();

say('### Every calls table, with a team series paying as today and paying only its deciding round');
say('"Calls change the MVP": the MVP is somebody else with the calls table\'s points taken away. "MVP outside the top three by');
say('playing": three or more players have more points from games and fighting than an MVP. "A call is worth": the table\'s');
say('points over the correct calls made. "Callers unpaid": correct calls made by a player whose place pays nothing.');
say('"Calls points a night": what the table pays the whole table (level callers who each take a place pay more than the ladder).');
say();
type Tabled = Judged & { full: Record<number, Measures>; holds: number };
const tabled = (p: Option[]): Tabled => ({ ...judged(p), full: fullOf(p), holds: sweep(base, rulesWith(p)).filter((x) => x.verdict.meets).length });
const TABLE_HEAD = ['rules', 'Party Score', 'calls points a night', 'calls %', 'playing %', 'calls change the MVP %', 'MVP outside the top three by playing %', 'best caller is MVP over the best player %', 'MVP shared %', 'a call is worth', 'callers unpaid %', 'drift at 10 / 15', 'meets the target', `holds in (of ${CALL_SWEEP.length})`];
const tableRow = (t: Tabled) => row([nameOf(t.p), tri((n) => f1(t.m[n].score)), tri((n) => f1(t.full[n].points.calls * n)), pcs((n) => t.m[n].shares.calls), pcs((n) => t.m[n].playing), pcs((n) => t.full[n].mvpWithout.calls), pcs((n) => t.full[n].mvpOutsidePlaying), pcs((n) => t.m[n].byCalls), pcs((n) => t.full[n].sharedMvp), tri((n) => f2(t.full[n].callWorth)), pcs((n) => t.full[n].unpaidCalls), driftCell(t.v), t.v.meets ? 'yes' : `no: ${t.v.fails.join(', ')}`, t.holds]);
const once = option('once');
const tables: Tabled[] = LADDER_OPTIONS.flatMap((o) => [tabled([o]), tabled([o, once])]);
head(TABLE_HEAD);
tableRow(tabled([]));
if (pick) tableRow(tabled(pick.p));
if (second) tableRow(tabled(second.p));
for (const t of tables) tableRow(t);
say();
const meeting = tables.filter((t) => t.v.meets).sort((a, b) => b.holds - a.holds || a.v.worstDrift - b.v.worstDrift);
say(`${meeting.length} of the ${tables.length} meet the target; ${meeting.filter((t) => t.holds === CALL_SWEEP.length).length} under every call assumption.`);
say();
const asked = TABLE_KEY ? tabled(TABLE_KEY.split('+').map(option)) : undefined;
const best = asked ?? meeting[0];
if (best) {
  say(`**The calls table set beside the packages** (${asked ? 'asked for' : 'the one that meets the target under the most call assumptions, then with the least drift'}): ${nameOf(best.p)}.`);
  for (const o of best.p) say(`- ${o.says}`);
  say();
  const four: [string, Option[]][] = [['today', []], ...(pick ? [['at most 3 calls', pick.p] as [string, Option[]]] : []), ...(second ? [['fractions', second.p] as [string, Option[]]] : []), ['calls table', best.p]];
  const full = four.map(([name, p]) => ({ name, p, m: fullOf(p), v: judged(p).v }));
  for (const f of full) say(`- ${f.name}: ${nameOf(f.p)}`);
  say();
  head(['', ...SIZES.flatMap((n) => full.map((f) => `${n}: ${f.name}`))]);
  const side = (name: string, get: (m: Measures) => string) => row([name, ...SIZES.flatMap((n) => full.map((f) => get(f.m[n])))]);
  side('Party Score, a player', (m) => f1(m.score));
  side('points from fighting', (m) => `${f2(m.points.fighting)} (${pc(m.shares.fighting)})`);
  side('points from phone games', (m) => `${f2(m.points.games)} (${pc(m.shares.games)})`);
  side('points from calls', (m) => `${f2(m.points.calls)} (${pc(m.shares.calls)})`);
  side('share from playing', (m) => pc(m.playing));
  side('a correct call is worth, on average', (m) => f2(m.callWorth));
  side('correct calls that pay nothing', (m) => pc(m.unpaidCalls));
  side('the best caller is the MVP over the best player', (m) => pc(m.byCalls));
  side('the MVP changes without calls', (m) => pc(m.mvpWithout.calls));
  side('the MVP is outside the top three by playing', (m) => pc(m.mvpOutsidePlaying));
  side('the MVP changes without fighting', (m) => pc(m.mvpWithout.fighting));
  side('the MVP changes without games', (m) => pc(m.mvpWithout.games));
  side('first to last', (m) => f1(m.firstToLast));
  side('the MVP is shared', (m) => pc(m.sharedMvp));
  row(['drift from 6 players', ...SIZES.flatMap((n) => full.map((f) => (n === SIZES[0] ? '' : String(Math.round(f.v.drift[n] * 100)))))]);
  row(['meets the target', ...SIZES.flatMap(() => full.map((f) => (f.v.meets ? 'yes' : 'no')))]);
  say();
  head(['calls / right', ...full.flatMap((f) => [`${f.name}: calls %`, 'best caller is MVP %', 'meets'])]);
  const swept = full.map((f) => sweep(base, rulesWith(f.p)));
  CALL_SWEEP.forEach((c, i) => row([`${pc(c.rate)} / ${pc(c.accuracy)}`, ...swept.flatMap((sw) => { const x = sw[i]; return [pcs((n) => x.bySize[n].shares.calls), pcs((n) => x.bySize[n].byCalls), x.verdict.meets ? 'yes' : `no: ${x.verdict.fails.join(', ')}`]; })]));
  say();
}

// ---- parity ----
if (REAL > 0) {
  say(`## Pooled endings against games played out (${REAL} nights per size)`);
  say('The same seeds twice: phone games ended from the pool, and played press by press in the night\'s own room.');
  say();
  head(['', ...cols.flatMap((c) => [`${c}: pooled`, 'played out'])]);
  const pairs = SIZES.map((n) => [summarize(nightsOf(n, { nights: REAL })), summarize(nightsOf(n, { nights: REAL, real: true }))] as const);
  row(['duels a night', ...pairs.flatMap(([a, b]) => [f1(a.duels), f1(b.duels)])]);
  row(['Party Score, a player', ...pairs.flatMap(([a, b]) => [f2(a.total), f2(b.total)])]);
  row(['phone games\' points, a player', ...pairs.flatMap(([a, b]) => [f2(a.total - a.bySource.duel - (a.bySource.call || 0)), f2(b.total - b.bySource.duel - (b.bySource.call || 0))])]);
  row(['first to last', ...pairs.flatMap(([a, b]) => [f1(a.spread.firstToLast), f1(b.spread.firstToLast)])]);
  say();
}

const stuck = Object.entries(pool.stuck);
const stuckEvents = Object.entries(events.stuck);
say(`Pools: ${pool.keys().length} kinds of game, ${POOL} endings each${stuck.length ? `; games that never ended and were left out: ${stuck.map(([k, v]) => `${k} ${v}`).join(', ')}` : '; every game ended'}.`);
say(`Snowboard events: ${events.keys().map((k) => k.split('|').slice(1).join(' with a ')).join(', ')}; ${EVENTS} each${stuckEvents.length ? `; events that never ended and were left out: ${stuckEvents.map(([k, v]) => `${k} ${v}`).join(', ')}` : '; every event ended'}.`);
const secs = (o: Record<string, number>) => (Object.values(o).reduce((a, b) => a + b, 0) / 1000).toFixed(0);
console.error(`(${((Date.now() - t0) / 1000).toFixed(0)} s; pools ${secs(pool.builtMs)} s; snowboard events ${secs(events.builtMs)} s)`);
if (process.env.REPORT_OUT) writeFileSync(process.env.REPORT_OUT, out.join('\n') + '\n');
