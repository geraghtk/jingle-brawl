import { describe, expect, it } from 'vitest';
import { ceremonyFor, cheers, medalLine, myEnding, myMedal, myPartyEnding, partyCeremony, pointsLand } from './ceremony';
import type { PartyGame } from '../party';
import type { GameResult } from './contracts';

const name = (id: string) => ({ a: 'Ann', b: 'Bob', c: 'Cy', d: 'Di', e: 'Ed' } as Record<string, string>)[id] || id;
const base = { gameId: 'g', instanceId: 'i', reason: 'first over the line' };

describe('the results ceremony: one announcement for every game', () => {
  it('a team game: the captain names the team, every winner is a star with the points they earned', () => {
    const r: GameResult = { ...base, status: 'resolved', mode: 'captain_teams', winners: ['c', 'a', 'd'], losers: ['b', 'e'],
      duel: { duelists: ['a', 'b'], winningDuelistId: 'a', losingDuelistId: 'b' }, rewards: ['a', 'c', 'd'].map((playerId) => ({ playerId, points: 1 })) };
    const c = ceremonyFor(r, name)!;
    expect(c).toMatchObject({ tone: 'win', headline: "Ann's team wins!", sub: 'First over the line' });
    expect(c.stars.map((s) => s.id)).toEqual(['a', 'c', 'd']);                // the captain first
    expect(c.stars.every((s) => s.points === 1)).toBe(true);
    expect(c.also).toEqual([]);
    expect(myEnding(r, 'd', ['a', 'b', 'c', 'd', 'e'])).toBe('won');
    expect(myEnding(r, 'e', ['a', 'b', 'c', 'd', 'e'])).toBe('lost');
    expect(myEnding(r, 'zed', ['a', 'b', 'c', 'd', 'e'])).toBe('watched');
  });

  it('a game may add one line of its own from its result (metrics.line); anything else there is not said', () => {
    const r: GameResult = { ...base, status: 'resolved', mode: 'captain_teams', winners: ['a', 'c'], losers: ['b'],
      duel: { duelists: ['a', 'b'], winningDuelistId: 'a', losingDuelistId: 'b' }, metrics: { line: 'Funniest build: Sir Beep the Bear' } };
    expect(ceremonyFor(r, name)!.note).toBe('Funniest build: Sir Beep the Bear');
    expect(ceremonyFor({ ...r, metrics: { line: 7 } }, name)!.note).toBeUndefined();
    expect(ceremonyFor({ ...r, metrics: { line: '  ' } }, name)!.note).toBeUndefined();
    expect(ceremonyFor({ ...r, metrics: {} }, name)!.note).toBeUndefined();
    // a level result keeps it too
    expect(ceremonyFor({ ...r, status: 'requires_tiebreaker', winners: [] }, name)!.note).toBe('Funniest build: Sir Beep the Bear');
  });

  it('a duel with the table playing along: the duel winner is the star, bystanders who earned points are listed after, scores best first', () => {
    const r: GameResult = { ...base, status: 'resolved', mode: 'party_with_duelists', winners: ['b'], losers: ['a'],
      duel: { duelists: ['a', 'b'], winningDuelistId: 'b', losingDuelistId: 'a', resolutionReason: 'more points' },
      rewards: [{ playerId: 'd', points: 2 }, { playerId: 'c', points: 3 }],
      performance: [{ playerId: 'a', score: 4 }, { playerId: 'b', score: 9 }, { playerId: 'c', score: 12 }, { playerId: 'd', score: 7 }],
      placements: [{ playerId: 'c', rank: 1 }, { playerId: 'b', rank: 2 }, { playerId: 'd', rank: 3 }, { playerId: 'a', rank: 4 }] };
    const c = ceremonyFor(r, name)!;
    expect(c).toMatchObject({ headline: 'Bob wins the duel!', sub: 'More points' });   // the table played too: say which contest this is
    expect(c.also.map((x) => [x.id, x.points])).toEqual([['c', 3], ['d', 2]]);
    expect(c.scores.map((x) => x.id)).toEqual(['c', 'b', 'd', 'a']);
    // a practice round pays nothing, so it promises nothing
    expect(ceremonyFor(r, name, true)!.also).toEqual([]);
  });

  it('nobody to pick: a tie goes to the host, a no contest says so, a cancelled game is not announced', () => {
    const tie: GameResult = { ...base, status: 'requires_tiebreaker', mode: 'direct_duel', winners: [], losers: [], duel: { duelists: ['a', 'b'], resolutionReason: 'a tie' } };
    expect(ceremonyFor(tie, name)).toMatchObject({ tone: 'level', headline: 'Too close to call!', sub: 'The host decides the duel.', stars: [] });
    expect(myEnding(tie, 'a', ['a', 'b'])).toBe('level');
    expect(ceremonyFor({ ...tie, status: 'no_contest', reason: 'the host called it a no contest', duel: undefined }, name)).toMatchObject({ headline: 'No contest', sub: 'The host called it a no contest' });
    expect(ceremonyFor({ ...tie, status: 'cancelled' }, name)).toBeNull();
    expect(ceremonyFor(null, name)).toBeNull();
  });

  it('a free-for-all with one loser invents no champion: it says who is out, and the rest were safe', () => {
    const r: GameResult = { ...base, status: 'resolved', mode: 'free_for_all', winners: [], losers: ['c'], reason: 'holding the Gremlin when it went berserk' };
    expect(ceremonyFor(r, name)).toMatchObject({ tone: 'over', headline: 'Cy is out!', sub: 'Cy was holding the Gremlin when it went berserk' });
    expect(myEnding(r, 'a', ['a', 'b', 'c'])).toBe('safe');
    expect(myEnding(r, 'c', ['a', 'b', 'c'])).toBe('lost');
    // in a duel the same reason is said of the loser by name (under "Bob wins!" it read as if Bob had been holding it)
    const duel: GameResult = { ...r, mode: 'direct_duel', winners: ['b'], losers: ['a'], duel: { duelists: ['a', 'b'], winningDuelistId: 'b', losingDuelistId: 'a', resolutionReason: r.reason } };
    expect(ceremonyFor(duel, name)).toMatchObject({ headline: 'Bob wins!', sub: 'Ann was holding the Gremlin when it went berserk' });
    // two scores are only the duel again, and a board of noughts says nothing: no table for either
    expect(ceremonyFor({ ...duel, performance: [{ playerId: 'a', score: 1 }, { playerId: 'b', score: 2 }] }, name)!.scores).toEqual([]);
    expect(ceremonyFor({ ...duel, performance: ['a', 'b', 'c'].map((playerId) => ({ playerId, score: 0 })) }, name)!.scores).toEqual([]);
  });

  it('several winners with no captain are named together, a crowd is a tie at the top', () => {
    const r: GameResult = { ...base, status: 'resolved', mode: 'free_for_all', winners: ['a', 'b'], losers: [] };
    expect(ceremonyFor(r, name)!.headline).toBe('Ann and Bob win!');
    expect(ceremonyFor({ ...r, winners: ['a', 'b', 'c', 'd'] }, name)!.headline).toBe('A tie at the top!');
  });
});

// A game that names medallists (a knockout race): gold, silver, bronze on a podium, each with their Party
// points and the game's note for them; the rest of the card does not list them again.
describe('a podium: the medallists a game names', () => {
  const race: GameResult = { ...base, status: 'resolved', mode: 'free_for_all', winners: ['c'], losers: ['e'], reason: 'fastest down the hill',
    podium: ['c', 'a', 'd'],
    rewards: [{ playerId: 'c', points: 2 }, { playerId: 'c', points: 1 }, { playerId: 'a', points: 2 }, { playerId: 'b', points: 1 }],
    performance: ['c', 'a', 'd', 'b', 'e'].map((playerId, i) => ({ playerId, score: 50 - i * 10 })),
    metrics: { podiumTags: { c: '41.2s', a: ' 43.0s ', d: 7, b: '44.9s' } } };

  it('builds the steps from result.podium, gold first, with points summed from the rewards and the tags it can read', () => {
    const c = ceremonyFor(race, name)!;
    expect(c.podium).toEqual([
      { id: 'c', medal: 'gold', points: 3, tag: '41.2s' },
      { id: 'a', medal: 'silver', points: 2, tag: '43.0s' },
      { id: 'd', medal: 'bronze' }]);                            // no points earned, a tag that is not text
    // the headline and the stars are as they were
    expect(c).toMatchObject({ tone: 'win', headline: 'Cy wins!', sub: 'Fastest down the hill' });
    expect(c.stars.map((s) => s.id)).toEqual(['c']);
  });

  it('the medallists are not listed again: not among the others with Party points, not in the scores (which keep their places)', () => {
    const c = ceremonyFor(race, name)!;
    expect(c.also.map((x) => x.id)).toEqual(['b']);
    expect(c.scores.map((x) => [x.id, x.rank])).toEqual([['b', 4], ['e', 5]]);
  });

  it('a practice round pays nothing: no points on the steps; the tags stay', () => {
    const c = ceremonyFor(race, name, true)!;
    expect(c.podium!.map((p) => p.points)).toEqual([undefined, undefined, undefined]);
    expect(c.podium!.map((p) => p.tag)).toEqual(['41.2s', '43.0s', undefined]);
  });

  it('a malformed podium or podiumTags is read safely: duplicates, non-ids, a list or a string for tags, more than three', () => {
    for (const podiumTags of [['41.2s'], '41.2s', null, 5]) expect(ceremonyFor({ ...race, metrics: { podiumTags } }, name)!.podium!.every((p) => p.tag === undefined)).toBe(true);
    const odd = { ...race, podium: ['a', 'a', 7, '', 'b', 'c', 'd'] as unknown as string[] };
    expect(ceremonyFor(odd, name)!.podium!.map((p) => [p.id, p.medal])).toEqual([['a', 'gold'], ['b', 'silver'], ['c', 'bronze']]);
    // two medallists: gold and silver
    expect(ceremonyFor({ ...race, podium: ['c', 'a'] }, name)!.podium!.map((p) => p.medal)).toEqual(['gold', 'silver']);
  });

  it("a medallist's phone says the medal; anyone else's line is as it was", () => {
    const c = ceremonyFor(race, name)!;
    expect(medalLine(c, 'c')).toBe('You took gold!');
    expect(medalLine(c, 'a')).toBe('You took silver!');
    expect(medalLine(c, 'd')).toBe('You took bronze!');
    expect(myMedal(c, 'd')).toBe('bronze');
    expect(medalLine(c, 'b')).toBeUndefined();
    expect(medalLine(c, undefined)).toBeUndefined();
    expect(myEnding(race, 'b', ['a', 'b', 'c', 'd', 'e'])).toBe('lost');
    expect(medalLine(ceremonyFor({ ...race, podium: undefined }, name), 'c')).toBeUndefined();
    expect(JSON.stringify(c)).not.toMatch(/—|—/);
  });

  it('the shared screen chimes for a medallist\'s points, and a medallist\'s phone cheers though the win was someone else\'s', () => {
    const medalsOnly = ceremonyFor({ ...race, rewards: [{ playerId: 'a', points: 2 }] }, name)!;
    expect([...medalsOnly.stars, ...medalsOnly.also].some((r) => r.points > 0)).toBe(false);
    expect(pointsLand(medalsOnly)).toBe(true);
    expect(pointsLand(ceremonyFor({ ...race, rewards: [] }, name))).toBe(false);
    expect(pointsLand(null)).toBe(false);
    expect(cheers(medalsOnly, 'lost', 'a')).toBe(true);
    expect(cheers(medalsOnly, 'lost', 'b')).toBe(false);
    expect(cheers(medalsOnly, 'won', 'b')).toBe(true);
    expect(cheers(null, 'watched', undefined)).toBe(false);
  });

  it('a result without a podium gives exactly the ceremony it always did', () => {
    const r: GameResult = { ...base, status: 'resolved', mode: 'party_with_duelists', winners: ['b'], losers: ['a'],
      duel: { duelists: ['a', 'b'], winningDuelistId: 'b', losingDuelistId: 'a', resolutionReason: 'more points' },
      rewards: [{ playerId: 'd', points: 2 }, { playerId: 'c', points: 3 }],
      performance: [{ playerId: 'a', score: 4 }, { playerId: 'b', score: 9 }, { playerId: 'c', score: 12 }, { playerId: 'd', score: 7 }],
      placements: [{ playerId: 'c', rank: 1 }, { playerId: 'b', rank: 2 }, { playerId: 'd', rank: 3 }, { playerId: 'a', rank: 4 }] };
    expect(ceremonyFor(r, name)).toEqual({ tone: 'win', headline: 'Bob wins the duel!', sub: 'More points',
      stars: [{ id: 'b', points: 0, score: 9, rank: 2 }],
      also: [{ id: 'c', points: 3, score: 12, rank: 1 }, { id: 'd', points: 2, score: 7, rank: 3 }],
      scores: [{ id: 'c', points: 3, score: 12, rank: 1 }, { id: 'b', points: 0, score: 9, rank: 2 }, { id: 'd', points: 2, score: 7, rank: 3 }, { id: 'a', points: 0, score: 4, rank: 4 }] });
    expect(ceremonyFor({ ...r, podium: [] }, name)).toEqual(ceremonyFor(r, name));
    expect(ceremonyFor({ ...race, podium: undefined }, name)!.podium).toBeUndefined();
    expect(ceremonyFor({ ...race, podium: undefined }, name)!.scores.map((x) => x.id)).toEqual(['c', 'a', 'd', 'b', 'e']);
  });
});

// The two party games end on the same ceremony (ui/Ceremony.tsx PartyCeremony): who won the tie and whom they
// duel next, or the duel itself, the Party points, everyone's score.
describe('the results of a party game as the ceremony', () => {
  const party = (over: Partial<PartyGame> = {}): PartyGame => ({
    type: 'whack_elf', phase: 'results', seed: 7, participants: ['a', 'b', 'c', 'd'], tiedBidders: ['a', 'b'], minigameGoal: 'pick_one', prize: 'points_chips', startedAt: 0, phaseEndsAt: 9000,
    results: { ranking: ['c', 'b', 'a', 'd'], scoreOf: { c: 30, b: 22, a: 9 }, points: { c: 3, b: 2, a: 1 }, bonus: 'c', winners: ['b'] }, ...over,
  });
  it('a tie: the best-placed tied bidder wins it and goes on to duel the Opener; the table is ranked with its points', () => {
    const c = partyCeremony(party(), name, { opener: 'Di', gift: 'the Fuzzy socks' })!;
    expect(c).toMatchObject({ tone: 'win', headline: 'Bob wins the tie!', sub: 'Next: a duel with Di for the Fuzzy socks.', unit: ['pt', 'pts'], also: [] });
    expect(c.stars).toEqual([{ id: 'b', points: 2, score: 22 }]);
    expect(c.scores.map((r) => [r.id, r.rank, r.score, r.points, r.tag])).toEqual([
      ['c', 1, 30, 3, '+1 chip Elf Bonus'], ['b', 2, 22, 2, undefined], ['a', 3, 9, 1, 'tied'], ['d', 4, undefined, 0, undefined]]);
    expect(partyCeremony(party(), name)!.sub).toBe('Next: a duel with the Opener for the gift.');
    expect(myPartyEnding(party(), 'b')).toBe('won');
    expect(myPartyEnding(party(), 'a')).toBe('lost');
    expect(myPartyEnding(party(), 'c')).toBe('watched');       // not in the tie: played for Party points
  });
  it('after a yield two go through and duel each other', () => {
    const mg = party({ minigameGoal: 'pick_two', results: { ...party().results!, winners: ['b', 'a'] } });
    expect(partyCeremony(mg, name, { gift: 'A candle' })).toMatchObject({ headline: 'Bob and Ann win the tie!', sub: 'Now they duel each other for A candle.' });
  });
  it('deciding a duel: it says who won the duel (what they take comes with the stakes)', () => {
    const c = partyCeremony(party({ minigameGoal: 'duel' }), name)!;
    expect(c).toMatchObject({ headline: 'Bob wins the duel!', sub: '' });
    expect(c.scores.find((r) => r.id === 'a')!.tag).toBeUndefined();   // no "tied" in a duel
  });
  it('the Game Lab: who came top, and nothing promised (no points, no bonus)', () => {
    const c = partyCeremony(party({ minigameGoal: 'lab', type: 'sketch_off' }), name)!;
    expect(c).toMatchObject({ tone: 'win', headline: 'Cy comes top!', unit: ['vote', 'votes'] });
    expect([...c.stars, ...c.scores].every((r) => r.points === 0 && !r.tag)).toBe(true);
    expect(partyCeremony(party({ minigameGoal: 'lab', results: { ranking: ['a', 'b'], scoreOf: {}, points: {}, bonus: null, winners: [] } }), name)).toMatchObject({ tone: 'over', headline: 'Nobody scored!' });
    expect(myPartyEnding(party({ minigameGoal: 'lab' }), 'c')).toBe('won');
  });
  it('nothing until the results are in; no em dash in what it says', () => {
    expect(partyCeremony(party({ results: undefined }), name)).toBeNull();
    expect(partyCeremony(null, name)).toBeNull();
    for (const goal of ['pick_one', 'pick_two', 'duel', 'lab'] as const) expect(JSON.stringify(partyCeremony(party({ minigameGoal: goal }), name))).not.toMatch(/—/);
  });
});
