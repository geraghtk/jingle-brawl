// The team engines on their own: balanced, captain-led teams that split past teammates where they
// can, and jobs dealt across a team.
import { describe, expect, it } from 'vitest';
import { rng } from '../../rng';
import { assignTeams, checkAssignment, pairKey, recordPairs, repeats } from './teams';
import { crewFor, jobsOf, mayWork } from './roles';

const people = (n: number) => Array.from({ length: n }, (_, i) => `p${i + 1}`);

describe('teams', () => {
  it('captains on opposite sides; everyone placed once; sizes within one, for any table', () => {
    for (let n = 2; n <= 13; n++) {
      const all = people(n);
      const { teams } = assignTeams(['p1', 'p2'], all, rng(n));
      expect(teams.map((t) => t.captainId)).toEqual(['p1', 'p2']);
      expect([...teams[0].memberIds, ...teams[1].memberIds].sort()).toEqual([...all].sort());
      expect(Math.abs(teams[0].memberIds.length - teams[1].memberIds.length)).toBeLessThanOrEqual(1);
    }
  });

  it("splits up last game's teammates where it can", () => {
    const all = people(8);
    const first = assignTeams(['p1', 'p2'], all, rng(1)).teams;
    const pairs = recordPairs(first);
    const second = assignTeams(['p1', 'p2'], all, rng(2), { pairs }).teams;
    // many deals are possible: the one picked repeats fewer pairings than a fixed reshuffle typically would
    const naive = assignTeams(['p1', 'p2'], all, rng(2)).teams;
    expect(repeats(second, pairs)).toBeLessThanOrEqual(repeats(naive, pairs));
    expect(repeats(second, pairs)).toBeLessThan(repeats(first, pairs));
    expect(pairs[pairKey('p1', first[0].memberIds[1])]).toBe(1);
  });

  it('a deal handed to a game is checked: two teams, captains in place, nobody twice', () => {
    const deal = assignTeams(['p1', 'p2'], people(5), rng(3));
    expect(checkAssignment(deal, ['p1', 'p2'])).toBe(deal);
    expect(checkAssignment(deal, ['p2', 'p1'])).toBeNull();
    const twice = { ...deal, teams: [deal.teams[0], { ...deal.teams[1], memberIds: [...deal.teams[1].memberIds, 'p1'] }] };
    expect(checkAssignment(twice)).toBeNull();
    expect(checkAssignment({ teams: [] })).toBeNull();
  });
});

describe('jobs on a team', () => {
  it('everyone gets a job in turn; a small team doubles up, a big one shares', () => {
    expect(crewFor(['a', 'b'], 4)).toEqual([['a'], ['b'], ['a'], ['b']]);
    expect(crewFor(['a', 'b', 'c'], 4)).toEqual([['a'], ['b'], ['c'], ['a']]);
    expect(crewFor(['a', 'b', 'c', 'd', 'e', 'f'], 4)).toEqual([['a', 'e'], ['b', 'f'], ['c'], ['d']]);
    expect(crewFor(['a', 'b', 'c', 'd'], 3)).toEqual([['a', 'd'], ['b'], ['c']]);
  });
  it("a job is its crew's; when the whole crew has dropped out it is open to the team, and to nobody else", () => {
    const crew = crewFor(['a', 'b', 'c'], 3), team = ['a', 'b', 'c'];
    const here = (gone: string[]) => (p: string) => !gone.includes(p);
    expect(mayWork(here([]), crew, team, 'a', 0)).toBe(true);
    expect(mayWork(here([]), crew, team, 'a', 1)).toBe(false);
    expect(mayWork(here(['b']), crew, team, 'a', 1)).toBe(true);
    expect(mayWork(here(['b']), crew, team, 'x', 1)).toBe(false);
    expect(jobsOf(here(['b']), crew, team, 'c')).toEqual([1, 2]);
  });
});
