// Who is on which team and doing what, for the instructions (core/minigames/places.ts).
import { describe, expect, it } from 'vitest';
import { placeOf, teamsIn } from './places';
import type { ArenaView } from './runtime';

const av = (gameId: string, view: unknown): ArenaView => ({ instanceId: 'x', gameId, mode: 'captain_teams', lifecycle: 'briefing', stateVersion: 1, participants: [], view } as ArenaView);

describe('places in a team game', () => {
  const mecha = av('mecha_santa', { course: {}, teams: [
    { teamId: 'A', captainId: 'a1', members: ['a1', 'a2'], crew: [['a1'], ['a2'], ['a1'], ['a2']] },
    { teamId: 'B', captainId: 'b1', members: ['b1', 'b2', 'b3', 'b4'], crew: [['b1'], ['b2'], ['b3'], ['b4']] },
  ] });
  it('Mecha Santa: each member has their jobs, a small team doubling up, and what each job does', () => {
    const teams = teamsIn(mecha);
    expect(teams.map((t) => t.name)).toEqual(['Team A', 'Team B']);
    expect(teams[0].members[0].jobs.map((j) => j.name)).toEqual(['Left leg', 'Balance']);
    expect(teams[1].members.map((m) => m.jobs.map((j) => j.key))).toEqual([['left'], ['right'], ['balance'], ['arms']]);
    for (const m of teams.flatMap((t) => t.members)) for (const j of m.jobs) expect(j.does.length).toBeGreaterThan(10);
  });
  it('a player is told their team, their teammates and their jobs; somebody not playing has no place', () => {
    const p = placeOf(mecha, 'b4')!;
    expect(p.team.teamId).toBe('B');
    expect(p.mates).toEqual(['b1', 'b2', 'b3']);
    expect(p.jobs.map((j) => j.name)).toEqual(['Arms']);
    expect(placeOf(mecha, 'zz')).toBeNull();
    expect(placeOf(mecha, undefined)).toBeNull();
  });
  it('Mecha Santa has jobs; Some Assembly Required and Elf Snowball Chaos has teams and no jobs; a game without teams has no places', () => {
    const shop = av('toy_workshop', { teams: [{ teamId: 'A', captainId: 'a1', members: ['a1', 'a2'] }, { teamId: 'B', captainId: 'b1', members: ['b1'] }] });
    expect(placeOf(shop, 'a2')).toMatchObject({ team: { name: 'Red workshop' }, mates: ['a1'], jobs: [] });
    expect(placeOf(shop, 'b1')!.team.name).toBe('Green workshop');
    const towers = av('elf_tower_wars', { teams: [{ teamId: 'A', captainId: 'a', members: ['a'] }, { teamId: 'B', captainId: 'b', members: ['b'] }] });
    expect(teamsIn(towers).map((t) => t.name)).toEqual(['Red elves', 'Green elves']);
    expect(placeOf(towers, 'b')!.jobs).toEqual([]);
    expect(teamsIn(av('reindeer_ring_toss', { throws: [] }))).toEqual([]);
  });
});
