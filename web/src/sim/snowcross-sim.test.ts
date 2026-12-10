// The snowboard cross knockout, simulated (smoke): a whole event between two named teams ends with a winning team,
// a podium, a place for everyone and the Party points; the same seed plays the same event; and the sums over many
// events add up.
import { describe, expect, it } from 'vitest';
import { PEOPLE } from './arena-sim';
import { measure, simulateEvent } from './snowcross-sim';

const TEAMS = { A: ['ann', 'abe', 'ada'], B: ['bob', 'bea', 'ben'] };
const ALL = [...TEAMS.A, ...TEAMS.B];

describe('North Pole Snowboard Cross, the knockout, simulated', () => {
  const e = simulateEvent(TEAMS, 7);

  it('one event of six: it ends, the winner is a team and its captain, in the caller\'s own names', () => {
    expect(e.ended).toBe(true);
    expect(e.status).toBe('resolved');
    expect(['A', 'B']).toContain(e.winnerTeam);
    expect(e.winningCaptain).toBe(e.winnerTeam === 'A' ? 'ann' : 'bob');
    expect(e.placements.map((p) => p.rank)).toEqual([1, 2, 3, 4, 5, 6]);
    expect(e.placements.map((p) => p.playerId).sort()).toEqual([...ALL].sort());
    expect(e.podium).toEqual(e.placements.slice(0, 3).map((p) => p.playerId));
    expect(TEAMS[e.winnerTeam!]).toContain(e.podium[0]);
  });

  it('its heats: two of three, two semi-finals and a final, the top two of each heat through, every race timed', () => {
    expect(e.heats.map((h) => h.round)).toEqual(['round1', 'round1', 'semi', 'semi', 'final']);
    expect(e.heats.map((h) => h.started)).toEqual([3, 3, 2, 2, 2]);
    expect(e.lucky).toEqual([]);
    expect(e.heats.slice(2, 4).flatMap((h) => h.riders).sort()).toEqual(e.heats.slice(0, 2).flatMap((h) => h.order.slice(0, 2)).sort());
    for (const h of e.heats) { expect(h.raceMs).toBeGreaterThan(20_000); expect(h.order).toHaveLength(h.riders.length); expect(ALL).toEqual(expect.arrayContaining(h.riders)); }
    // the event is its races and the calls, gates and results between them
    const races = e.heats.reduce((s, h) => s + h.raceMs!, 0);
    expect(e.eventMs).toBeGreaterThan(races + 9000 + 5 * 3500);
    expect(e.eventMs).toBeLessThan(races + 9000 + 5 * 3500 + 4 * (5000 + 7000) + 2000);
  });

  it('the Party points: one for each of the winning team, and 3, 2, 1 for the medals on top', () => {
    const want: Record<string, number> = {};
    for (const id of TEAMS[e.winnerTeam!]) want[id] = 1;
    e.podium.forEach((id, i) => { want[id] = (want[id] || 0) + [3, 2, 1][i]; });
    expect(e.points).toEqual(want);
    const dear = simulateEvent(TEAMS, 7, { config: { medalRewards: [9, 0, 0], rewardBase: 2 } });
    expect(dear.points[dear.podium[0]]).toBe(11);
    expect(Object.values(dear.points).filter((n) => n === 2)).toHaveLength(2);
  });

  it('the same seed and people play the same event; who the riders are changes it', () => {
    expect(simulateEvent(TEAMS, 7)).toEqual(e);
    const asked: string[] = [];
    const mixed = simulateEvent(TEAMS, 7, { people: (id, team) => { asked.push(`${id} ${team}`); return id === 'ann' ? PEOPLE.gamer : PEOPLE.grandparent; } });
    expect(new Set(asked)).toEqual(new Set(['ann A', 'abe A', 'ada A', 'bob B', 'bea B', 'ben B']));
    expect(mixed.eventMs).not.toBe(e.eventMs);
  });

  it('many events of a field are summed up: lengths in order, shares that add up, a race time for the heat sizes ridden', () => {
    const m = measure({ a: 3, b: 2, table: 'steady' }, 4, 50);
    expect(m.games).toBe(4); expect(m.all).toHaveLength(4); expect(m.stuck).toBe(0);
    expect(m.secs[0]).toBeLessThanOrEqual(m.secs[1]); expect(m.secs[1]).toBeLessThanOrEqual(m.secs[2]);
    expect(m.a.k + m.b.k + m.none.k).toBe(4);
    expect(Object.keys(m.race).map(Number)).toEqual([2, 3]);
    expect(m.race[2].n).toBe(8); expect(m.race[3].n).toBe(4);
    expect(m.dnf.n).toBe(8 * 2 + 4 * 3);
    expect(m.botMedal).toBeUndefined();
    const bot = measure({ a: 2, b: 2, bot: true, table: 'steady' }, 3, 60);
    expect(bot.botMedal!.n).toBe(3);
    // four riders: three of them take a medal every time, so the bot's share is counted from the podium
    expect(bot.botMedal!.k).toBe(bot.all.filter((x) => x.podium.includes('b2')).length);
  });
});
