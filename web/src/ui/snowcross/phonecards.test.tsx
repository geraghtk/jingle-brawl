// North Pole Snowboard Cross's phone, drawn: each knockout status gets its own card (with the ids a browser test
// finds), a rider in lane 3 or 4 gets the controller with a place among four, a phone not in the event gets the
// watch card, the duel keeps its controller, and the briefing explains the form being played.
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { planFor } from '../../core/minigames/snowcross/bracket';
import type { ArenaView } from '../../core/minigames/runtime';
import type { EventHeatView, MyEventView, SnowcrossEventView } from '../../core/minigames/snowcross/view';
import type { Game } from '../../core/types';
import type { RoomClient } from '../../net/client';
import { PlayerProvider } from '../../player/PlayerContext';
import { SnowcrossPhoneCard } from '../../player/SnowcrossEventCard';
import { Briefing, PREVIEW_HOW_TO } from '../Briefing';
import { knockoutHowTo } from './phonewords';

const IDS = ['a1', 'a2', 'a3', 'a4', 'a5', 'a6', 'b1', 'b2', 'b3', 'b4', 'b5', 'b6'];
const client = { send: async () => ({ ok: true }) } as unknown as RoomClient;

function knockout(heats: Record<string, Partial<EventHeatView>>, more: Partial<SnowcrossEventView> = {}, plan = planFor(12)): SnowcrossEventView {
  return {
    teams: [{ teamId: 'A', captainId: 'a1', memberIds: IDS.slice(0, 6) }, { teamId: 'B', captainId: 'b1', memberIds: IDS.slice(6) }],
    teamOf: Object.fromEntries(IDS.map((id) => [id, id[0] === 'a' ? 'A' : 'B'])),
    plan, rounds: plan.rounds.map((r, i) => ({ name: r.name, heats: r.heats.map((_, k): EventHeatView => ({ riders: [], state: 'waiting', ...heats[`${i}.${k}`] })) })),
    at: { round: 0, heat: 0 }, roundName: 'round1', heatNo: 1, heatsInRound: 3,
    next: [], lucky: [], bestOfRest: [], through: [], out: [], outIn: {}, allLooks: {}, ...more,
  };
}
function game(view: unknown, mode = 'captain_teams'): Game {
  const players = Object.fromEntries([...IDS, 'late'].map((id) => [id, { name: id.toUpperCase(), chips: 10, connected: true }]));
  return { players, settings: {}, arenaView: { instanceId: 'i1', gameId: 'north_pole_snowboard_cross', mode, lifecycle: 'active', stateVersion: 1, participants: IDS, duelists: ['a1', 'b1'], view } } as unknown as Game;
}
const raw = (stage: string, order: string[], ev: SnowcrossEventView | undefined, my?: MyEventView, mySeat?: number | null) => ({
  stage, stageEndsAt: 0, seed: 1, order, looks: [], length: 900, pops: [],
  race: { asOf: 0, n: 0, events: [], r: order.map((_, i) => ({ s: 100 + i * 50, x: 0, th: 0, v: 10, steer: 0 })) },
  ...(ev ? { event: ev } : {}), ...(my ? { my } : {}), ...(mySeat !== undefined ? { mySeat } : {}),
});
const draw = (me: string, view: unknown, mode?: string) => {
  const g = game(view, mode);
  return renderToStaticMarkup(<PlayerProvider room="ABCD" me={me} game={g} toast={() => {}} client={client}><SnowcrossPhoneCard /></PlayerProvider>);
};

describe('the knockout on a phone', () => {
  const four = ['a1', 'b1', 'a2', 'b2'];
  const onDeck = knockout({ '0.0': { riders: four, state: 'on_deck' }, '0.1': { riders: ['a3', 'b3', 'a4', 'b4'] }, '0.2': { riders: ['a5', 'b5', 'a6', 'b6'] } }, { next: ['a3', 'b3', 'a4', 'b4'] });

  it('on deck: the call, the count to the gate, the riders by lane, and the live gauge', () => {
    const html = draw('b2', raw('board', four, onDeck, { status: 'on_deck', team: 'B', heat: { round: 0, heat: 0 }, racesAway: 0 }, 3));
    expect(html).toContain('data-testid="snowcross-event-card" data-status="on_deck"');
    expect(html).toContain('data-testid="snowcross-status-on_deck"');
    expect(html).toContain('data-testid="snowcross-gate-count"');
    expect(html).toContain('data-testid="snowcross-gauge"');
    expect(html).toContain('Lane 4');
    expect(html).toContain('You ride next');
    expect(html).toContain('data-testid="snowcross-phone-bracket"');
  });
  it('on the hill in lane 4: the controller, a place among four, the heat by name, and no bracket', () => {
    const riding = knockout({ '0.0': { riders: four, state: 'riding' } });
    const html = draw('b2', raw('racing', four, riding, { status: 'riding', team: 'B' }, 3));
    expect(html).toContain('data-testid="snowcross-card" data-status="riding"');
    expect(html).toMatch(/data-testid="snowcross-place" data-place="1">1st of 4</);
    expect(html).toContain('Round one, heat 1');
    expect(html).toContain('data-testid="snowcross-jump"');
    expect(html).toContain('--team:#18b88a');
    expect(html).not.toContain('snowcross-phone-bracket');
    // lane 1 is last of the four
    expect(draw('a1', raw('racing', four, riding, { status: 'riding', team: 'A' }, 0))).toContain('4th of 4');
    // the shared screen's rule: riders within a metre of the rider ahead share that rider's place, and no place in the gate
    const level = (stage: string, s: number[]) => { const view = raw(stage, four, riding, { status: 'riding', team: 'B' }, 3); view.race.r.forEach((r, i) => { r.s = s[i]; }); return view; };
    expect(draw('b2', level('racing', [100.6, 100.4, 100.9, 100]))).toMatch(/data-testid="snowcross-place" data-place="1">1st of 4</);
    expect(draw('b2', level('racing', [140, 100.4, 100.9, 100]))).toMatch(/data-testid="snowcross-place" data-place="2">2nd of 4</);
    expect(draw('b2', level('gate', [0.02, 0.01, 0.03, 0]))).toMatch(/data-testid="snowcross-place" data-place="0">Gate</);
  });
  it('the other statuses each have their card, over the bracket', () => {
    const cases: [string, MyEventView, string][] = [
      ['a3', { status: 'next', team: 'A', heat: { round: 0, heat: 1 }, racesAway: 1 }, 'next'],
      ['a5', { status: 'waiting', team: 'A', heat: { round: 0, heat: 2 }, racesAway: 2 }, 'waiting'],
    ];
    for (const [me, my, card] of cases) {
      const html = draw(me, raw('board', four, onDeck, my, null));
      expect(html, card).toContain(`data-status="${card}"`);
      expect(html, card).toContain(`data-testid="snowcross-status-${card}"`);
      expect(html, card).toContain('data-testid="snowcross-phone-bracket"');
      expect(html, card).not.toContain('snowcross-gauge');
    }
    const lost = knockout({ '0.0': { riders: four, state: 'done', lines: [{ id: 'a1', place: 1, ms: 40000, m: 900 }, { id: 'b1', place: 2, ms: 41000, m: 900 }, { id: 'a2', place: 3, ms: 42000, m: 900 }, { id: 'b2', place: 4, m: 600 }] } },
      { out: ['a2', 'b2'], outIn: { a2: 'round1', b2: 'round1' }, through: ['a1'], bestOfRest: ['b1'], at: { round: 0, heat: 1 }, heatNo: 2 });
    expect(draw('b2', raw('board', ['a3', 'b3'], lost, { status: 'out', team: 'B', outIn: 'round1', last: { round: 'round1', place: 4 } }, null))).toContain('data-status="out"');
    expect(draw('b1', raw('board', ['a3', 'b3'], lost, { status: 'waiting', team: 'B', last: { round: 'round1', place: 2, ms: 41000 } }, null))).toContain('data-status="holding"');
    expect(draw('a1', raw('board', ['a3', 'b3'], lost, { status: 'through', team: 'A', last: { round: 'round1', place: 1, ms: 40000 } }, null))).toContain('data-status="through"');
    expect(draw('b2', raw('result', [], { ...lost, at: { round: 0, heat: 0 } }, { status: 'out', team: 'B', outIn: 'round1', last: { round: 'round1', place: 4 } }, null))).toContain('data-status="result"');
  });
  it('where the top two of a heat go on: second is told it is through on the result, then has the through card; third is out', () => {
    const three = ['a1', 'b1', 'a2'];
    const ev = knockout({ '0.0': { riders: three, state: 'done', lines: [{ id: 'a1', place: 1, ms: 40000, m: 900 }, { id: 'b1', place: 2, ms: 41000, m: 900 }, { id: 'a2', place: 3, m: 600 }] }, '0.1': { riders: ['a3', 'b2', 'b3'] } },
      { through: ['a1', 'b1'], out: ['a2'], outIn: { a2: 'round1' }, heatsInRound: 2, next: ['a3', 'b2', 'b3'] }, planFor(6));
    const second: MyEventView = { status: 'through', team: 'B', last: { round: 'round1', place: 2, ms: 41000 } };
    const result = draw('b1', raw('result', [], ev, second, null));
    expect(result).toContain('data-status="result"');
    expect(result).toContain('2nd in your heat: through!');
    expect(result).toContain('Through to the semi-finals.');
    const later = draw('b1', raw('board', ['a3', 'b2', 'b3'], { ...ev, at: { round: 0, heat: 1 }, heatNo: 2, next: [] }, second, null));
    expect(later).toContain('data-status="through"');
    expect(later).toContain('Through to the semi-finals!');
    expect(later).toContain('2nd in your heat in 41.0 s.');
    const third = draw('a2', raw('result', [], ev, { status: 'out', team: 'A', outIn: 'round1', last: { round: 'round1', place: 3 } }, null));
    expect(third).toContain('3rd in your heat');
    expect(third).not.toContain('through!');
    expect(third).toContain('That is you out.');
    // called for the heat: what it is for
    const called = knockout({ '0.0': { riders: three, state: 'on_deck' } }, { heatsInRound: 2 }, planFor(6));
    expect(draw('a1', raw('board', three, called, { status: 'on_deck', team: 'A', heat: { round: 0, heat: 0 }, racesAway: 0 }, 0))).toContain('Finish in the top two to reach the semi-finals.');
  });
  it('a phone not in the event watches it, with the bracket', () => {
    const html = draw('late', raw('racing', four, onDeck, undefined, null));
    expect(html).toContain('data-status="watch"');
    expect(html).toContain('data-testid="snowcross-phone-bracket"');
  });
  it('the duel keeps its controller', () => {
    const html = draw('a1', raw('racing', ['a1', 'b1'], undefined, undefined, 0), 'direct_duel');
    expect(html).toContain('data-testid="snowcross-card"');
    expect(html).toContain('You vs B1');
    expect(html).not.toContain('snowcross-event-card');
  });
});

describe('the briefing says which form is played', () => {
  const brief = (mode: string, view: unknown) => {
    const g = game(view, mode);
    const av = { ...(g.arenaView as ArenaView), lifecycle: 'briefing', briefing: { ready: [] } } as ArenaView;
    return renderToStaticMarkup(<Briefing game={g} av={av} label="North Pole Snowboard Cross" emoji="🏂" rules="" now={0} where="tv" />);
  };
  it('the knockout: its own lines, for its plan', () => {
    const html = brief('captain_teams', raw('board', [], knockout({})));
    for (const l of knockoutHowTo(planFor(12))) expect(html).toContain(l.replace(/'/g, '&#x27;'));
    expect(html).not.toContain(PREVIEW_HOW_TO.north_pole_snowboard_cross[0]);
  });
  it('the knockout of six: the top two of each heat', () => {
    const html = brief('captain_teams', raw('board', [], knockout({}, { heatsInRound: 2 }, planFor(6))));
    expect(html).toContain('Top two of each heat reach the semi-finals. The rest are out.');
    for (const l of knockoutHowTo(planFor(6))) expect(html).toContain(l.replace(/'/g, '&#x27;'));
  });
  it('the duel: the duel\'s lines', () => {
    const html = brief('direct_duel', raw('gate', ['a1', 'b1'], undefined));
    expect(html).toContain(PREVIEW_HOW_TO.north_pole_snowboard_cross[0]);
  });
});
