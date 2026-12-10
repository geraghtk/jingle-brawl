// The knockout on the shared screen, from real events: fields of 2 to 16 riders are run on the runtime from the
// first call to the podium, and at every stage the words (./eventwords), the bracket board (./Bracket) and the
// stage (host/SnowcrossStage) are checked against what the room says. The stage is drawn without a browser, so
// this checks what is on it and the ids a browser test finds, not how it looks.
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { arenaDeadline, arenaOf, startArena } from '../../core/minigames/runtime';
import type { SnowcrossState } from '../../core/minigames/snowcross/snowcross';
import { snowcrossView } from '../../core/minigames/snowcross/view';
import type { SnowcrossView } from '../../core/minigames/snowcross/view';
import { nameOf } from '../../core/names';
import { projectGame } from '../../core/projection';
import { rng } from '../../core/rng';
import { apply, NOW, table } from '../../core/testkit';
import { Tx } from '../../core/tx';
import type { Game } from '../../core/types';
import { HostProvider } from '../../host/HostContext';
import { PackPanes, SnowcrossStage } from '../../host/SnowcrossStage';
import type { RoomClient } from '../../net/client';
import { Bracket } from './Bracket';
import { heatTitle, resultNotes, rowOutcome, stakeLine, thenLine } from './eventwords';
import { drawnPanes, packsFor } from './fx';
import { TeamShowcase } from './Showcase';

const ID = 'north_pole_snowboard_cross';
const DASH = /[—–]/;
const NAMES = ['Ali', 'Bot Sprinkle', 'Maximiliana Featherstone', 'Jo', 'Priya', 'Bartholomew', 'Zed', 'Mary-Jane', 'Oluwaseun', 'Kit', 'Fernando', 'Bea', 'Wolfgang', 'Ida', 'Christopher', 'Mo'];
const ids = (n: number) => Array.from({ length: n }, (_, i) => `p${i + 1}`);
const client = { send: async () => ({ ok: true }), onLog: () => () => {} } as unknown as RoomClient;
const count = (html: string, needle: string | RegExp) => html.split(needle).length - 1;

interface Snap { stage: string; now: number; tv: Game; v: SnowcrossView }
/** A whole knockout of `n` riders, the room's deadlines run one after another; a picture of what the shared
 *  screen is told at every change of stage. `away(g)`: who is out of the room for the heat on deck. */
function play(n: number, mode: 'captain_teams' | 'direct_duel' = 'captain_teams', away: (heat: string[], at: number) => string[] = () => []): Snap[] {
  let g: Game = table(n);
  ids(n).forEach((id, i) => { g.players![id] = { ...g.players![id], name: NAMES[i] }; });
  g.currentTurn = { phase: 'duel', challengerId: 'p1', defenderId: 'p2', pot: 2 };
  const tx = new Tx(g);
  const started = startArena(tx, ID, { mode, participants: mode === 'direct_duel' ? ['p1', 'p2'] : ids(n), duelists: ['p1', 'p2'], config: { course: 2 } }, { now: NOW, rng: rng(3) });
  expect(started.error).toBeUndefined();
  g = apply(g, tx.plan());
  const snaps: Snap[] = [];
  const st = () => arenaOf(g)!.state as SnowcrossState;
  const snap = (now: number) => { const tv = projectGame(g, { kind: 'tv' }, now); snaps.push({ stage: st().stage, now, tv, v: snowcrossView((tv.arenaView as { view: unknown }).view) }); };
  const present = () => {
    if (st().stage !== 'board' || !st().event) return;
    const gone = away(st().order, st().event!.at);
    g = { ...g, players: Object.fromEntries(Object.entries(g.players!).map(([id, p]) => [id, { ...p, connected: !gone.includes(id) }])) };
  };
  snap(NOW);
  present();
  for (let steps = 0; steps < 30000 && arenaOf(g)!.lifecycle === 'active' && arenaOf(g)!.deadlines.length; steps++) {
    const d = [...arenaOf(g)!.deadlines].sort((x, y) => x.at - y.at)[0];
    const was = `${st().stage}:${st().event?.at}`;
    g = apply(g, arenaDeadline(g, d.id, { now: d.at, rng: rng(3) }));
    if (`${st().stage}:${st().event?.at}` !== was) { snap(d.at); present(); }
  }
  expect(st().stage).toBe('done');
  return snaps;
}
const stageOf = (s: Snap) => renderToStaticMarkup(<HostProvider room="ABCD" game={s.tv} client={client} tv><SnowcrossStage /></HostProvider>);
/** The same moment with the riders somewhere else on the hill (`s` metres down it, by lane on the hill). */
function moved(snap: Snap, s: number[]): Snap {
  const tv = structuredClone(snap.tv), view = (tv.arenaView as unknown as { view: { race: { r: { s: number }[] } } }).view;
  s.forEach((m, i) => { view.race.r[i].s = m; });
  return { ...snap, tv, v: snowcrossView(view) };
}
const boardOf = (s: Snap, where: 'tv' | 'phone' = 'tv', me?: string) => renderToStaticMarkup(<Bracket event={s.v.event!} game={s.tv} where={where} me={me} />);

describe.each(Array.from({ length: 15 }, (_, i) => i + 2))('a knockout of %i riders, start to podium', (n) => {
  const snaps = play(n);
  const name = (s: Snap) => (id: string) => nameOf(s.tv, id, 'Rider');

  it('every call has a true heading, a stake from the plan and somebody to get ready', () => {
    const boards = snaps.filter((s) => s.stage === 'board');
    expect(boards).toHaveLength(snaps[0].v.event!.plan.races);
    for (const s of boards) {
      const e = s.v.event!, round = e.plan.rounds[e.at!.round];
      const title = heatTitle(e.roundName, e.heatNo, e.heatsInRound);
      expect(title).toBe(round.name === 'final' ? 'The final' : round.name === 'semi' ? `Semi-final ${e.heatNo} of 2` : `Round one · Heat ${e.heatNo} of ${round.heats.length}`);
      expect(stakeLine(e.plan, e.at!.round)).toBe(e.at!.round === e.plan.rounds.length - 1 ? 'For gold, and the duel'
        : `${round.through > 1 ? 'Top two go through' : e.plan.rounds[e.at!.round + 1].name === 'final' ? 'Winner rides for gold' : 'Winner goes through'}${round.fastestLosers ? '. Fastest loser too.' : ''}`);
      const then = thenLine(e, name(s));
      expect(then.startsWith('Then: ')).toBe(true);
      if (e.next.length) for (const id of e.next) expect(then).toContain(name(s)(id));
      for (const text of [title, then]) expect(text).not.toMatch(DASH);
      // nobody on deck has an outcome yet
      for (const id of s.v.order) expect(rowOutcome(e, e.at!.round, e.at!.heat, id)).toEqual({ state: 'on_deck', time: '', tag: '' });
    }
  });

  it('every result says who rides on, and its rows agree with the room', () => {
    for (const s of snaps.filter((x) => x.stage === 'result')) {
      const e = s.v.event!, at = e.at!, heat = e.rounds[at.round].heats[at.heat], lines = heat.lines!;
      const notes = resultNotes(e, at.round, at.heat, name(s));
      // (as many as the plan sends on from a heat: its winner, or its top two by name)
      const on = lines.filter((l) => !l.dns && l.place <= e.plan.rounds[at.round].through).map((l) => l.id);
      expect(notes[0]).toBe(on.length > 1 ? `${name(s)(on[0])} and ${name(s)(on[1])} go through`
        : `${name(s)(lines[0].id)} ${e.plan.rounds[at.round + 1].name === 'final' ? 'rides for gold' : 'goes through'}`);
      for (const text of notes) expect(text).not.toMatch(DASH);
      expect(rowOutcome(e, at.round, at.heat, lines[0].id)).toMatchObject({ state: 'through', tag: 'through' });
      for (const l of lines.slice(1)) {
        const o = rowOutcome(e, at.round, at.heat, l.id);
        // the room's own lists: a loser holds a fastest-loser place, has gone through on one, or is out
        const seeded = e.rounds[at.round + 1].heats.some((h) => h.riders.length > 0);
        const want = on.includes(l.id) ? 'through' : seeded ? (e.rounds[at.round + 1].heats.some((h) => h.riders.includes(l.id)) ? 'lucky' : 'out') : e.bestOfRest.includes(l.id) ? 'holding' : 'out';
        if (on.includes(l.id)) expect(e.through).toContain(l.id);
        expect(o.state, `${l.id} in ${at.round}.${at.heat}`).toBe(want);
        if (want === 'out') expect(e.out).toContain(l.id);
        expect(o.time).toMatch(l.ms != null ? /^\d+\.\d s$/ : /^\d+ m$/);
      }
      if (e.bestOfRest.length) expect(notes.join(' ')).toContain('Fastest loser so far');
    }
  });

  it('when a round is in, the rows that went on are exactly the riders of the next round', () => {
    const last = snaps.at(-1)!.v.event!;
    last.rounds.slice(0, -1).forEach((r, round) => {
      const on = r.heats.flatMap((h, heat) => h.riders.filter((id) => ['through', 'lucky', 'bronze'].includes(rowOutcome(last, round, heat, id).state) && last.rounds[round + 1].heats.some((x) => x.riders.includes(id))));
      expect([...on].sort()).toEqual(last.rounds[round + 1].heats.flatMap((h) => h.riders).sort());
      const lucky = r.heats.flatMap((h, heat) => h.riders.filter((id) => rowOutcome(last, round, heat, id).state === 'lucky'));
      // (a fastest loser who went on to win bronze reads "bronze")
      expect(lucky.length).toBeLessThanOrEqual(last.plan.rounds[round].fastestLosers);
    });
  });

  it('after the final the medals are on the rows that won them', () => {
    const e = snaps.at(-1)!.v.event!, podium = e.podium!;
    const states = e.rounds.flatMap((r, round) => r.heats.flatMap((h, heat) => h.riders.map((id) => [id, rowOutcome(e, round, heat, id).state] as const)));
    ['gold', 'silver', 'bronze'].slice(0, podium.length).forEach((medal, k) => {
      expect(states.filter(([, s]) => s === medal).map(([id]) => id)).toEqual([podium[k]]);
    });
    const html = boardOf(snaps.at(-1)!);
    podium.forEach((id, k) => expect(html).toContain(`data-testid="snowcross-medal-${['gold', 'silver', 'bronze'][k]}" data-state="${['gold', 'silver', 'bronze'][k]}" data-player="${id}"`));
  });

  it('the opening board holds every rider once, the heats the plan has, and quiet places for rounds not drawn', () => {
    const s = snaps[0], e = s.v.event!, html = boardOf(s);
    expect(html).toContain(`data-testid="snowcross-bracket" data-where="tv" data-shape="${e.plan.rounds.length >= 3 ? 'three' : e.plan.rounds.length === 2 ? 'two' : 'one'}" data-entrants="${n}"`);
    for (const id of ids(n)) expect(count(html, `data-player="${id}"`), id).toBe(1);
    e.plan.rounds.forEach((r, round) => r.heats.forEach((_size, heat) => expect(html).toContain(`data-testid="snowcross-heat-${round}-${heat}" data-state="${round === 0 ? (heat === 0 ? 'on_deck' : 'waiting') : 'waiting'}"`)));
    const later = e.plan.rounds.slice(1).reduce((sum, r) => sum + r.heats.reduce((a, b) => a + b, 0), 0);
    expect(count(html, 'data-state="open" aria-hidden')).toBe(later);
    expect(count(html, 'mo-pulse')).toBe(1);                                    // the heat on deck, and only it
    expect(html.includes('data-testid="snowcross-best-of-rest"')).toBe(e.plan.rounds[0].fastestLosers > 0);
    expect(count(html, /data-testid="snowcross-medal-(?:gold|silver|bronze)" data-state="open"/)).toBe(3);
    for (const who of NAMES.slice(0, n)) expect(html).toContain(who);
    expect(html).not.toMatch(DASH);
  });

  it('a rider knocked out stays on the board, dimmed; the phone marks its own rider', () => {
    const s = snaps.at(-1)!, e = s.v.event!;
    const html = boardOf(s), phone = boardOf(s, 'phone', 'p1');
    for (const id of e.out.filter((x) => !e.podium!.includes(x))) expect(html).toMatch(new RegExp(`class="sxb-row is-(out|dns)"[^>]*data-player="${id}"`));
    expect(phone).toContain('data-where="phone"');
    expect(phone).toMatch(/class="sxb-row is-\w+ me"[^>]*data-player="p1"/);
    expect(phone).not.toMatch(/class="sxb-row is-\w+ me"[^>]*data-player="p2"/);
    expect(html).not.toContain(' me"');
  });

  it('the stage: the board with the call, then a plate, a tag and a runner for every lane, then the result', () => {
    const board = snaps[0], e = board.v.event!;
    const b = stageOf(board);
    expect(b).toContain('data-testid="snowcross-stage" data-stage="board"');
    expect(b).toContain('data-testid="snowcross-board" data-opening="1"');
    expect(b).toContain(`data-testid="snowcross-upnext" data-riders="${board.v.order.length}"`);
    expect(count(b, /data-testid="snowcross-upnext-rider-\d"/)).toBe(board.v.order.length);
    expect(b).toContain('First up');
    expect(b).toContain(heatTitle(e.roundName, e.heatNo, e.heatsInRound));
    expect(b).toContain('data-testid="snowcross-call-clock"');
    expect(b).toContain('data-testid="snowcross-then"');
    expect(b).toContain('data-testid="snowcross-bracket"');
    expect(b).not.toContain('snowcross-plate-');                                 // no race furniture under the board
    expect(b).not.toContain('snowcross-course');
    const gate = snaps.find((s) => s.stage === 'gate')!, lanes = gate.v.order.length;
    const g = stageOf(gate);
    expect(g).toContain(`data-stage="gate" data-seed="${gate.v.seed}" data-riders="${lanes}" data-form="knockout"`);
    expect(count(g, /data-testid="snowcross-plate-\d"/)).toBe(lanes);
    expect(count(g, /data-testid="snowcross-tag-\d"/)).toBe(lanes);
    // in the gate everyone is in one picture: one panel, with every lane in it
    expect(g).toContain('data-testid="snowcross-panes" data-n="1"');
    expect(count(g, /data-testid="snowcross-pane-\d"/)).toBe(1);
    expect(g).toContain(`data-testid="snowcross-pane-0" data-riders="${gate.v.order.map((_id, i) => i).join(',')}"`);
    expect(g).not.toContain('data-place="1"');                                  // and nobody has a place yet
    expect(count(g, /data-testid="snowcross-runner-\d"/)).toBe(lanes);
    expect(count(g, /data-testid="snowcross-speed-\d"/)).toBe(lanes);
    expect(g).toContain('data-testid="snowcross-heat-title"');
    expect(g).toContain(stakeLine(e.plan, 0));
    expect(g).not.toContain('data-testid="snowcross-board"');
    expect(g).not.toContain('data-testid="snowcross-split"');                   // (the duel's divider)
    const result = snaps.find((s) => s.stage === 'result');
    if (result) {
      const r = stageOf(result), at = result.v.event!.at!, lines = result.v.event!.rounds[at.round].heats[at.heat].lines!;
      expect(r).toContain('data-testid="snowcross-result" data-walkover="0"');
      expect(count(r, /data-testid="snowcross-result-row-\d"/)).toBe(lines.length);
      expect(r).toContain(`data-testid="snowcross-result-row-0" data-state="through" data-player="${lines[0].id}" data-place="1"`);
      expect(r).toContain('data-testid="snowcross-result-notes"');
      expect(r).not.toMatch(DASH);
    } else expect(e.plan.races).toBe(1);
    const done = stageOf(snaps.at(-1)!);
    expect(done).toContain('data-stage="done"');
    expect(done).not.toContain('snowcross-result');                              // the shared ending has the podium: no card of ours
    expect(done).not.toContain('snowcross-board');
    for (const html of [b, g, done]) expect(html).not.toMatch(DASH);
  });
});

describe('heats of three and four', () => {
  it('twelve riders: three heats of four, bibs gold, blue, violet and ink in lane order, and a place for the best of the rest', () => {
    const snaps = play(12), racing = snaps.find((s) => s.stage === 'racing')!;
    expect(racing.v.order).toHaveLength(4);
    const html = stageOf(racing);
    expect([...html.matchAll(/data-testid="snowcross-plate-(\d)" data-player="(\w+)" data-bib="(\w+)"/g)].map((m) => [m[1], m[2], m[3]]))
      .toEqual(racing.v.order.map((id, i) => [String(i), id, ['gold', 'blue', 'violet', 'ink'][i]]));
    expect(html).toContain('data-testid="snowcross-panes" data-n="1"');           // (one picture until the scene says the field has broken up)
    expect(html).toContain('data-testid="snowcross-pane-0" data-riders="0,1,2,3"');
    expect(html).not.toContain('data-testid="snowcross-gap"');                   // the gap readout is for two riders
    for (const lane of [0, 1, 2, 3]) expect(html).toContain(`data-testid="snowcross-place-${lane}"`);
    // after the first heat: its fastest loser holds the place, on the board and in the strip
    const second = snaps.filter((s) => s.stage === 'board')[1], e = second.v.event!;
    expect(e.bestOfRest).toHaveLength(1);
    const board = boardOf(second);
    expect(board).toContain('data-testid="snowcross-best-of-rest" data-holders="1"');
    expect(board).toContain(`data-testid="snowcross-rest-${e.bestOfRest[0]}"`);
    expect(board).toMatch(new RegExp(`class="sxb-row is-holding"[^>]*data-testid="snowcross-row-0-0-${e.bestOfRest[0]}"`));
    expect(board).toContain('class="sxb sxb-tv dense"');
    expect(stageOf(second)).toContain('data-opening="0"');
    expect(stageOf(second)).toContain('Up next');
  });
  it('two riders on the hill keep the gap readout', () => {
    const racing = play(4).find((s) => s.stage === 'racing')!;
    expect(stageOf(racing)).toContain('data-testid="snowcross-gap"');
  });
});

describe('the panels: one for each pack of riders', () => {
  const panes = (packs: number[][], bibs = [0, 1, 2, 3], held: boolean[] = []) => renderToStaticMarkup(<PackPanes panes={drawnPanes(packs, held)} bibs={bibs} />);
  const list = (html: string) => [...html.matchAll(/class="(sxe-pane[^"]*)" data-testid="snowcross-pane-(\d)" data-riders="([\d,]*)" style="([^"]*)"/g)].map((m) => ({ cls: m[1], k: m[2], riders: m[3], style: m[4] }));
  it('leaders and chasers: two halves, the leaders on the left, each edged in white with its lanes listed', () => {
    const html = panes(packsFor([300, 250, 296, 255], null));
    expect(html).toContain('data-testid="snowcross-panes" data-n="2"');
    const got = list(html);
    expect(got.map((p) => [p.k, p.riders, p.cls])).toEqual([['0', '0,2', 'sxe-pane shared'], ['1', '1,3', 'sxe-pane shared']]);
    expect(got[0].style).toContain('left:0%'); expect(got[0].style).toContain('width:50%');
    expect(got[1].style).toContain('left:50%');
    for (const p of got) expect(p.style).toContain('--bib:#fff');
  });
  it('a rider alone has a panel edged in their own bib; three packs are three strips, four a grid', () => {
    const three = list(panes([[2], [0, 1], [3]]));
    expect(three.map((p) => [p.riders, p.cls])).toEqual([['2', 'sxe-pane'], ['0,1', 'sxe-pane shared'], ['3', 'sxe-pane']]);
    expect(three[0].style).toContain('--bib:#8a7bff');                           // violet, lane 3
    expect(three[2].style).toContain('--bib:#0d1018');                           // ink, lane 4
    expect(three[1].style).toContain('--bib:#fff');
    const four = list(panes([[3], [1], [0], [2]]));
    expect(four.map((p) => p.riders)).toEqual(['3', '1', '0', '2']);
    expect(four[3].style).toContain('left:50%'); expect(four[3].style).toContain('top:50%');
    expect(panes([[0, 1, 2, 3]])).toContain('data-n="1"');
  });
  it('a pack its camera cannot hold: the edges are of the panels drawn (a panel a rider), not of the pack', () => {
    // the leaders are let go of: four panels in a grid, the two leaders' own first, each in its bib
    const got = list(panes([[2, 3], [0], [1]], [0, 1, 2, 3], [false, true, true]));
    expect(got.map((p) => [p.riders, p.cls])).toEqual([['2', 'sxe-pane'], ['3', 'sxe-pane'], ['0', 'sxe-pane'], ['1', 'sxe-pane']]);
    expect(got.map((p) => p.style.includes('width:50%') && p.style.includes('height:50%'))).toEqual([true, true, true, true]);
    expect(got[1].style).toContain('left:50%'); expect(got[1].style).toContain('top:0%');
    expect(got[2].style).toContain('left:0%'); expect(got[2].style).toContain('top:50%');
    // held, the same packs are three strips
    expect(list(panes([[2, 3], [0], [1]])).map((p) => p.riders)).toEqual(['2,3', '0', '1']);
  });
  it('how a press of Jump went is over the rider it belongs to, not loose under the plates', () => {
    const racing = play(12).find((s) => s.stage === 'racing')!;
    const tv = structuredClone(racing.tv), view = (tv.arenaView as unknown as { view: { race: { events: unknown[] } } }).view;
    view.race.events = [{ n: 7, at: Date.now(), kind: 'pop', who: 2, q: 0.7, grade: 'good' }];
    const html = stageOf({ ...racing, tv, v: snowcrossView(view) });
    expect(html).toMatch(/data-testid="snowcross-tag-2"[^>]*>(?:(?!data-testid="snowcross-tag-).)*data-testid="snowcross-pop-2">Good</s);
    const plates = html.slice(html.indexOf('data-testid="snowcross-plates"'), html.indexOf('data-testid="snowcross-course"'));
    expect(plates).not.toContain('snowcross-pop-');
    expect(count(html, 'snowcross-pop-')).toBe(1);
  });
  it('a panel lists the bibs its riders were called in, not their places on the hill', () => {
    expect(list(panes([[0], [1]], [0, 2])).map((p) => p.riders)).toEqual(['0', '2']);
    expect(list(panes([[0], [1]], [0, 2]))[1].style).toContain('--bib:#8a7bff');
  });
});

describe('places on the plates', () => {
  const placesOf = (html: string) => [...html.matchAll(/class="(sxe-plate[^"]*)"[^>]*data-testid="snowcross-plate-(\d)"[^>]*data-place="(\d)"/g)].map((m) => [m[2], m[3], m[1].includes('lead')]);
  const racing = play(12).find((s) => s.stage === 'racing')!;
  it('off the gate, riders a stride apart are all 1st and nobody is marked as leading', () => {
    expect(placesOf(stageOf(moved(racing, [14.2, 14.0, 14.6, 14.3])))).toEqual([['0', '1', false], ['1', '1', false], ['2', '1', false], ['3', '1', false]]);
  });
  it('a rider clear in front leads; riders level behind share a place', () => {
    expect(placesOf(stageOf(moved(racing, [14.2, 14.0, 14.6, 40])))).toEqual([['0', '2', false], ['1', '2', false], ['2', '2', false], ['3', '1', true]]);
    expect(placesOf(stageOf(moved(racing, [100, 80, 60, 40])))).toEqual([['0', '1', true], ['1', '2', false], ['2', '3', false], ['3', '4', false]]);
  });
  it('the duel: no "1st" in the gate or while they are level, then on the plate of the rider in front', () => {
    const duel = play(2, 'direct_duel');
    const lead = (s: Snap) => [...stageOf(s).matchAll(/class="(sx-plate s\d[^"]*)"[^>]*data-place="(\d)"/g)].map((m) => [m[1].includes(' lead'), m[2]]);
    const gate = duel.find((s) => s.stage === 'gate')!, ride = duel.find((s) => s.stage === 'racing')!;
    expect(lead(moved(gate, [0.02, 0]))).toEqual([[false, '0'], [false, '0']]);
    expect(lead(moved(ride, [50.4, 50]))).toEqual([[false, '1'], [false, '1']]);
    expect(stageOf(moved(ride, [50.4, 50]))).toContain('<b>Level</b>');
    expect(lead(moved(ride, [50, 62]))).toEqual([[false, '2'], [true, '1']]);
    expect(lead(moved(ride, [62, 50]))).toEqual([[true, '1'], [false, '2']]);
  });
});

describe('riders who are not there', () => {
  it('one of three does not start: their plate says so, nobody of theirs is on the hill, and the others keep their bibs', () => {
    const snaps = play(9, 'captain_teams', (heat, at) => (at === 0 ? [heat[1]] : []));
    const gate = snaps.find((s) => s.stage === 'gate')!, called = snaps[0].v.order;
    expect(gate.v.order).toEqual([called[0], called[2]]);
    const html = stageOf(gate);
    expect(count(html, /data-testid="snowcross-plate-\d"/)).toBe(3);
    expect(html).toContain(`data-testid="snowcross-plate-1" data-player="${called[1]}" data-bib="blue" data-state="dns"`);
    expect(html).toContain('Did not start');
    expect(html).toContain(`data-testid="snowcross-plate-2" data-player="${called[2]}" data-bib="violet" data-state="riding"`);
    // two riders on the hill: two tags, two runners and one panel, in the bibs they were called in
    expect([...html.matchAll(/data-testid="snowcross-tag-(\d)"/g)].map((m) => m[1])).toEqual(['0', '2']);
    expect(count(html, /data-testid="snowcross-runner-\d"/)).toBe(2);
    expect(html).toContain('data-testid="snowcross-pane-0" data-riders="0,2"');
    expect(boardOf(gate)).toMatch(new RegExp(`class="sxb-row is-dns"[^>]*data-player="${called[1]}"`));
  });
  it('only one of a heat is there: a walkover, said plainly', () => {
    const snaps = play(8, 'captain_teams', (heat, at) => (at === 0 ? heat.slice(1) : []));
    const result = snaps.find((s) => s.stage === 'result')!, called = snaps[0].v.order;
    const html = stageOf(result);
    expect(html).toContain('data-testid="snowcross-result" data-walkover="1"');
    expect(html).toContain(`${nameOf(result.tv, called[0], '')} rides alone and goes through`);
    expect(html).toContain('did not start');
    expect(boardOf(result)).toContain('Walkover');
  });
});

describe('the duel is as it was', () => {
  const snaps = play(2, 'direct_duel');
  it('two plates in the sides\' colours, the gap between them, the divider, and nothing of the knockout', () => {
    for (const s of snaps) {
      const html = stageOf(s);
      expect(html).toContain('data-form="duel"');
      expect(html).toContain('class="sx-plate s0');
      expect(html).toContain('class="sx-plate s1');
      expect(html).toContain('--team:#ff3366');
      expect(html).toContain('--team:#18b88a');
      expect(html).toContain('data-testid="snowcross-gap"');
      expect(html).toContain('data-testid="snowcross-split"');
      expect(html).toContain('aria-label="Two riders racing down a snowboard cross course"');
      expect(html).not.toContain('sxe-');
      expect(html).not.toContain('snowcross-bracket');
    }
    expect(snaps.map((s) => s.stage)).toEqual(['gate', 'racing', 'done']);
  });
});

describe('the teams before the start', () => {
  it.each([3, 8, 16])('%i riders: both teams, every rider once in a window, captains first', (n) => {
    const s = play(n)[0], e = s.v.event!;
    const html = renderToStaticMarkup(<TeamShowcase event={e} game={s.tv} />);
    expect(html).toContain('data-testid="snowcross-showcase" data-form="teams"');
    expect(count(html, 'data-sx-window')).toBe(n);
    for (const t of e.teams) {
      expect(html).toContain(`data-testid="snowcross-showcase-team-${t.teamId}" data-riders="${t.memberIds.length}"`);
      const at = html.indexOf(`snowcross-showcase-team-${t.teamId}`);
      expect(html.slice(at).indexOf(`snowcross-showcase-rider-${t.captainId}"`)).toBe(html.slice(at).indexOf('snowcross-showcase-rider-'));
      expect(html).toContain(`Team ${nameOf(s.tv, t.captainId, '')}`);
    }
    expect(count(html, '<canvas')).toBe(1);                                      // one 3D picture for all of them
    expect(html).not.toMatch(DASH);
  });
});
