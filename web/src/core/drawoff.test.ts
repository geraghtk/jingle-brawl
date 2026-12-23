// AI Art Critic, the duel game: the two duellists draw, the critic's higher score wins the duel;
// when the critic can't decide, nobody wins by default and the host picks.
import { describe, expect, it } from 'vitest';
import * as DO from './drawoff';
import * as G from './duelgame';
import { hostAuto } from './hostauto';
import { projectGame, HIDDEN_DRAWING } from './projection';
import { rng } from './rng';
import { HOST, offers, perform } from './table';
import { dispatch, parseIntent } from './intents';
import { apply, NOW, table } from './testkit';
import type { Game, Settings } from './types';
import { chipsOf } from './testkit';

const ctx = (now = NOW, seed = 3) => ({ now, rng: rng(seed) });

/** A duel the wheel turned into AI Art Critic (the only game on, unless `settings` adds others); the duellists not yet asked. */
function startedDrawOff(settings: Settings = {}, tweak: (g: Game) => void = () => {}): Game {
  const g = table(4, { duelPick: 'wheel', duelGames: [], duelAppGames: ['draw_off'], voteWindow: 0, aiCriticBackend: 'openai', ...settings });
  g.gifts = { gA: { name: 'Gift A', ownerId: 'p1', naughtyLevel: 0 } };
  g.players!.p1.giftId = 'gA';
  g.currentTurn = { phase: 'duel', challengerId: 'p2', defenderId: 'p1', giftId: 'gA', pot: 2 };
  tweak(g);
  let x = g;
  for (let seed = 3; x.currentTurn?.duelGame?.app !== 'draw_off'; seed++) x = apply(g, G.spinDuelGame(g, ctx(NOW, seed)));   // (a seed the wheel lands on it with)
  x = apply(x, G.startDuelApp(x, ctx()));
  return x;
}
/** Both duellists have said yes to the critic's company: the prompt is up. */
function drawOffDuel(): Game {
  let g = startedDrawOff();
  expect(mgOf(g).phase).toBe('consent');
  for (const p of ['p2', 'p1']) g = apply(g, perform(g, p, { type: 'drawoff_consent', ok: true }, ctx()));
  expect(mgOf(g).phase).toBe('prompt_reveal');
  return g;
}
/** Run the automatic step due now (as the server would). */
const step = (g: Game, now: number) => { const s = hostAuto(g).find((x) => (x.at || now) <= now); return s ? apply(g, s.run(g, ctx(now))) : g; };
const mgOf = (g: Game) => g.minigame as DO.DrawOff;

function drawn(): Game {
  let g = drawOffDuel();
  expect(g.currentTurn?.phase).toBe('minigame_draw_off');
  expect(mgOf(g).participants).toEqual(['p2', 'p1']);
  g = step(g, mgOf(g).promptRevealEndTime);                      // prompt → drawing
  expect(mgOf(g).phase).toBe('drawing');
  g = apply(g, perform(g, 'p2', { type: 'sketch', drawing: 'data:image/jpeg;base64,AAAA' }, ctx()));
  expect(offers(g, 'p3', NOW)).toEqual([]);                      // only the duellists draw
  g = apply(g, perform(g, 'p1', { type: 'sketch', drawing: 'data:image/jpeg;base64,BBBB' }, ctx()));
  g = step(g, NOW);                                              // both drew: judging straight away
  expect(mgOf(g)).toMatchObject({ phase: 'judging', judgingStartedAt: NOW });   // (the screens' waiting line goes by it)
  return g;
}

describe('AI Art Critic as a duel game', () => {
  it('the higher score wins the duel, and it resolves like any duel game', () => {
    let g = drawn();
    g = apply(g, DO.judged(g, { scores: { p2: { rating: 81 }, p1: { rating: 64 } }, verdict: 'P2 by a reindeer nose.' }, NOW));
    expect(mgOf(g)).toMatchObject({ phase: 'results', winners: ['p2'] });
    g = step(g, mgOf(g).resultsEndTime!);                          // back to the duel with the winner
    expect(g.currentTurn).toMatchObject({ phase: 'duel', duelGameWinner: 'p2' });
    g = step(g, NOW);                                              // the duel resolves with them
    expect(g.lastDuel).toMatchObject({ winnerId: 'p2', loserId: 'p1' });
  });

  it('the review stays up to be read: nothing moves the duel on at 15 seconds, a duellist or the host does, and it never waits for ever', () => {
    let g = drawn();
    g = apply(g, DO.judged(g, { scores: { p2: { rating: 81 }, p1: { rating: 64 } }, verdict: 'P2 by a reindeer nose.' }, NOW));
    expect(mgOf(g).resultsEndTime).toBe(NOW + DO.RESULTS_READ_MS);
    expect(step(g, NOW + DO.RESULTS_MS + 1000).minigame).toBeTruthy();           // still up after the old 15 seconds
    for (const who of ['p1', 'p2', HOST]) expect(offers(g, who, NOW)).toContainEqual({ type: 'complete_drawoff' });
    expect(offers(g, 'p3', NOW)).toEqual([]);                                    // a bystander cannot
    const on = apply(g, perform(g, 'p1', { type: 'complete_drawoff' }, ctx()));
    expect(on.currentTurn).toMatchObject({ phase: 'duel', duelGameWinner: 'p2' });
    expect(step(g, NOW + DO.RESULTS_READ_MS).currentTurn).toMatchObject({ phase: 'duel', duelGameWinner: 'p2' });   // nobody pressed
    // no winner: there is nothing to read, so it goes to the host's pick after the short wait as before
    let f = drawn();
    f = apply(f, DO.judged(f, { failed: 'no AI critic key' }, NOW));
    expect(mgOf(f).resultsEndTime).toBe(NOW + DO.RESULTS_MS);
  });

  it("a tie or a failed critic: nobody wins by default; the host picks, and it's marked as theirs", () => {
    for (const result of [{ scores: { p2: { rating: 70 }, p1: { rating: 70 } } }, { failed: 'no AI critic key' }]) {
      let g = drawn();
      g = apply(g, DO.judged(g, result, NOW));
      expect(mgOf(g).winners).toEqual([]);
      g = apply(g, DO.completeDrawOff(g));
      expect(g.currentTurn?.duelGameWinner).toBeUndefined();
      expect(g.currentTurn?.duelGameOutcome?.status).toBe('no_contest');
      expect(hostAuto(g).some((s) => s.key.startsWith('app|'))).toBe(false);   // nothing resolves it by itself
      const later = NOW + 5 * 60_000;                             // the wheel stopped long ago
      expect(offers(g, HOST, later).map((o) => o.type)).toEqual(['duel_winner', 'duel_winner']);
      const plan = perform(g, HOST, { type: 'duel_winner', id: 'p1' }, ctx(later));
      expect(plan.events[0].text).toMatch(/Host decision/);
      expect(apply(g, plan).lastDuel).toMatchObject({ winnerId: 'p1' });
    }
  });

  it('the room watches the drawings grow on the shared screen and the console; a phone gets nobody else\'s; none of it reaches judging', () => {
    let g = drawOffDuel();
    const snap = 'data:image/jpeg;base64,SOFAR';
    expect(dispatch(g, 'p1', { type: 'sketch_live', drawing: snap }, ctx()).error).toBeTruthy();   // not drawing yet
    g = step(g, mgOf(g).promptRevealEndTime);
    g = apply(g, dispatch(g, 'p1', { type: 'sketch_live', drawing: snap }, ctx()));
    expect(dispatch(g, 'p3', { type: 'sketch_live', drawing: snap }, ctx()).error).toBeTruthy();   // a bystander has no pad
    expect(dispatch(g, HOST, { type: 'sketch_live', drawing: snap }, ctx()).error).toBeTruthy();
    expect(dispatch(g, 'p1', { type: 'sketch_live', drawing: `data:image/jpeg;base64,${'A'.repeat(DO.MAX_DRAW_LIVE)}` }, ctx()).error).toBeTruthy();
    expect(dispatch(g, 'p1', { type: 'sketch_live', drawing: 'data:text/html;base64,AAAA' }, ctx()).error).toBeTruthy();
    g = apply(g, perform(g, 'p2', { type: 'sketch', drawing: 'data:image/jpeg;base64,HANDEDIN' }, ctx()));
    expect(dispatch(g, 'p2', { type: 'sketch_live', drawing: snap }, ctx()).error).toBeTruthy();   // handed in: no more snapshots
    const view = (v: Parameters<typeof projectGame>[1]) => projectGame(g, v).minigame as DO.DrawOff;
    for (const v of [{ kind: 'tv' }, { kind: 'host' }] as const) {
      expect(view(v).live).toEqual({ p1: snap });
      expect(view(v).submissions).toEqual({ p2: 'data:image/jpeg;base64,HANDEDIN' });
    }
    expect(view({ kind: 'phone', pid: 'p1' }).live).toBeUndefined();
    expect(view({ kind: 'phone', pid: 'p1' }).submissions).toEqual({ p2: HIDDEN_DRAWING });
    expect(view({ kind: 'phone', pid: 'p3' }).live).toBeUndefined();
    expect(view({ kind: 'phone', pid: 'p2' }).submissions).toEqual({ p2: 'data:image/jpeg;base64,HANDEDIN' });
    g = step(g, mgOf(g).drawingEndTime! + DO.DRAW_GRACE_MS);       // time is up: to the critic
    expect(mgOf(g).phase).toBe('judging');
    expect(mgOf(g).live ?? null).toBeNull();
  });

  it("the drawing clock: time's up moves it to judging even if someone didn't draw", () => {
    let g = drawOffDuel();
    g = step(g, mgOf(g).promptRevealEndTime);
    g = step(g, mgOf(g).drawingEndTime! + DO.DRAW_GRACE_MS);
    expect(mgOf(g).phase).toBe('judging');
  });
});

describe('AI Art Critic asks each duellist before a drawing goes to another company', () => {
  const yes = { type: 'drawoff_consent', ok: true } as const;
  const no = { type: 'drawoff_consent', ok: false } as const;
  const types = (g: Game, who: string, now = NOW) => offers(g, who, now).map((o) => o.type);

  it('both agree: no prompt and no clock until both have answered, then the prompt, then the drawing', () => {
    let g = startedDrawOff();
    expect(mgOf(g)).toMatchObject({ phase: 'consent', sentTo: 'openai', promptRevealEndTime: 0 });
    expect(hostAuto(g).some((s) => s.key.startsWith('draw|'))).toBe(false);       // nothing runs on a clock while they read
    expect(offers(g, 'p2', NOW)).toEqual([yes, no]);
    expect(types(g, 'p3')).toEqual([]);                                             // only the duellists are asked
    expect(DO.consentLine(g, mgOf(g))).toBe('Waiting for P2 and P1 to agree');
    const later = NOW + 60_000;                                                     // (reading takes as long as it takes)
    g = apply(g, perform(g, 'p2', yes, ctx(later)));
    expect(mgOf(g).phase).toBe('consent');
    expect(DO.consentLine(g, mgOf(g))).toBe('Waiting for P1 to agree');
    g = apply(g, perform(g, 'p1', yes, ctx(later)));
    expect(mgOf(g)).toMatchObject({ phase: 'prompt_reveal', promptRevealEndTime: later + DO.PROMPT_REVEAL_MS, consent: { p1: true, p2: true } });
    g = step(g, later + DO.PROMPT_REVEAL_MS);
    expect(mgOf(g)).toMatchObject({ phase: 'drawing', drawingEndTime: later + DO.PROMPT_REVEAL_MS + DO.DRAW_OFF_MS });
    expect(types(g, 'p1')).toEqual(['sketch']);
  });

  it('one says no: it is called off with no winner, nothing moves, and the wheel picks again from the other duels', () => {
    let g = startedDrawOff({ duelGames: ['Thumb War', 'Arm Wrestle'] });
    const [chips, gifts] = [chipsOf(g), JSON.stringify(g.gifts)];
    g = apply(g, perform(g, 'p2', yes, ctx()));
    g = apply(g, perform(g, 'p1', no, ctx()));
    expect(g.minigame).toBeUndefined();
    expect(g.currentTurn).toMatchObject({ phase: 'duel', drawOffDeclined: 'p1', duelGame: { kind: 'table', via: 'wheel' } });
    expect(g.currentTurn?.duelAppStartedAt).toBeUndefined();
    expect(g.currentTurn?.wheel?.options.map((o) => o.name)).toEqual(['Thumb War', 'Arm Wrestle']);   // AI Art Critic is not on it again
    expect([chipsOf(g), JSON.stringify(g.gifts), g.lastDuel ?? null]).toEqual([chips, gifts, null]);
    expect(types(g, 'p2')).not.toContain('drawoff_consent');
    // a duel in the room: once the wheel has stopped, the host calls it as usual
    expect(types(g, HOST, NOW + 60_000)).toEqual(['duel_winner', 'duel_winner']);
  });

  it('one says no and the wheel lands on another game played in the app: that game is what the duel is now', () => {
    let g = startedDrawOff({ duelAppGames: ['draw_off', 'whack_elf'] });
    g = apply(g, perform(g, 'p2', no, ctx()));
    expect(g.currentTurn?.duelGame).toMatchObject({ kind: 'app', app: 'whack_elf' });
    expect(g.currentTurn?.wheel?.options.map((o) => o.app)).toEqual(['whack_elf']);
    expect(g.currentTurn?.duelGameOutcome ?? null).toBeNull();
  });

  // The appgo step's key names the game and the spin: the room's timer runs a key once, so with the old key the game
  // picked after a no never started by itself, and the host had to press Start.
  it('after a no, an app game the wheel picks again starts by itself: a step the room has not run before', () => {
    const before = startedDrawOff({ duelAppGames: ['draw_off', 'whack_elf'] });
    const pre: Game = { ...before, minigame: undefined, currentTurn: { ...before.currentTurn!, phase: 'duel', duelAppStartedAt: undefined } };
    const firstKey = hostAuto(pre).find((s) => s.key.startsWith('appgo|'))?.key;
    const g = apply(before, perform(before, 'p2', no, ctx()));
    const again = hostAuto(g).find((s) => s.key.startsWith('appgo|'));
    expect(again).toBeDefined();
    expect(again!.key).not.toBe(firstKey);
  });

  it('one says yes and the other phone drops: nobody is left to wait for, so the room brings the prompt up', () => {
    let g = startedDrawOff();
    expect(hostAuto(g).some((x) => x.key.endsWith('|asked'))).toBe(false);
    g = apply(g, perform(g, 'p2', yes, ctx()));
    expect(hostAuto(g).some((x) => x.key.endsWith('|asked'))).toBe(false);          // still waiting for p1
    g = { ...g, players: { ...g.players, p1: { ...g.players!.p1, connected: false } } };
    const go = hostAuto(g).find((x) => x.key.startsWith('draw|') && x.key.endsWith('|asked'));
    expect(go?.at).toBe(0);
    g = apply(g, go!.run(g, ctx(NOW + 5000)));
    expect(mgOf(g).phase).toBe('prompt_reveal');
  });

  it('only AI Art Critic was on: after a no the host picks the winner, marked as their decision', () => {
    let g = startedDrawOff();
    g = apply(g, perform(g, 'p1', no, ctx()));
    expect(g.currentTurn).toMatchObject({ phase: 'duel', duelGame: { app: 'draw_off' }, duelGameOutcome: { status: 'no_contest' } });
    const later = NOW + 5 * 60_000;
    expect(types(g, HOST, later)).toEqual(['duel_winner', 'duel_winner']);
    const plan = perform(g, HOST, { type: 'duel_winner', id: 'p2' }, ctx(later));
    expect(plan.events[0].text).toMatch(/Host decision/);
  });

  it("a bot always agrees; with nothing else on, a bot's duel after a no is a coin toss", () => {
    let g = startedDrawOff({}, (x) => { x.players!.p2.isBot = true; });
    expect(mgOf(g)).toMatchObject({ phase: 'consent', consent: { p2: true } });
    expect(types(g, 'p2')).toEqual([]);
    expect(DO.consentLine(g, mgOf(g))).toBe('Waiting for P1 to agree');
    g = apply(g, perform(g, 'p1', no, ctx()));
    expect(g.currentTurn?.duelGame?.name).toBe(G.COIN_TOSS);
    expect(hostAuto(g).some((s) => s.key.startsWith('toss|'))).toBe(true);
    // two bots: nobody to ask, straight to the prompt
    const bots = startedDrawOff({}, (x) => { x.players!.p1.isBot = true; x.players!.p2.isBot = true; });
    expect(mgOf(bots).phase).toBe('prompt_reveal');
  });

  it('a dropped phone is not waited for, but its duellist is asked when they come back and cannot draw before', () => {
    let g = startedDrawOff({}, (x) => { x.players!.p1.connected = false; });
    expect(mgOf(g).phase).toBe('consent');
    g = apply(g, perform(g, 'p2', yes, ctx()));
    expect(mgOf(g).phase).toBe('prompt_reveal');                                 // p1 is away: not waited for
    g = step(g, mgOf(g).promptRevealEndTime);
    expect(types(g, 'p1')).toEqual(['drawoff_consent', 'drawoff_consent']);       // back: asked, no pad yet
    expect(perform(g, 'p1', { type: 'sketch', drawing: 'data:image/jpeg;base64,AA' }, ctx()).error).toBeTruthy();
    g = apply(g, perform(g, 'p1', yes, ctx()));
    expect(types(g, 'p1')).toEqual(['sketch']);
    // both away from the start: nobody to ask yet, the prompt comes up
    expect(mgOf(startedDrawOff({}, (x) => { x.players!.p1.connected = false; x.players!.p2.connected = false; })).phase).toBe('prompt_reveal');
  });

  it('the host can start without waiting; whoever has not answered still has to say yes before they can draw', () => {
    let g = startedDrawOff();
    g = apply(g, perform(g, 'p2', yes, ctx()));
    expect(types(g, HOST)).toEqual(['drawoff_go']);
    g = apply(g, perform(g, HOST, { type: 'drawoff_go' }, ctx()));
    expect(mgOf(g).phase).toBe('prompt_reveal');
    expect(perform(g, HOST, yes, ctx()).error).toBeTruthy();                       // nobody answers for a duellist
    g = step(g, mgOf(g).promptRevealEndTime);
    expect(types(g, 'p2')).toEqual(['sketch']);
    expect(types(g, 'p1')).toEqual(['drawoff_consent', 'drawoff_consent']);
    expect(DO.mayBeJudged(mgOf(g), 'p1')).toBe(false);
  });

  it('the local critic: nothing leaves the server, so nobody is asked', () => {
    const g = startedDrawOff({ aiCriticBackend: 'local' });
    expect(mgOf(g).phase).toBe('prompt_reveal');
    expect(mgOf(g).sentTo).toBeUndefined();
    expect(types(g, 'p1')).toEqual([]);
    expect(DO.criticPlace(mgOf(g))).toBe('this computer');
    expect(DO.mayBeJudged(mgOf(g), 'p1')).toBe(true);
  });

  it("a phone's view names the company the drawing would go to (OpenAI or Google), and nothing else about the critic", () => {
    for (const [backend, label] of [['openai', 'OpenAI'], ['gemini', 'Google']] as const) {
      const g = startedDrawOff({ aiCriticBackend: backend });
      const view = projectGame(g, { kind: 'phone', pid: 'p1' }).minigame as DO.DrawOff;
      expect(view.sentTo).toBe(backend);
      expect(DO.criticPlace(view)).toBe(label);
    }
  });

  it('every company critic asks first and names its company; a router says it passes the drawing on', () => {
    const cases = [['anthropic', 'Anthropic'], ['openrouter', 'OpenRouter'], ['groq', 'Groq'], ['together', 'Together AI'], ['mistral', 'Mistral AI']] as const;
    for (const [backend, label] of cases) {
      const g = startedDrawOff({ aiCriticBackend: backend });
      const view = projectGame(g, { kind: 'phone', pid: 'p1' }).minigame as DO.DrawOff;
      expect(view).toMatchObject({ phase: 'consent', sentTo: backend });
      expect(DO.criticPlace(view)).toBe(label);
    }
    expect(DO.consentAsk(mgOf(startedDrawOff({ aiCriticBackend: 'openai' })))).toBe('An AI at OpenAI will look at your drawing to judge this duel.');
    expect(DO.consentAsk(mgOf(startedDrawOff({ aiCriticBackend: 'anthropic' })))).toBe('An AI at Anthropic will look at your drawing to judge this duel.');
    expect(DO.consentAsk(mgOf(startedDrawOff({ aiCriticBackend: 'openrouter' })))).toMatch(/through OpenRouter .*passes it to the model's maker/);
    // the shared screen names the judge the same three ways (it used to say "an AI at this server's AI")
    expect(DO.judgedBy(mgOf(startedDrawOff({ aiCriticBackend: 'anthropic' })))).toBe('Judged by an AI at Anthropic');
    expect(DO.judgedBy(mgOf(startedDrawOff({ aiCriticBackend: 'openrouter' })))).toBe('Judged by an AI reached through OpenRouter');
    expect(DO.judgedBy({ sentTo: 'custom', sentToName: "this server's AI" })).toBe("Judged by this server's AI");
  });

  it("the operator's own endpoint: asked first, by its name, unless the server said it is this machine", () => {
    const away = startedDrawOff({ aiCriticBackend: 'custom', aiCriticCustom: { name: 'the club gateway', local: false } });
    expect(mgOf(away)).toMatchObject({ phase: 'consent', sentTo: 'custom', sentToName: 'the club gateway' });
    expect(DO.criticPlace(mgOf(away))).toBe('the club gateway');
    expect(DO.consentAsk(mgOf(away))).toBe('The club gateway will look at your drawing to judge this duel.');
    // not described by the server (a stranger's request named it): treated as leaving, under the default name
    const unknown = startedDrawOff({ aiCriticBackend: 'custom' });
    expect(mgOf(unknown)).toMatchObject({ phase: 'consent', sentTo: 'custom' });
    expect(DO.criticPlace(mgOf(unknown))).toBe("this server's AI");
    const here = startedDrawOff({ aiCriticBackend: 'custom', aiCriticCustom: { name: 'Ollama', local: true } });
    expect(mgOf(here).phase).toBe('prompt_reveal');
    expect(mgOf(here).sentTo).toBeUndefined();
    expect(DO.criticCompany(here.settings)).toBeNull();
    expect(DO.mayBeJudged(mgOf(here), 'p1')).toBe(true);
  });

  it('the answer is a yes or a no on the wire, and only a duellist gives it', () => {
    expect(parseIntent({ type: 'drawoff_consent', ok: true })).toEqual({ type: 'drawoff_consent', ok: true });
    expect('error' in parseIntent({ type: 'drawoff_consent' })).toBe(true);
    expect('error' in parseIntent({ type: 'drawoff_consent', ok: 'yes' })).toBe(true);
    const g = startedDrawOff();
    expect(perform(g, 'p3', yes, ctx()).error).toBeTruthy();
  });
});

describe('AI Art Critic on paper (`criticDraw: paper`)', () => {
  const yes = { type: 'drawoff_consent', ok: true } as const;
  const PHOTO = 'data:image/jpeg;base64,PHOTO';
  const send = (g: Game, who: string, now = NOW) => apply(g, perform(g, who, { type: 'sketch', drawing: PHOTO }, ctx(now)));
  const drawing = (s: Settings = {}) => {
    let g = startedDrawOff({ criticDraw: 'paper', ...s });
    for (const p of ['p2', 'p1']) g = apply(g, perform(g, p, yes, ctx()));
    return step(g, mgOf(g).promptRevealEndTime);
  };

  it('they are asked first even when nothing leaves the server, as they need paper; the words speak of a photo', () => {
    const local = startedDrawOff({ criticDraw: 'paper', aiCriticBackend: 'local' });
    expect(mgOf(local)).toMatchObject({ phase: 'consent', paper: true });
    expect(mgOf(local).sentTo).toBeUndefined();
    expect(DO.consentLine(local, mgOf(local))).toBe('Waiting for P2 and P1 to find paper and a pen');
    expect(DO.consentAsk(mgOf(startedDrawOff({ criticDraw: 'paper' })))).toContain('the photo of your drawing');
    expect(DO.consentAsk(mgOf(startedDrawOff()))).not.toContain('photo');
  });
  it('the clock ends in pens down, not judging; the photos have their own time, and both in is the critic at once', () => {
    let g = drawing();
    expect(mgOf(g).drawingEndTime! - mgOf(g).drawingStartTime!).toBe(DO.PAPER_DRAW_MS);
    expect(dispatch(g, 'p1', { type: 'sketch_live', drawing: PHOTO }, ctx()).error).toBeTruthy();     // nothing grows on a screen
    const end = mgOf(g).drawingEndTime!;
    g = step(g, end);
    expect(mgOf(g)).toMatchObject({ phase: 'photo', photoEndTime: end + DO.PHOTO_MS });
    g = send(g, 'p1', end + 5000);
    expect(mgOf(step(g, end + 6000)).phase).toBe('photo');
    const seen = (pid: string) => (projectGame(g, { kind: 'phone', pid }).minigame as DO.DrawOff).submissions;
    expect(seen('p2')).toEqual({ p1: HIDDEN_DRAWING });
    g = step(send(g, 'p2', end + 9000), end + 9000);
    expect(mgOf(g)).toMatchObject({ phase: 'judging', submissions: { p1: PHOTO, p2: PHOTO } });
  });
  it('both photographed before the clock is out: straight to the critic', () => {
    const g = drawing();
    expect(mgOf(step(send(send(g, 'p1'), 'p2'), NOW)).phase).toBe('judging');
  });
  it('a photo that never comes loses nobody the duel: the host picks', () => {
    let g = drawing();
    g = step(g, mgOf(g).drawingEndTime!);
    g = send(g, 'p1');
    g = step(g, mgOf(g).photoEndTime!);
    expect(mgOf(g)).toMatchObject({ phase: 'results', winners: [], failed: 'no photo came from P2' });
    g = apply(g, DO.completeDrawOff(g));
    expect(g.currentTurn?.duelGameOutcome?.status).toBe('no_contest');
    expect(g.currentTurn?.duelGameWinner).toBeUndefined();
  });
  it('with a bot in the duel it is on the phones', () => {
    expect(mgOf(startedDrawOff({ criticDraw: 'paper' }, (g) => { g.players!.p2.isBot = true; })).paper).toBeUndefined();
  });
});
