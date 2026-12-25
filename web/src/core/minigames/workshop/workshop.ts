// The Toy Workshop (a preview game: the Game Lab only). Two teams in two workshops, each with two benches and an order
// at each. An order asks for a toy: fetch its three parts, build it at its bench, wrap it, load the sleigh. A thumb pad to walk, and one button that does whatever the
// place you stand in is for. Parts can be thrown over the drop; a big part wants two to carry; one holds the toy
// steady while another hammers. A wrong part makes a silly toy, and a raccoon takes what is left lying about.
import type { PlayerId } from '../../types';
import type { GameDefinition, MatchCtx, Transition } from '../contracts';
import { creatureName, KINDS } from '../conveyor/conveyor';
import { PIECE_NAMES } from '../conveyor/words';
import { advance, catcher, consume, dist, FLOOR_VERSION, free, give, heldBy, letGo, looseThings, moving, pick, shiftFloor, sideOf, stirring, toRect, toss, walkerOf, wholeFloor } from '../engines/floor';
import type { Floor, FloorParams, Pt, Thing, Walker } from '../engines/floor';
import { dealTeams, myTeamOf, teamIndexOf } from '../engines/teams';
import type { TeamAssignment } from '../engines/teams';
import { captainTeams } from '../scoring';
import type { Rng } from '../../rng';
import { BENCHES, FLOOR, PLAN, STAND, starts, STATIONS } from './plan';
import type { Station } from './plan';

export const WORKSHOP_ID = 'toy_workshop';
export const WORKSHOP_TEAMS = ['Red workshop', 'Green workshop'] as const;
/** A toy is three parts on a skeleton: the base, the body (a big part on a big order), the top. */
export const SLOTS = 3, BODY = 1, NONE = -1;
/** What a part is called: "wheels", "body", "roof" (the toys have four pictures, the sides going with the body). */
export const partName = (kind: number, slot: number) => PIECE_NAMES[KINDS[kind]][slot === 2 ? 3 : slot];
export interface Order { kind: number; big: boolean }
export interface WorkshopConfig {
  /** Toys on the sleigh to win (0: by the size of the bigger team, `QUOTA`); the bell; how often the room wakes while anything moves. */
  quota: number; roundMs: number; tickMs: number;
  /** Taps to build (one hammering alone), how many one tap counts with somebody holding, taps to wrap, and the least time between one hand's taps. */
  build: number; steady: number; wrap: number; tapMs: number;
  /** Every how many orders a big one comes (0: never). */
  bigEvery: number;
  rewardBase: number; teams?: TeamAssignment; floor: FloorParams;
}
export interface Bench { /** Which order is built here. */ order: number; fitted: number[]; hits: number; /** Built, and waiting to be taken to the wrapping table. */ toy?: boolean }
export interface Silly { id: number; kind: number; fitted: number[]; name: string }
export interface WorkshopTeam {
  teamId: 'A' | 'B'; captainId: PlayerId; members: PlayerId[]; credit: Record<PlayerId, number>;
  floor: Floor; /** The next order to be handed out. */ order: number; benches: [Bench, Bench]; wrap?: { kind: number; hits: number }; loaded: number; silly: Silly[];
  taps: Record<PlayerId, number>;
  /** The last thing that happened at a station (the screens play each once). */
  did: { n: number; at: number; kind: Did; who: PlayerId; bench?: number }[]; n: number;
}
export type Did = 'take' | 'wrap' | 'fit' | 'hammer' | 'built' | 'silly' | 'wrapped' | 'loaded';
export interface WorkshopState { cfg: WorkshopConfig; stage: 'running' | 'done'; startedAt: number; endsAt: number; orders: Order[]; teams: [WorkshopTeam, WorkshopTeam]; winner?: 'A' | 'B' }
export type WorkshopAction = { kind: 'push'; x: number; y: number } | { kind: 'use'; to?: PlayerId } | { kind: 'go'; x: number; y: number };

/** A full sleigh for teams of one, two, three and four. */
export const QUOTA = [2, 4, 5, 6];
/** How fast a big part goes with one carrier in a team of one (a share of a walk). */
export const LONE = 0.35;
export const DEFAULTS: WorkshopConfig = { quota: 0, roundMs: 210_000, tickMs: 300, build: 15, steady: 3, wrap: 6, tapMs: 170, bigEvery: 2, rewardBase: 1, floor: FLOOR };

const EMPTY = [NONE, NONE, NONE];
function whole(s: WorkshopState): WorkshopState {
  return { ...s, teams: s.teams.map((t): WorkshopTeam => ({
    ...t, members: t.members || [], credit: { ...(t.credit || {}) }, taps: { ...(t.taps || {}) }, silly: t.silly || [], did: t.did || [], n: t.n || 0, order: t.order || 0, loaded: t.loaded || 0,
    benches: [0, 1].map((k) => { const b: Partial<Bench> = t.benches?.[k] || {}; return { order: b.order || 0, fitted: [...(b.fitted || EMPTY)], hits: b.hits || 0, ...(b.toy ? { toy: true } : {}) }; }) as [Bench, Bench], ...(t.wrap ? { wrap: { ...t.wrap, hits: t.wrap.hits || 0 } } : {}),
    floor: wholeFloor(t.floor),
  })) as [WorkshopTeam, WorkshopTeam] };
}
export function makeOrders(rng: Rng, n: number, bigEvery: number): Order[] {
  const out: Order[] = [];
  for (let i = 0; i < n; i++) {
    let kind = Math.floor(rng() * KINDS.length);
    while (out.slice(-2).some((o) => o.kind === kind)) kind = (kind + 1) % KINDS.length;      // never one of the last two: the orders open at once are different toys
    out.push({ kind, big: bigEvery > 0 && i % bigEvery === bigEvery - 1 });
  }
  return out;
}
/** The order a bench is building. */
export const orderOf = (s: Pick<WorkshopState, 'orders'>, b: Pick<Bench, 'order'>): Order => s.orders[b.order % s.orders.length];
/** The slot the next small part goes in (NONE: no room for one). */
const smallSlot = (o: Order, b: Bench) => (b.toy ? NONE : b.fitted.findIndex((f, k) => f === NONE && !(o.big && k === BODY)));
const wantsBody = (o: Order, b: Bench) => o.big && !b.toy && b.fitted[BODY] === NONE;
const full = (b: Bench) => !b.toy && b.fitted.every((f) => f !== NONE);
const near = (w: Pt, at: Station, p: FloorParams) => toRect(w, STATIONS[at]) <= p.reach;
/** The bench somebody stands at (NONE: neither). */
const benchAt = (w: Pt, p: FloorParams) => BENCHES.findIndex((at) => near(w, at, p));
type Orders = Pick<WorkshopState, 'orders'>;
/** The benches, the older order first. */
const byAge = (t: WorkshopTeam) => [...t.benches].sort((a, b) => a.order - b.order);
/** The big part the box holds now: the oldest order that wants one nobody has fetched yet. */
export function bigWanted(s: Orders, t: WorkshopTeam): Order | undefined {
  const out = t.floor.things.filter((x) => x.what === 'body').map((x) => x.kind);
  return byAge(t).filter((b) => wantsBody(orderOf(s, b), b)).map((b) => orderOf(s, b)).find((o) => { const i = out.indexOf(o.kind); if (i >= 0) out.splice(i, 1); return i < 0; });
}
/** Which part of its toy a shelf hands out next: the first one an open order still lacks and nobody has in hand. */
export function nextPart(s: Orders, t: WorkshopTeam, kind: number): number {
  const out = t.floor.things.filter((x) => x.what === 'part' && x.kind === kind).map((x) => x.piece ?? 0);
  const lacks = byAge(t).filter((b) => orderOf(s, b).kind === kind && !b.toy).flatMap((b) => b.fitted.flatMap((f, k) => (f === NONE && !(orderOf(s, b).big && k === BODY) ? [k] : [])));
  return lacks.find((k) => { const i = out.indexOf(k); if (i >= 0) out.splice(i, 1); return i < 0; }) ?? lacks[0] ?? out.length % SLOTS;
}
const SHELVES = KINDS.map((_, i) => `shelf${i}` as Station);

/** What the button does for `who` right now. The phone writes `label` on it; nothing to do is `idle`. */
export type JobKind = 'throw' | 'drop' | 'fit' | 'wrapPut' | 'load' | 'help' | 'hammer' | 'takeToy' | 'wrapTap' | 'takeGift' | 'pick' | 'part' | 'lift' | 'idle';
export interface Job { kind: JobKind; label: string; thing?: string; shelf?: number; bench?: number }
export function jobOf(s: Pick<WorkshopState, 'orders' | 'cfg'>, t: WorkshopTeam, who: PlayerId): Job {
  const f = t.floor, p = s.cfg.floor, w = walkerOf(f, who);
  if (!w) return { kind: 'idle', label: 'Watch' };
  const held = heldBy(f, w);
  if (held) {
    const at = held.heavy ? held : w;
    const k = benchAt(at, p), b = t.benches[k];
    if (held.what === 'body') return b && wantsBody(orderOf(s, b), b) ? { kind: 'fit', label: 'Fit it', bench: k } : { kind: 'drop', label: 'Put down' };
    if (held.what === 'part' && b && smallSlot(orderOf(s, b), b) !== NONE) return { kind: 'fit', label: 'Fit it', bench: k };
    if (held.what === 'toy' && near(w, 'wrap', p) && !t.wrap) return { kind: 'wrapPut', label: 'Put it down' };
    if (held.what === 'gift' && near(w, 'sleigh', p)) return { kind: 'load', label: 'Load it' };
    return { kind: 'throw', label: 'Throw' };
  }
  const heavy = f.things.find((x) => x.heavy && x.by.length === 1 && dist(x, w) <= p.reach + 2);
  if (heavy) return { kind: 'help', label: 'Help carry', thing: heavy.id };
  const k = benchAt(w, p), b = t.benches[k];
  if (b?.toy) return { kind: 'takeToy', label: 'Take the toy', bench: k };
  if (b && full(b)) return { kind: 'hammer', label: 'Hammer', bench: k };
  if (near(w, 'wrap', p) && t.wrap) return t.wrap.hits >= s.cfg.wrap ? { kind: 'takeGift', label: 'Take the present' } : { kind: 'wrapTap', label: 'Wrap' };
  const loose = looseThings(f).filter((x) => dist(x, w) <= p.reach && sideOf(PLAN, x.x) === sideOf(PLAN, w.x)).sort((a, b) => dist(a, w) - dist(b, w))[0];
  if (loose) return { kind: 'pick', label: loose.heavy ? 'Lift' : 'Pick up', thing: loose.id };
  const shelf = SHELVES.map((at, i) => ({ i, d: toRect(w, STATIONS[at]) })).filter((x) => x.d <= p.reach).sort((a, b) => a.d - b.d || Math.abs(STAND[SHELVES[a.i]][0].y - w.y) - Math.abs(STAND[SHELVES[b.i]][0].y - w.y))[0];
  if (shelf) return { kind: 'part', label: `Take ${KINDS[shelf.i]} ${partName(shelf.i, nextPart(s, t, shelf.i))}`, shelf: shelf.i };
  if (near(w, 'crate', p)) { const big = bigWanted(s, t); return big ? { kind: 'lift', label: `Lift the ${KINDS[big.kind]} ${partName(big.kind, BODY)}` } : { kind: 'idle', label: 'No big part wanted' }; }
  return { kind: 'idle', label: 'Nothing here' };
}
/** Is `who` crawling along with a big part that a teammate could take the other end of? */
export const wantsHand = (t: WorkshopTeam, who: PlayerId) => { const x = heldBy(t.floor, walkerOf(t.floor, who)); return !!x?.heavy && x.by.length === 1 && t.floor.walkers.length > 1; };
/** Where what `who` holds goes, in a line for their phone (empty: their hands are). */
export function whereTo(s: Orders, t: WorkshopTeam, who: PlayerId): string {
  const x = heldBy(t.floor, walkerOf(t.floor, who));
  if (!x) return '';
  if (wantsHand(t, who)) return 'Heavy! Call a teammate to help';
  if (x.what === 'toy') return 'Wrap it at the pink table';
  if (x.what === 'gift') return 'Load it on the sleigh';
  const wanted = t.benches.some((b) => { const o = orderOf(s, b); return o.kind === x.kind && (x.what === 'body' ? wantsBody(o, b) : smallSlot(o, b) !== NONE); });
  return wanted ? `To the ${KINDS[x.kind]}'s bench` : `No ${KINDS[x.kind]} needs it now`;
}
/** Is a teammate at bench `k` to hold the toy while `who` hammers? */
export const holder = (t: WorkshopTeam, k: number, who: PlayerId, p: FloorParams) => t.floor.walkers.find((w) => w.id !== who && near(w, BENCHES[k], p) && !heldBy(t.floor, w)?.heavy);

/** The button pressed: changes `t` (a copy). False: there was nothing to do. */
function use(s: WorkshopState, t: WorkshopTeam, who: PlayerId, now: number, to?: PlayerId): boolean {
  const c = s.cfg, p = c.floor, f = t.floor, w = walkerOf(f, who), job = jobOf(s, t, who), held = heldBy(f, w);
  const k = job.bench ?? 0, b = t.benches[k], o = orderOf(s, b);
  if (!w || job.kind === 'idle' || (w.dazedUntil && now < w.dazedUntil)) return false;
  const did = (kind: Did) => { t.n += 1; t.did = [...t.did, { n: t.n, at: now, kind, who, ...(job.bench != null ? { bench: k } : {}) }].slice(-8); };
  const earn = (n: number) => { t.credit[who] = (t.credit[who] || 0) + n; };
  const tap = () => { if (now - (t.taps[who] || 0) < c.tapMs) return false; t.taps[who] = now; return true; };
  w.movedAt = now;
  switch (job.kind) {
    case 'throw': toss(f, w, now, PLAN, p, to); return true;
    case 'drop': letGo(f, w, PLAN, p); return true;
    case 'fit': {
      // a part goes where it belongs; one more of the same goes in what is still empty
      const own = held!.piece ?? NONE, slot = held!.what === 'body' ? BODY : b.fitted[own] === NONE && !(o.big && own === BODY) ? own : smallSlot(o, b);
      b.fitted[slot] = held!.kind;
      const crew = held!.by;
      consume(f, held!);
      for (const id of crew) { const m = walkerOf(f, id)!; if (!free(PLAN, p, m.x, m.y)) Object.assign(m, STAND[BENCHES[k]][crew.indexOf(id)]); t.credit[id] = (t.credit[id] || 0) + 1; }
      did('fit'); return true;
    }
    case 'hammer': {
      if (!tap()) return false;
      b.hits += holder(t, k, who, p) ? c.steady : 1; earn(0.2);
      if (b.hits < c.build) { did('hammer'); return true; }
      if (b.fitted.every((f) => f === o.kind)) { b.toy = true; did('built'); return true; }
      // a wrong part in it: it wanders off by itself, and the order still wants its toy
      const [base, body, top] = b.fitted;
      t.silly = [...t.silly, { id: t.silly.length ? t.silly[t.silly.length - 1].id + 1 : 0, kind: o.kind, fitted: [base, body, body, top], name: creatureName(o.kind, [base, body, body, top]) }].slice(-6);
      Object.assign(b, { fitted: [...EMPTY], hits: 0 }); did('silly'); return true;
    }
    case 'takeToy': give(f, w, 'toy', o.kind); t.benches[k] = { order: t.order, fitted: [...EMPTY], hits: 0 }; t.order += 1; did('take'); return true;
    case 'wrapPut': t.wrap = { kind: held!.kind, hits: 0 }; consume(f, held!); return true;
    case 'wrapTap': if (!tap()) return false; t.wrap!.hits += 1; earn(0.2); did(t.wrap!.hits >= c.wrap ? 'wrapped' : 'wrap'); return true;
    case 'takeGift': give(f, w, 'gift', t.wrap!.kind); delete t.wrap; did('take'); return true;
    case 'load': consume(f, held!); t.loaded += 1; earn(1); did('loaded'); return true;
    case 'help': case 'pick': pick(w, f.things.find((x) => x.id === job.thing)!); did('take'); return true;
    case 'part': { const piece = nextPart(s, t, job.shelf!); give(f, w, 'part', job.shelf!).piece = piece; } did('take'); return true;
    case 'lift': give(f, w, 'body', bigWanted(s, t)!.kind, true); did('take'); return true;
  }
  return false;
}

/** How far along a team is, for the bell and for a bot that keeps a game close: toys loaded, then the ones on the way. */
export function progress(s: Pick<WorkshopState, 'cfg'>, t: WorkshopTeam): number {
  const held = t.floor.things.reduce((n, x) => n + (x.what === 'gift' ? 0.9 : x.what === 'toy' ? 0.7 : 0), 0);
  return t.loaded + held + (t.wrap ? 0.75 + (0.1 * Math.min(1, t.wrap.hits / s.cfg.wrap)) : 0) + t.benches.reduce((n, b) => n + (b.toy ? 0.65 : 0.12 * b.fitted.filter((f) => f !== NONE).length + 0.2 * Math.min(1, b.hits / s.cfg.build)), 0);
}
const LOG = '🧸 Toy Workshop';
function finish(ctx: MatchCtx, s: WorkshopState, winner: 'A' | 'B' | null, reason: string): Transition<WorkshopState> {
  const metrics = { loaded: { A: s.teams[0].loaded, B: s.teams[1].loaded }, silly: { A: s.teams[0].silly.length, B: s.teams[1].silly.length }, ms: ctx.now - s.startedAt, floor: FLOOR_VERSION };
  const { result, event } = captainTeams({ gameId: WORKSHOP_ID, instanceId: ctx.instanceId, mode: ctx.mode, duelists: ctx.duelists!, policyVersion: '1', label: LOG }, s.teams, winner, reason, s.cfg.rewardBase, metrics);
  return { state: { ...s, stage: 'done', ...(winner ? { winner } : {}) }, result, events: [event] };
}
/** Both floors brought up to now; a phone that has dropped out stands still and lets go of a heavy thing. */
function settle(ctx: MatchCtx, raw: WorkshopState): { s: WorkshopState; over?: Transition<WorkshopState> } {
  const s = whole(raw), now = Math.min(ctx.now, s.endsAt);
  for (const t of s.teams) {
    t.floor = advance(t.floor, now, PLAN, s.cfg.floor);
    for (const w of t.floor.walkers) if (!ctx.connected(w.id)) { w.dx = w.dy = 0; delete w.goal; if (heldBy(t.floor, w)?.heavy) letGo(t.floor, w, PLAN, s.cfg.floor); }
  }
  if (ctx.now < s.endsAt) return { s };
  const [a, b] = s.teams, [pa, pb] = [progress(s, a), progress(s, b)];
  if (a.loaded !== b.loaded) return { s, over: finish(ctx, s, a.loaded > b.loaded ? 'A' : 'B', 'time was called: more toys on the sleigh') };
  if (Math.abs(pa - pb) > 1e-6) return { s, over: finish(ctx, s, pa > pb ? 'A' : 'B', 'time was called: level on toys, further on with the next one') };
  return { s, over: finish(ctx, s, null, 'level at the bell') };
}
const deadlines = (s: WorkshopState, now: number) => {
  const next = now + (s.teams.some((t) => stirring(t.floor)) ? s.cfg.tickMs : 1000);
  return [{ id: 'end', at: s.endsAt }, ...(next < s.endsAt ? [{ id: 'tick', at: next }] : [])];
};
function parse(raw: unknown): WorkshopAction | null {
  const a = raw as Record<string, unknown> | null, num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
  if (a?.kind === 'use') return { kind: 'use', ...(typeof a.to === 'string' ? { to: a.to } : {}) };
  if (a?.kind === 'push' && num(a.x) && num(a.y)) { const l = Math.hypot(a.x, a.y), k = l > 1 ? 1 / l : 1; return { kind: 'push', x: Math.round(a.x * k * 100) / 100, y: Math.round(a.y * k * 100) / 100 }; }
  if (a?.kind === 'go' && num(a.x) && num(a.y) && a.x >= 0 && a.x <= PLAN.w && a.y >= 0 && a.y <= PLAN.h) return { kind: 'go', x: a.x, y: a.y };
  return null;
}
const RULES = 'Two workshops race to fill a sleigh. The wall shows two orders, one for each bench. Every toy takes three parts: fetch them, build it at its bench, wrap it and load it. Push the thumb pad to walk, eyes on the shared screen, and press the one button to do the job where you stand. Throw parts over the gap to a teammate. One elf crawls with a big part, two walk. Hammering is quicker with two as well. First sleigh full wins.';

export const workshop: GameDefinition<WorkshopConfig, WorkshopState, WorkshopAction> = {
  id: WORKSHOP_ID, version: '1', label: 'The Toy Workshop', emoji: '🧸', rules: RULES, preview: true,
  categories: ['team_based', 'cross_device', 'real_time_action'], supportedModes: ['captain_teams'], maxPlayers: 8, bestOf: 3, alwaysFill: true,
  compatibility: { version: 1, environments: ['in_person', 'remote', 'hybrid'], displayRole: 'required_shared_world', topology: ['phone_to_shared_display'],
    devices: [{ feature: 'touch', required: false, fallback: 'arrow keys and the space bar' }], players: { min: 2, max: 8 }, modes: ['captain_teams'] },
  validateConfig(raw) {
    const r = (raw && typeof raw === 'object' ? raw : {}) as Partial<WorkshopConfig>, c: WorkshopConfig = { ...DEFAULTS, ...r, floor: { ...FLOOR, ...(r.floor || {}) } }, p = c.floor;
    if (!(c.quota >= 0 && c.roundMs > 0 && c.tickMs >= 100 && c.build >= 1 && c.steady >= 1 && c.wrap >= 1 && c.tapMs >= 0 && c.bigEvery >= 0 && p.stepMs >= 20 && p.speed > 0 && p.alone > 0 && p.pair > 0 && p.flight > 0)) throw new Error('bad Toy Workshop settings');
    return c;
  },
  // the bell goes by toys, then by how far on the next one is; a dead level goes to the host
  canAlwaysResolve: (mode) => (mode === 'captain_teams' ? { ok: true } : { ok: false, reason: 'captains and teams only' }),
  createInitialState(ctx, c) {
    if (!ctx.duelists) throw new Error('The Toy Workshop needs two captains');
    const deal = dealTeams(ctx, c.teams);
    if (deal.teams.some((t) => t.memberIds.length > 4)) throw new Error('The Toy Workshop holds four a side');
    // (one alone crawls with a big part, so that two carry it; where nobody has a teammate there is nobody to call)
    const most = Math.max(...deal.teams.map((t) => t.memberIds.length));
    const cfg = { ...c, quota: c.quota || QUOTA[most - 1], floor: { ...c.floor, alone: most === 1 ? Math.max(LONE, c.floor.alone) : c.floor.alone } };
    const teams = deal.teams.map((t): WorkshopTeam => ({
      teamId: t.teamId, captainId: t.captainId, members: t.memberIds, credit: {}, order: 2, benches: [{ order: 0, fitted: [...EMPTY], hits: 0 }, { order: 1, fitted: [...EMPTY], hits: 0 }], loaded: 0, silly: [], taps: {}, did: [], n: 0,
      floor: { asOf: ctx.now, restUntil: 0, events: [], n: 0, ids: 0, things: [], walkers: starts(t.memberIds.length).map((at, i): Walker => ({ id: t.memberIds[i], ...at, dx: 0, dy: 0, fx: sideOf(PLAN, at.x) ? -1 : 1, fy: 0, movedAt: ctx.now })) },
    })) as [WorkshopTeam, WorkshopTeam];
    const state: WorkshopState = { cfg, stage: 'running', startedAt: ctx.now, endsAt: ctx.now + cfg.roundMs, orders: makeOrders(ctx.rng, 24, cfg.bigEvery), teams };
    return { state, deadlines: deadlines(state, ctx.now), events: [`${LOG}: the orders are in`] };
  },
  validateAction(ctx, s, who, raw) {
    if (s.stage === 'done' || ctx.now >= s.endsAt) return { ok: false, error: 'The game is over' };
    if (teamIndexOf(whole(s).teams, who) < 0) return { ok: false, error: "You're not on a team" };
    const a = parse(raw);
    return a ? { ok: true, action: a } : { ok: false, error: 'Not one of the buttons' };
  },
  reduce(ctx, raw, who, a) {
    const { s, over } = settle(ctx, raw);
    if (over) return over;
    const t = s.teams[teamIndexOf(s.teams, who)], w = t && walkerOf(t.floor, who);
    if (!w) return { state: s };
    if (a.kind === 'use') use(s, t, who, ctx.now, a.to);
    else if (a.kind === 'push') { w.dx = a.x; w.dy = a.y; delete w.goal; }
    else { w.dx = w.dy = 0; w.goal = { x: a.x, y: a.y }; }
    if (t.loaded >= s.cfg.quota) return finish(ctx, s, t.teamId, `the ${WORKSHOP_TEAMS[teamIndexOf(s.teams, who)]} filled its sleigh`);
    return { state: s, deadlines: deadlines(s, ctx.now) };
  },
  onDeadline(ctx, raw) {
    if (raw.stage === 'done') return { state: raw };
    const { s, over } = settle(ctx, raw);
    return over || { state: s, deadlines: deadlines(s, ctx.now) };
  },
  shiftTime(raw, ms) {
    const s = whole(raw);
    return { ...s, startedAt: s.startedAt + ms, endsAt: s.endsAt + ms, teams: s.teams.map((t) => ({ ...t, floor: shiftFloor(t.floor, ms), did: t.did.map((d) => ({ ...d, at: d.at + ms })), taps: Object.fromEntries(Object.entries(t.taps).map(([k, v]) => [k, v + ms])) })) as [WorkshopTeam, WorkshopTeam] };
  },
  standing(raw, who) {
    const s = whole(raw), i = teamIndexOf(s.teams, who);
    return i < 0 ? 0 : Math.max(-1, Math.min(1, (progress(s, s.teams[i]) - progress(s, s.teams[1 - i])) / 2));
  },
  offers(ctx, raw, who) {
    if (raw.stage === 'done') return [];
    const { s, over } = settle(ctx, raw), i = teamIndexOf(s.teams, who);
    return over || i < 0 ? [] : handOffers(ctx, s, s.teams[i], who);
  },
  projectForPlayer: (raw, pid) => { const s = whole(raw); return { ...view(s), myTeam: myTeamOf(s.teams, pid) }; },
  projectForTv: (raw) => view(whole(raw)),
  projectForHost: (raw) => view(whole(raw)),
};

/** What every screen gets: all of it is public, and each screen walks the floors on from `floor.asOf` by itself. */
export interface WorkshopView extends Omit<WorkshopState, 'cfg' | 'winner'> { cfg: Omit<WorkshopConfig, 'teams'>; winner: 'A' | 'B' | null; myTeam?: 'A' | 'B' | null }
const view = (s: WorkshopState): WorkshopView => { const { teams: _t, ...cfg } = s.cfg; return { ...s, cfg, winner: s.winner ?? null }; };
/** A view as sent, with the lists and maps a view drops put back. */
export const workshopView = (raw: unknown): WorkshopView => { const v = raw as WorkshopView; return { ...whole(v as unknown as WorkshopState), cfg: v.cfg, winner: v.winner ?? null, myTeam: v.myTeam ?? null }; };
/** A team's floor as it is at `now` on a screen (no further than a second past the room's last word). */
export const floorAt = (v: Pick<WorkshopView, 'cfg' | 'stage' | 'endsAt'>, t: WorkshopTeam, now: number): Floor => (v.stage === 'done' ? t.floor : advance(t.floor, Math.min(now, v.endsAt, t.floor.asOf + 1500), PLAN, v.cfg.floor));

/** Points nearer than an elf is wide, eased apart sideways on a screen: smoothly, so nobody jumps as they
 *  pass, and never out over the drop. */
export function spread(at: Pt[], wide = 6): Pt[] {
  const out = at.map((q) => ({ ...q })), { x: from, w } = PLAN.pit, bank = 1.5;
  const dry = (i: number) => { if (at[i].x >= from + w) out[i].x = Math.max(out[i].x, Math.min(at[i].x, from + w + bank)); else if (at[i].x <= from) out[i].x = Math.min(out[i].x, Math.max(at[i].x, from - bank)); };
  for (let turn = 0; turn < 3; turn++) for (let i = 0; i < out.length; i++) for (let j = i + 1; j < out.length; j++) {
    const dx = out[j].x - out[i].x, gap = wide - Math.hypot(dx, out[j].y - out[i].y), way = dx < 0 ? -1 : 1;
    if (gap > 0) { out[i].x -= (way * gap) / 2; out[j].x += (way * gap) / 2; dry(i); dry(j); }
  }
  return out;
}

// ---- a simulated hand --------------------------------------------------------------------------------------------

/** A teammate who has stood still this long is left out of a bot's reckoning (their jobs are anybody's). */
const IDLE_MS = 3500;
/** Where they wait for something to do: over the drop with their hands free, not in a heap. */
export const WAIT: Pt[] = [{ x: 50, y: 34 }, { x: 50, y: 53 }, { x: 59, y: 54 }, { x: 67, y: 56 }];
interface Task { at: Pt; hands: number }
/** What a simulated hand would press: with something in hand, take it where it goes (over the drop by a throw, when
 *  somebody is there); with empty hands, the first job nobody nearer is doing; else wait across the drop for a catch. */
export function handOffers(ctx: MatchCtx, s: WorkshopState, t: WorkshopTeam, who: PlayerId): WorkshopAction[] {
  const f = t.floor, p = s.cfg.floor, me = walkerOf(f, who), now = ctx.now;
  if (!me || (me.dazedUntil && now < me.dazedUntil)) return [];
  const job = jobOf(s, t, who), held = heldBy(f, me);
  const go = (at: Pt): WorkshopAction[] => ((me.goal && dist(me.goal, at) < 1.5) || dist(held?.heavy ? held : me, at) < 1.2 ? [] : [{ kind: 'go', x: Math.round(at.x), y: Math.round(at.y) }]);
  const press = (to?: PlayerId): WorkshopAction[] => [{ kind: 'use', ...(to ? { to } : {}) }];
  const spot = (at: Station) => STAND[at].reduce((q, r) => (dist(r, me) < dist(q, me) ? r : q));
  if (held) {
    // the bench it is for, the older order first
    const k = t.benches.map((b, i) => ({ b, i, o: orderOf(s, b) })).filter(({ b, o }) => o.kind === held.kind && (held.what === 'body' ? wantsBody(o, b) : smallSlot(o, b) !== NONE)).sort((x, y) => x.b.order - y.b.order)[0]?.i ?? NONE;
    if (held.what === 'body') return k === NONE ? press() : job.kind === 'fit' && job.bench === k ? press() : go(STAND[BENCHES[k]][1]);
    if (held.what === 'toy') return job.kind === 'wrapPut' ? press() : go(spot('wrap'));
    if (held.what === 'gift') return job.kind === 'load' ? press() : go(spot('sleigh'));
    if (k === NONE) {                                                         // for no toy that is open: out of the way with it
      if (job.kind === 'throw') return press();
      return go(WAIT[1]);
    }
    if (job.kind === 'fit' && job.bench === k) return press();
    if (sideOf(PLAN, me.x) === 0) {
      const mate = f.walkers.filter((m) => m !== me && !m.holds && sideOf(PLAN, m.x) === 1 && !moving(m) && m.x < PLAN.pit.x + 24 && ctx.connected(m.id)).sort((x, y) => dist(x, me) - dist(y, me))[0];
      if (mate && catcher(f, me, p, mate.id)) return press(mate.id);
      if (mate) return go({ x: PLAN.pit.x - 4, y: Math.max(PLAN.top + 3, Math.min(PLAN.bridge.y - 3, mate.y)) });
    }
    return go(spot(BENCHES[k]));
  }
  // empty hands: every job there is, the most pressing first, each to whoever is nearest
  const tasks: Task[] = [], things = f.things, solo = things.find((x) => x.heavy && x.by.length === 1);
  if (t.wrap) tasks.push({ at: spot('wrap'), hands: 1 });
  if (solo && byAge(t).some((b) => orderOf(s, b).kind === solo.kind && wantsBody(orderOf(s, b), b))) tasks.push({ at: solo, hands: 1 });
  const loose = looseThings(f);
  for (const x of loose) if (x.what === 'toy' || x.what === 'gift') tasks.push({ at: x, hands: 1 });
  // (a beginner misreads an order now and then)
  const misread = (ctx.skill ?? 0.6) < 0.4 && ctx.rng() < 0.04;
  const spare = things.filter((x: Thing) => x.what === 'part').map((x) => ({ kind: x.kind, at: x.by.length || x.fly ? undefined : (x as Pt) }));
  const rest: Task[] = [];
  for (const b of byAge(t)) {
    const at = BENCHES[t.benches.indexOf(b)], o = orderOf(s, b);
    if (b.toy) tasks.push({ at: spot(at), hands: 1 });
    if (full(b)) { tasks.push({ at: STAND[at][0], hands: 1 }); rest.push({ at: STAND[at][2], hands: 1 }); }
    if (b.toy || full(b)) continue;
    // parts lying about are picked up before new ones are fetched, and those in hand are on their way
    for (let n = b.fitted.filter((k, i) => k === NONE && !(o.big && i === BODY)).length; n > 0; n--) {
      const i = spare.findIndex((x) => x.kind === o.kind), x = i >= 0 ? spare.splice(i, 1)[0] : undefined;
      if (!x) tasks.push({ at: spot(SHELVES[misread ? Math.floor(ctx.rng() * KINDS.length) : o.kind]), hands: 1 });
      else if (x.at) tasks.push({ at: x.at, hands: 1 });
    }
    if (wantsBody(o, b)) { const lying = loose.find((x) => x.what === 'body' && x.kind === o.kind); if (lying) tasks.push({ at: lying, hands: 1 }); else if (bigWanted(s, t)?.kind === o.kind) tasks.push({ at: spot('crate'), hands: 1 }); }
  }
  tasks.push(...rest);
  const hands = f.walkers.filter((w) => !w.holds && (w === me || (ctx.connected(w.id) && now - w.movedAt < IDLE_MS)));
  // (whoever has set off for a job keeps it: two waiting side by side would else swap it for ever)
  const walk = (w: Walker, at: Pt) => (w.goal && dist(w.goal, at) < 2 ? -30 : 0) + dist(w, at) + (sideOf(PLAN, w.x) !== sideOf(PLAN, at.x) ? 35 : 0);
  for (const k of tasks) {
    const w = hands.sort((x, y) => walk(x, k.at) - walk(y, k.at) || (x.id < y.id ? -1 : 1)).shift();
    if (!w) break;
    if (w !== me) continue;
    const there = dist(me, k.at) < p.reach && job.kind !== 'idle' && !(job.kind === 'part' && !misread && dist(STAND[SHELVES[job.shelf!]][0], k.at) > 1);
    return there ? press() : go(k.at);
  }
  return go(WAIT[Math.max(0, hands.indexOf(me)) % WAIT.length]);
}
