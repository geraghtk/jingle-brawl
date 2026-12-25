// Players run along the village street, throwing at the toys by themselves, and spend what they charge up on a Big One
// or on a bear of their own.
import type { PlayerId } from '../../types';
import type { GameDefinition, MatchCtx, Transition } from '../contracts';
import { advance, aimOf, bigShot, bigTargets, branchOf, busy, charged, CLASH_PATHS, decided, DEFENDERS, directRunner, newPaths, PATHS_VERSION, sendUnit, shiftPaths, startPlaces, stunned, switchWeapon, targetsOf, throwing, wholePaths } from '../engines/paths';
import type { Did, PathField, PathParams, PathSide, PathUnit } from '../engines/paths';
import { dealTeams, myTeamOf, teamIndexOf } from '../engines/teams';
import type { TeamAssignment } from '../engines/teams';
import { captainTeams } from '../scoring';
import { MAP_COUNT, mapRules, TEAM_NAMES } from './view';
import type { ProtoView } from './view';

export interface ProtoConfig {
  /** The long stop (no game should reach it: waves get sturdier until a tree is empty), and how long sudden death may go on before it is called off. */
  bellMs: number; suddenMs: number;
  /** How often the room wakes while toys are on a path (the screens glide in between). */
  tickMs: number;
  /** Party points the game recommends for each player on the winning team. */
  rewardBase: number;
  rules: PathParams;
  /** The teams, when the experience dealt them (duelgame / the lab); else dealt here. */
  teams?: TeamAssignment;
}
export interface ProtoTeam { teamId: 'A' | 'B'; captainId: PlayerId; members: PlayerId[]; credit: Record<PlayerId, number> }
export interface ProtoState {
  cfg: ProtoConfig;
  stage: 'running' | 'sudden' | 'done';
  startedAt: number;
  /** The bell; in sudden death, when it is called off. */
  endsAt: number;
  field: PathField;
  teams: [ProtoTeam, ProtoTeam];
  winner?: 'A' | 'B';
}
export type ProtoAction = { kind: 'move'; to: number; lane: number } | { kind: 'switch'; to: string } | { kind: 'character'; to: string } | { kind: 'big' } | { kind: 'send' };

const defaults = (rules: PathParams): ProtoConfig => ({ bellMs: 300_000, suddenMs: 30_000, tickMs: 400, rewardBase: 1, rules });

/** Stored state loses empty lists and maps: put them back before reading. */
function whole(s: ProtoState): ProtoState {
  return { ...s, field: wholePaths(s.field, s.cfg.rules), teams: s.teams.map((t): ProtoTeam => ({ ...t, members: t.members || [], credit: t.credit || {} })) as [ProtoTeam, ProtoTeam] };
}
/** Who is here on each team, for the shared screen (nobody at all: as if everyone were). */
function present(ctx: MatchCtx, s: ProtoState): ProtoState {
  let changed = false;
  const sides = s.field.sides.map((side): PathSide => {
    const here = side.members.filter((m) => ctx.connected(m));
    const active = here.length ? here : side.members;
    if (active.length === side.active.length && active.every((m) => side.active.includes(m))) return side;
    changed = true;
    return { ...side, active };
  });
  return changed ? { ...s, field: { ...s.field, sides: sides as [PathSide, PathSide] } } : s;
}
const teamOf = (s: ProtoState, pid: PlayerId) => teamIndexOf(s.teams, pid);

function parse(raw: unknown): ProtoAction | null {
  const a = raw as Record<string, unknown> | null;
  if (a?.kind === 'move' && typeof a.to === 'number' && Number.isFinite(a.to) && a.to >= 0 && a.to <= 1 && (a.lane === 0 || a.lane === 1)) return { kind: 'move', to: a.to, lane: a.lane };
  if ((a?.kind === 'switch' || a?.kind === 'character') && typeof a.to === 'string') return { kind: a.kind, to: a.to };
  if (a?.kind === 'big' || a?.kind === 'send') return { kind: a.kind };
  return null;
}
function press(f: PathField, who: PlayerId, a: ProtoAction, now: number, p: PathParams): Did {
  const me = f.shooters.find((s) => s.id === who);
  if (!me) return { error: 'No defender' };
  if (a.kind === 'switch') return switchWeapon(f, who, now, p, a.to);
  if (a.kind === 'big') return bigShot(f, who, now, p);
  if (a.kind === 'send') return sendUnit(f, who, now, p);
  if (a.kind === 'move') {
    const next = directRunner(me, p, a.to, a.lane);
    return { field: { ...f, shooters: f.shooters.map((s) => s === me ? next : s) } };
  }
  const teammate = f.shooters.find((s) => s.side === me.side && s.id !== who && s.character === a.to);
  if (!DEFENDERS.some((k) => k === a.to) || teammate?.chosen) return { error: 'Choose an available character' };
  // Suggested looks keep every seat distinct before anyone picks. Only an explicit choice reserves a look.
  const shooters = f.shooters.map((s) => {
    if (s === me) return { ...me, character: a.to, chosen: true };
    if (s === teammate) return { ...s, character: me.character };
    return s;
  });
  return { field: { ...f, shooters } };
}

export const TOWER_RULES = 'Toys march on your tree to steal its ten presents: a soldier or a mouse takes one, a bear takes two. Push the thumb pad to run and meet them on the shared screen: you throw by yourself. Snowball hits one toy hard, Cannon hits a group, Frost slows toys. Stop toys to charge up, then fire a Big One or send a bear at the other tree. Two Big Ones on the same toys hit three times as hard. The first tree left bare loses.';

function define(o: { id: string; label: string; rules: string; base: PathParams }): GameDefinition<ProtoConfig, ProtoState, ProtoAction> {
  const logLabel = `☃️ ${o.label}`;

  /** `why` may name the teams as `{win}` and `{lose}`: the win card then says which elves ("the Green elves have no presents left"). */
  function finish(ctx: MatchCtx, s: ProtoState, winner: 'A' | 'B' | null, why: string): Transition<ProtoState> {
    const w = winner === 'A' ? 0 : 1;
    const reason = winner ? why.replace('{win}', TEAM_NAMES[w]).replace('{lose}', TEAM_NAMES[1 - w]) : why;
    const done: ProtoState = { ...s, stage: 'done', ...(winner ? { winner } : {}) };
    const [a, b] = s.field.sides;
    const metrics = {
      presents: { A: Math.max(0, a.lives), B: Math.max(0, b.lives) }, stopped: { A: a.stopped, B: b.stopped }, sends: { A: a.sent, B: b.sent }, bigs: { A: a.bigs, B: b.bigs }, pairs: { A: a.pairs, B: b.pairs },
      dealt: { A: a.dealt, B: b.dealt }, waves: s.field.wave, ms: s.field.asOf - s.startedAt,
      teams: s.teams.map((t) => ({ teamId: t.teamId, captainId: t.captainId, members: t.members })), paths: PATHS_VERSION, map: s.cfg.rules.map ?? 0,
    };
    const { result, event } = captainTeams({ gameId: o.id, instanceId: ctx.instanceId, mode: ctx.mode, duelists: ctx.duelists!, policyVersion: '1', label: logLabel }, s.teams, winner, reason, s.cfg.rewardBase, metrics);
    return { state: done, result, events: [event] };
  }

  /** The bell (or the end of sudden death), and a wake-up while anything is walking (else when the next wave sets out). */
  function deadlines(s: ProtoState, now: number) {
    const next = busy(s.field) || s.field.shooters.some((s) => s.goal != null) ? Math.max(now, s.field.asOf) + s.cfg.tickMs : Math.max(now + 100, s.field.nextWaveAt);
    return [{ id: 'end', at: s.endsAt }, ...(next < s.endsAt ? [{ id: 'tick', at: next }] : [])];
  }

  /** The field brought up to `now`, and what follows: a tree with nothing under it, the bell, sudden death. */
  function settle(ctx: MatchCtx, s0: ProtoState): { state: ProtoState; over?: Transition<ProtoState>; said?: string[] } {
    let s = present(ctx, s0);
    const p = s.cfg.rules, said: string[] = [];
    const lives = () => [s.field.sides[0].lives, s.field.sides[1].lives];
    if (s.stage === 'running') {
      s = { ...s, field: advance(s.field, Math.min(ctx.now, s.endsAt), p) };
      const [a, b] = lives();
      if (a <= 0 || b <= 0) {
        if (a > 0 || b > 0) return { state: s, over: finish(ctx, s, a <= 0 ? 'B' : 'A', 'the {lose} have no presents left') };
        // both in the same step: the one that lost more loses; then whoever stopped more toys; then the host
        if (a !== b) return { state: s, over: finish(ctx, s, a > b ? 'A' : 'B', 'both trees emptied together, the {lose} lost more') };
        return { state: s, over: byStopped(ctx, s, 'both trees emptied in the same moment') };
      }
      if (ctx.now < s.endsAt) return { state: s };
      if (a !== b) return { state: s, over: finish(ctx, s, a > b ? 'A' : 'B', 'time was called: the {win} have more presents') };
      s = { ...s, stage: 'sudden', endsAt: s.endsAt + s.cfg.suddenMs };
      said.push(`${logLabel}: time was called with the trees level. Sudden death: the next present taken decides`);
    }
    // sudden death: play on, and the next present taken decides
    s = { ...s, field: advance(s.field, Math.min(ctx.now, s.endsAt), p, { sudden: true }) };
    const [a, b] = lives();
    if (decided(s.field, true)) {
      if (a !== b) return { state: s, over: finish(ctx, s, a > b ? 'A' : 'B', 'sudden death: the {win} took the next present') };
      return { state: s, over: byStopped(ctx, s, 'both lost a present in the same moment') };
    }
    if (ctx.now >= s.endsAt) return { state: s, over: byStopped(ctx, s, 'level after sudden death') };
    return { state: s, said };
  }
  /** Dead level: whoever stopped more toys; still level, whoever's elves hurt the toys more (their throws, not the
   *  toys' own bumps); still level, the host decides. */
  function byStopped(ctx: MatchCtx, s: ProtoState, why: string): Transition<ProtoState> {
    const [a, b] = s.field.sides;
    if (a.stopped !== b.stopped) return finish(ctx, s, a.stopped > b.stopped ? 'A' : 'B', `${why}: the {win} stopped more toys`);
    const thrown = (x: PathSide) => Object.entries(x.dealt || {}).reduce((n, [what, hurt]) => n + (what === 'melee' ? 0 : hurt), 0);
    const [ha, hb] = [thrown(a), thrown(b)];
    return Math.abs(ha - hb) > 1e-6 ? finish(ctx, s, ha > hb ? 'A' : 'B', `${why}: the {win} hit the toys harder`) : finish(ctx, s, null, why);
  }

  /** The game as every screen draws it: the field as of its last step (a screen glides each toy on from there). */
  function publicView(s: ProtoState, now: number): ProtoView {
    const p = s.cfg.rules;
    return {
      stage: s.stage, ...(s.stage === 'sudden' ? { sudden: true } : {}), startedAt: s.startedAt, endsAt: s.endsAt, winner: s.winner ?? null, rules: p,
      field: s.stage === 'done' ? s.field : advance(s.field, Math.min(now, s.endsAt), p, { sudden: s.stage === 'sudden' }),
      teams: s.teams.map((t) => ({ teamId: t.teamId, captainId: t.captainId, members: t.members })),
    };
  }

  const def: GameDefinition<ProtoConfig, ProtoState, ProtoAction> = {
    id: o.id, version: '8', label: o.label, emoji: '☃️', rules: o.rules,
    categories: ['team_based', 'cross_device', 'real_time_action'],
    supportedModes: ['captain_teams'],
    maxPlayers: 8, bestOf: 3, alwaysFill: true,
    compatibility: {
      version: 1, environments: ['in_person', 'remote', 'hybrid'], displayRole: 'required_shared_world', topology: ['phone_to_shared_display'],
      devices: [{ feature: 'touch', required: false, fallback: 'buttons work with a mouse or keyboard' }], players: { min: 2, max: 8 }, modes: ['captain_teams'],
    },

    validateConfig(raw) {
      const r = (raw && typeof raw === 'object' ? raw : {}) as Partial<ProtoConfig>;
      const d = defaults(o.base);
      const c: ProtoConfig = { ...d, ...r, rules: { ...d.rules, ...(r.rules || {}) } };
      const p = c.rules;
      const ok = c.bellMs > 0 && c.suddenMs >= 0 && c.tickMs >= 100 && c.rewardBase >= 0 && p.stepMs >= 20 && p.lives >= 1 && p.starts.length >= 4 && p.starts.every((q) => q > 0 && q < 1)
        && p.range > 0 && p.run > 0 && (p.front ?? 0) >= 0 && (p.front ?? 0) < Math.min(...p.starts) && p.waveMs >= 1000 && p.firstWaveMs >= 0 && p.toughen >= 0 && Object.keys(p.weapons).length >= 1 && p.wave.length >= 1
        && Object.values(p.units).every((u) => u.hp > 0 && u.speed > 0 && u.gap > 0 && u.leak >= 1 && u.charge >= 0 && u.melee >= 0)
        && !!p.units[p.send.kind] && p.send.count >= 1 && p.send.tough > 0 && p.send.quick > 0 && p.full > 0 && p.comeback >= 0 && p.big > 0 && p.pair >= 1 && p.stunMs >= 0 && p.switchMs >= 0;
      if (!ok) throw new Error(`bad ${o.label} settings`);
      return c;
    },

    // sudden death, then toys stopped, then the harm the elves did, settle nearly every tie; a dead level goes to the host
    canAlwaysResolve: (mode) => (mode === 'captain_teams' ? { ok: true } : { ok: false, reason: 'captains and teams only' }),

    createInitialState(ctx, c) {
      if (!ctx.duelists) throw new Error(`${o.label} needs two captains`);
      const deal = dealTeams(ctx, c.teams);
      const members = deal.teams.map((t) => t.memberIds) as [string[], string[]];
      if (members.some((m) => m.length > 4)) throw new Error(`${o.label} holds four a side`);
      // waves are sized for the bigger team; the smaller one throws harder (newPaths)
      const seed = Math.floor(ctx.rng() * 0x7fffffff);
      // a village map for this game, from its seed (a config may name one: `rules.map`); its street's forks
      // come with the map
      const map = mapRules(c.rules.map ?? seed % MAP_COUNT);
      const { forks: _f, map: _m, ...plain } = c.rules;
      const rules: PathParams = { ...plain, ...map, crowd: Math.max(members[0].length, members[1].length) };
      const cfg: ProtoConfig = { ...c, rules };
      const state: ProtoState = present(ctx, {
        cfg, stage: 'running', startedAt: ctx.now, endsAt: ctx.now + c.bellMs, field: newPaths(ctx.now, rules, seed, members),
        teams: deal.teams.map((t): ProtoTeam => ({ teamId: t.teamId, captainId: t.captainId, members: t.memberIds, credit: {} })) as [ProtoTeam, ProtoTeam],
      });
      return { state, deadlines: deadlines(state, ctx.now), events: [`${logLabel}: the Red elves against the Green elves. The toys are coming!`] };
    },

    validateAction(ctx, raw, who, a0) {
      const s0 = whole(raw);
      if (s0.stage === 'done') return { ok: false, error: 'The game is over' };
      if (teamOf(s0, who) < 0) return { ok: false, error: "You're not on a team" };
      const a = parse(a0);
      if (!a) return { ok: false, error: 'Not one of the buttons' };
      const now = a.kind === 'character' ? { state: s0 } : settle(ctx, s0);
      if ('over' in now && now.over) return { ok: false, error: 'The game is over' };
      const did = press(now.state.field, who, a, ctx.now, now.state.cfg.rules);
      return did.error != null ? { ok: false, error: did.error } : { ok: true, action: a };
    },

    reduce(ctx, raw, who, a) {
      // a look is chosen while the instructions are up, when the field's clock is stopped: it must not move the field
      if (a.kind === 'character') { const s = whole(raw), did = press(s.field, who, a, ctx.now, s.cfg.rules); return { state: did.field ? { ...s, field: did.field } : s }; }
      const now = settle(ctx, whole(raw));
      if (now.over) return now.over;
      const s = now.state, ti = teamOf(s, who);
      const did = ti >= 0 ? press(s.field, who, a, ctx.now, s.cfg.rules) : { error: 'no team' };
      const events = now.said?.length ? { events: now.said } : {};
      if (did.error != null) return { state: s, deadlines: deadlines(s, ctx.now), ...events };
      const state: ProtoState = { ...s, field: did.field };
      return { state, deadlines: deadlines(state, ctx.now), ...events };
    },

    onDeadline(ctx, raw) {
      const s0 = whole(raw);
      if (s0.stage === 'done') return { state: s0 };
      const now = settle(ctx, s0);
      if (now.over) return now.over;
      return { state: now.state, deadlines: deadlines(now.state, ctx.now), ...(now.said?.length ? { events: now.said } : {}) };
    },

    // which defender to be is chosen on the Ready screen
    beforeStart: (action) => (action as { kind?: unknown } | null)?.kind === 'character',

    shiftTime(raw, ms) {
      const s = whole(raw);
      return { ...s, startedAt: s.startedAt + ms, endsAt: s.endsAt + ms, field: shiftPaths(s.field, ms, s.cfg.rules) };
    },

    offers(ctx, raw, who) {
      const s0 = whole(raw);
      if (s0.stage === 'done' || teamOf(s0, who) < 0) return [];
      const now = settle(ctx, s0);
      return now.over ? [] : handOffers(ctx, now.state, who);
    },

    projectForPlayer(raw, pid, now) {
      const s = whole(raw), v = publicView(s, now);
      return { ...v, myTeam: myTeamOf(s.teams, pid) };
    },
    projectForTv: (raw, now) => publicView(whole(raw), now),
    projectForHost: (raw, now) => publicView(whole(raw), now),
  };
  return def;
}

/** How far from home a simulated hand goes looking for toys: they come to it, and it can still get back. */
const HOLD = 0.45;
/** What a simulated hand would press: spend a full charge (on a crowd, a bear or toys a teammate has stunned; on a bear
 *  of its own when home is quiet), run to a toy that is getting past everybody, the one nearest their tree first, change
 *  launcher when there is a reason, and with nothing to do go back to its own post, so a team is never all up the road. */
export function handOffers(ctx: MatchCtx, s: ProtoState, who: PlayerId): ProtoAction[] {
  const f = s.field, p = s.cfg.rules, me = f.shooters.find((x) => x.id === who);
  if (!me) return [];
  const mine = targetsOf(f, me, p), skill = ctx.skill ?? 0.6;
  const mates = f.shooters.filter((x) => x.side === me.side && x.id !== who);
  const covered = (id: string) => mates.some((m) => m.weapon !== 'frost' && targetsOf(f, m, p).some((u) => u.id === id));
  const ours = f.units.filter((u) => u.foe === me.side && u.hp > 0 && u.pos >= 0).sort((a, b) => b.pos - a.pos);
  if (charged(me, p)) {
    const hit = bigTargets(f, me, p);
    if (hit.length >= 3 || hit.some((u) => u.kind === 'brute' || (skill >= 0.4 && stunned(u, ctx.now) && u.stunBy !== who))) return [{ kind: 'big' }];
    if (ours.every((u) => u.pos < 0.6 || covered(u.id) || (mine.length === 1 && mine[0] === u))) return [{ kind: 'send' }];
  }
  const go = (to: number, lane: number): ProtoAction[] => {
    return Math.abs(to - (me.goal ?? me.pos)) > p.range / 2 || (me.goalLane ?? me.lane ?? 0) !== lane ? [{ kind: 'move', to, lane }] : [];
  };
  /** Someone else has this toy: in their reach now, or they are on their way to it. */
  const taken = (u: PathUnit) => covered(u.id) || mates.some((m) => m.goal != null && m.weapon !== 'frost' && Math.abs(m.goal - u.pos) <= p.range);
  /** The one to go is whoever is nearest; close to the tree, whoever sees it first. */
  const nearest = (u: PathUnit) => u.pos > 0.7 || mates.every((m) => Math.abs(m.pos - u.pos) >= Math.abs(me.pos - u.pos));
  const inTime = (u: PathUnit) => (1 - p.range - me.pos) / p.run < (1 - u.pos) / (p.units[u.kind].speed * (u.by ? p.send.quick : 1));
  const loose = ours.find((u) => !mine.includes(u) && !taken(u) && nearest(u) && inTime(u));
  // (a toy in reach is left for one well ahead of it, not for one behind it)
  if (loose && (!mine.length || loose.pos > mine[0].pos + p.range)) { const run = go(Math.max(HOLD, Math.min(1, loose.pos + p.range * 0.7)), Math.max(0, branchOf(f, loose, p)) % 2); if (run.length) return run; }
  if (skill >= 0.25 && throwing(me, ctx.now)) {
    const near = mine.filter((u) => mine[0].pos - u.pos <= (p.weapons.cannon?.splash ?? 0));
    const want = skill >= 0.5 && mine.some((u) => u.kind === 'brute' && covered(u.id)) && !mates.some((m) => m.weapon === 'frost' && Math.abs(m.pos - me.pos) < p.range) ? 'frost' : near.length >= 2 ? 'cannon' : 'snowball';
    if (mine.length && me.weapon !== want && p.weapons[want]) return [{ kind: 'switch', to: want }];
  }
  if (!mine.length && !loose) { const crew = f.sides[me.side].members; return go(startPlaces(crew.length, p)[Math.max(0, crew.indexOf(who))], me.goalLane ?? me.lane ?? 0); }
  return [];
}

export const towers = define({ id: 'elf_tower_wars', label: 'Elf Snowball Chaos', rules: TOWER_RULES, base: CLASH_PATHS });

/** What the shooter `who` is throwing at now, if anything (a screen draws the shot). */
export const shotOf = (f: PathField, who: PlayerId, p: PathParams, now: number): PathUnit | null => {
  const s = f.shooters.find((x) => x.id === who);
  return s && throwing(s, now) && (p.weapons[s.weapon]?.dps || 0) > 0 ? aimOf(f, s, p) : null;
};
