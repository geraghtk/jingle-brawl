// Elf Tower Wars ("you are the tower"). One street winds through Santa's village between the two teams'
// trees; wind-up toys of both teams march at the other tree to take the presents from under it, and where
// two meet they bump, then get past each other. Every player is an elf with a launcher on a post beside the
// street, on their own team's half, throwing by themselves at toys in range. No plan phase, no rounds, no
// turns: waves never stop and each is sturdier. A phone is a pad of nine buttons in five groups: hop back or forward,
// switch launcher, the Big One, send a swarm or a brute, level up. Each team has ten presents; a team with
// none left loses at once, and that is how a game ends: there is no round clock. A long stop (`bellMs`, minutes)
// ends a game nobody is winning: the team with more presents, and level there is sudden death (the next present
// taken decides). The street is one of the village maps (view.ts), picked from the seed.
// The rules are engines/paths.ts, a fixed-step simulation the room advances lazily. Mode `captain_teams` only.
import type { PlayerId } from '../../types';
import type { GameDefinition, MatchCtx, Transition } from '../contracts';
import { advance, aimOf, bigShot, bigTarget, busy, CLASH_PATHS, decided, hop, levelCost, levelUp, maxLevel, newPaths, PATHS_VERSION, purseOf, sendUnits, shiftPaths, switchWeapon, targetsOf, throwing, wholePaths } from '../engines/paths';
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
export type ProtoAction = { kind: 'hop'; dir: -1 | 1 } | { kind: 'switch'; to?: string } | { kind: 'big' } | { kind: 'send'; unit: string } | { kind: 'level' };

const defaults = (rules: PathParams): ProtoConfig => ({ bellMs: 300_000, suddenMs: 30_000, tickMs: 400, rewardBase: 1, rules });

/** Stored state loses empty lists and maps: put them back before reading. */
function whole(s: ProtoState): ProtoState {
  return { ...s, field: wholePaths(s.field, s.cfg.rules), teams: s.teams.map((t): ProtoTeam => ({ ...t, members: t.members || [], credit: t.credit || {} })) as [ProtoTeam, ProtoTeam] };
}
/** Who is here on each team, so a stopped toy pays them (nobody at all: as if everyone were). */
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
  if (a?.kind === 'hop') return a.dir === 1 || a.dir === -1 ? { kind: 'hop', dir: a.dir } : null;
  if (a?.kind === 'switch') return a.to == null ? { kind: 'switch' } : typeof a.to === 'string' && a.to.length <= 20 ? { kind: 'switch', to: a.to } : null;
  if (a?.kind === 'big' || a?.kind === 'level') return { kind: a.kind };
  if (a?.kind === 'send') return typeof a.unit === 'string' && a.unit.length <= 20 ? { kind: 'send', unit: a.unit } : null;
  return null;
}
/** One press, on a field already brought up to `now`. */
function press(f: PathField, who: PlayerId, a: ProtoAction, now: number, p: PathParams): Did {
  switch (a.kind) {
    case 'hop': return hop(f, who, a.dir, now, p);
    case 'switch': return switchWeapon(f, who, now, p, a.to);
    case 'big': return bigShot(f, who, now, p);
    case 'send': return sendUnits(f, who, a.unit, now, p);
    case 'level': return levelUp(f, who, now, p);
  }
}

export const TOWER_RULES = "The duellists captain two teams, the Red elves and the Green elves. One street runs between the two teams' Christmas trees, and on some maps it forks. Every few seconds both teams' wind-up toys set out at the other tree; where two meet they bump, then get past each other. You are an elf on a post on your team's half: you throw by yourself at their toys in range. Hop to another post, switch launcher, fire the Big One, or spend your coins to level up or to add toys to your team's next wave. A toy that reaches a tree steals a present, and every wave is sturdier than the last. The game runs until one tree has no presents left: that team loses.";

function define(o: { id: string; label: string; rules: string; base: PathParams }): GameDefinition<ProtoConfig, ProtoState, ProtoAction> {
  const logLabel = `🏰 ${o.label}`;

  /** `why` may name the teams as `{win}` and `{lose}`: the win card then says which elves ("the Green elves have no presents left"). */
  function finish(ctx: MatchCtx, s: ProtoState, winner: 'A' | 'B' | null, why: string): Transition<ProtoState> {
    const w = winner === 'A' ? 0 : 1;
    const reason = winner ? why.replace('{win}', TEAM_NAMES[w]).replace('{lose}', TEAM_NAMES[1 - w]) : why;
    const done: ProtoState = { ...s, stage: 'done', ...(winner ? { winner } : {}) };
    const [a, b] = s.field.sides;
    const metrics = {
      presents: { A: Math.max(0, a.lives), B: Math.max(0, b.lives) }, stopped: { A: a.stopped, B: b.stopped }, sends: { A: a.sent, B: b.sent }, levels: { A: a.levels, B: b.levels },
      dealt: { A: a.dealt, B: b.dealt }, waves: s.field.wave, ms: s.field.asOf - s.startedAt,
      teams: s.teams.map((t) => ({ teamId: t.teamId, captainId: t.captainId, members: t.members })), paths: PATHS_VERSION, map: s.cfg.rules.map ?? 0,
    };
    const { result, event } = captainTeams({ gameId: o.id, instanceId: ctx.instanceId, mode: ctx.mode, duelists: ctx.duelists!, policyVersion: '1', label: logLabel }, s.teams, winner, reason, s.cfg.rewardBase, metrics);
    return { state: done, result, events: [event] };
  }

  /** The bell (or the end of sudden death), and a wake-up while anything is walking (else when the next wave sets out). */
  function deadlines(s: ProtoState, now: number) {
    const next = busy(s.field) ? Math.max(now, s.field.asOf) + s.cfg.tickMs : Math.max(now + 100, s.field.nextWaveAt);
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
    id: o.id, version: '5', label: o.label, emoji: '🏰', rules: o.rules,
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
      const ok = c.bellMs > 0 && c.suddenMs >= 0 && c.tickMs >= 100 && c.rewardBase >= 0 && p.stepMs >= 20 && p.lives >= 1 && p.posts.length >= 4 && p.posts.every((q) => q > 0 && q < 1)
        && p.range > 0 && p.waveMs >= 1000 && p.firstWaveMs >= 0 && p.toughen >= 0 && Object.keys(p.weapons).length >= 1 && p.wave.length >= 1
        && Object.values(p.units).every((u) => u.hp > 0 && u.speed > 0 && u.gap > 0 && u.leak >= 1 && u.bounty >= 0 && u.melee >= 0)
        && Object.values(p.sends).every((k) => !!p.units[k.unit] && k.count >= 1 && k.cost > 0) && p.levelCosts.every((n) => n > 0) && p.bigMs > 0 && p.hopMs >= 0 && p.switchMs >= 0;
      if (!ok) throw new Error(`bad ${o.label} settings`);
      return c;
    },

    // sudden death, then toys stopped, then the harm the elves did, settle nearly every tie; a dead level goes to the host
    canAlwaysResolve: (mode) => (mode === 'captain_teams' ? { ok: true } : { ok: false, reason: 'captains and teams only' }),

    createInitialState(ctx, c) {
      if (!ctx.duelists) throw new Error(`${o.label} needs two captains`);
      const deal = dealTeams(ctx, c.teams);
      const members = deal.teams.map((t) => t.memberIds) as [string[], string[]];
      if (members.some((m) => m.length > c.rules.posts.length)) throw new Error(`${o.label} holds ${c.rules.posts.length} a side`);
      // waves are sized for the bigger team; the smaller one throws harder (newPaths)
      const seed = Math.floor(ctx.rng() * 0x7fffffff);
      // a village map for this game, from its seed (a config may name one: `rules.map`); its street's forks and the
      // branch each post is beside come with the map
      const map = mapRules(c.rules.map ?? seed % MAP_COUNT);
      const { forks: _f, postLanes: _l, map: _m, ...plain } = c.rules;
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
      const now = settle(ctx, s0);
      if (now.over) return { ok: false, error: 'The game is over' };
      const did = press(now.state.field, who, a, ctx.now, now.state.cfg.rules);
      return did.error != null ? { ok: false, error: did.error } : { ok: true, action: a };
    },

    reduce(ctx, raw, who, a) {
      const now = settle(ctx, whole(raw));
      if (now.over) return now.over;
      const s = now.state, ti = teamOf(s, who);
      const did = ti >= 0 ? press(s.field, who, a, ctx.now, s.cfg.rules) : { error: 'no team' };
      const events = now.said?.length ? { events: now.said } : {};
      if (did.error != null) return { state: s, deadlines: deadlines(s, ctx.now), ...events };
      const spent = Math.max(0, purseOf(s.field, who) - purseOf(did.field, who));
      const teams = s.teams.map((t, i) => (i === ti && spent ? { ...t, credit: { ...t.credit, [who]: (t.credit[who] || 0) + spent } } : t)) as [ProtoTeam, ProtoTeam];
      const state: ProtoState = { ...s, field: did.field, teams };
      return { state, deadlines: deadlines(state, ctx.now), ...events };
    },

    onDeadline(ctx, raw) {
      const s0 = whole(raw);
      if (s0.stage === 'done') return { state: s0 };
      const now = settle(ctx, s0);
      if (now.over) return now.over;
      return { state: now.state, deadlines: deadlines(now.state, ctx.now), ...(now.said?.length ? { events: now.said } : {}) };
    },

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
      return { ...v, myTeam: myTeamOf(s.teams, pid), myPurse: purseOf(v.field, pid) };
    },
    projectForTv: (raw, now) => publicView(whole(raw), now),
    projectForHost: (raw, now) => publicView(whole(raw), now),
  };
  return def;
}

/** What a simulated hand would press now, on a state already brought up to `ctx.now`: one thing, the most
 *  pressing. The Big One when a toy is in its reach; with nothing in range, a hop towards the free post where
 *  it can meet the furthest-along toy nobody is throwing at; the cannon for a crowd, the frost for a brute a
 *  teammate is already hurting; a level when it can be paid for, and toys for the other team when the purse
 *  is comfortably over that. `ctx.skill` (0 to 1) scales how much of that it does. */
export function handOffers(ctx: MatchCtx, s: ProtoState, who: PlayerId): ProtoAction[] {
  const f = s.field, p = s.cfg.rules, me = f.shooters.find((x) => x.id === who);
  if (!me) return [];
  const skill = Math.max(0, Math.min(1, ctx.skill ?? 0.6));
  const free = throwing(me, ctx.now);
  const mates = f.shooters.filter((x) => x.side === me.side && x !== me);
  const hurts = (x: { weapon: string }) => (p.weapons[x.weapon]?.dps || 0) > 0;
  const coveredBy = (u: PathUnit) => mates.filter((m) => hurts(m) && Math.abs(u.pos - p.posts[m.post]) <= p.range);
  const mine = targetsOf(f, me, p);

  if (free && ctx.now >= (me.bigAt || 0) && bigTarget(f, me, p)) return [{ kind: 'big' }];

  // nothing to throw at: go and meet the furthest-along toy that nobody has in range
  if (free && !mine.length) {
    const foes = f.units.filter((u) => u.foe === me.side && u.pos >= 0 && u.hp > 0).sort((a, b) => b.pos - a.pos);
    const lead = foes.find((u) => !coveredBy(u).length);
    const taken = new Set(mates.map((m) => m.post));
    if (lead) {
      // the first free post it can reach before the toy has gone by
      const reach = (k: number) => p.posts[k] + p.range >= lead.pos + lead.v * ((Math.abs(k - me.post) * p.hopMs) / 1000 + 0.3);
      const want = p.posts.map((_, k) => k).filter((k) => !taken.has(k) && reach(k)).sort((x, y) => Math.abs(p.posts[x] - lead.pos) - Math.abs(p.posts[y] - lead.pos))[0];
      // (one goes: of the teammates with nothing to throw at, the nearest)
      const idle = mates.filter((m) => !targetsOf(f, m, p).length && throwing(m, ctx.now));
      const nearer = want != null && idle.some((m) => Math.abs(m.post - want) < Math.abs(me.post - want) || (Math.abs(m.post - want) === Math.abs(me.post - want) && m.id < me.id));
      if (want != null && want !== me.post && !nearer) return [{ kind: 'hop', dir: want > me.post ? 1 : -1 }];
    }
  }

  // the launcher for what is in range (a switch costs a moment without throwing, so only for a reason)
  if (free && skill >= 0.25) {
    const names = Object.keys(p.weapons), plain = names[0];
    const splash = names.find((n) => p.weapons[n].splash), slowing = names.find((n) => (p.weapons[n].slow ?? 1) < 1 && !p.weapons[n].dps);
    const brute = mine.find((u) => p.units[u.kind].leak > 1);
    let want = me.weapon;
    if (mine.length >= 3 && splash) want = splash;
    else if (brute && slowing && skill >= 0.5 && coveredBy(brute).length) want = slowing;
    else if (!mine.length || (me.weapon === slowing && !brute)) want = plain;
    if (want !== me.weapon) return [{ kind: 'switch', to: want }];
  }

  // coins: a level when it can be paid for; toys for the other team when the purse is comfortably over that
  const have = purseOf(f, who), next = levelCost(me, p), top = (me.level || 1) >= maxLevel(p);
  const out: ProtoAction[] = [];
  if (!top && have + 1e-9 >= next) out.push({ kind: 'level' });
  const keep = top ? 0 : next * (0.25 + 0.5 * (1 - skill));
  for (const [unit, k] of Object.entries(p.sends)) if (have >= k.cost + keep) out.push({ kind: 'send', unit });
  return out;
}

export const towers = define({ id: 'elf_tower_wars', label: 'Elf Tower Wars', rules: TOWER_RULES, base: CLASH_PATHS });

/** What the shooter `who` is throwing at now, if anything (a screen draws the shot). */
export const shotOf = (f: PathField, who: PlayerId, p: PathParams, now: number): PathUnit | null => {
  const s = f.shooters.find((x) => x.id === who);
  return s && throwing(s, now) && (p.weapons[s.weapon]?.dps || 0) > 0 ? aimOf(f, s, p) : null;
};
