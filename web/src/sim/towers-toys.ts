// Elf Tower Wars, toy balance by simulation: for every toy sent, where it went (arrived / blocked / died, to what, how
// much health it had left, what it did), what the simulated hands buy, and one-toy-on-a-lane controlled tests.
// Only reads the real engine (lanes.ts, towers.ts); `battleToys` is `battle()` from towers-sim.ts with a tracker.
//   npx vite-node web/src/sim/towers-toys-report.ts -- --battles 300
import { rng as makeRng } from '../core/rng';
import type { Rng } from '../core/rng';
import { apply, NOW, table } from '../core/testkit';
import { Tx } from '../core/tx';
import type { Game } from '../core/types';
import { assignTeams } from '../core/minigames/engines/teams';
import { arenaAct, arenaDeadline, arenaOf, startArena } from '../core/minigames/runtime';
import { advance, build, DEFAULT_LANES, guardTarget, newField, PACK_GAP, powerOf, send, targetOf, wholeField, zap, zapTarget } from '../core/minigames/engines/lanes';
import type { Field, LaneParams, Unit } from '../core/minigames/engines/lanes';
import { DEFAULTS, handOffers, toughAt } from '../core/minigames/towers/towers';
import type { Leaning, TowerAction, TowerState } from '../core/minigames/towers/towers';

export interface Hands { react: number; lean?: Leaning }
export const AVERAGE: Hands = { react: 700 };
export const of = (...leans: Leaning[]): Hands[] => leans.map((lean) => ({ ...AVERAGE, lean }));
export const allrounders = (n: number): Hands[] => Array.from({ length: n }, () => ({ ...AVERAGE }));

export type Src = 'snow' | 'cannon' | 'guard' | 'zap' | 'combo';
export const SRCS: Src[] = ['snow', 'cannon', 'guard', 'zap', 'combo'];
export type Fate = 'arrived' | 'blocked' | 'died' | 'alive';
export interface Toy {
  id: string; kind: string; side: number; lane: number; round: number; max: number;
  fate: Fate; hpLeft: number; wdmg: number; lost: Record<Src, number>;
  /** the enemy towers on its lane when it set out: how many, and their summed power */
  laneTowers: number; lanePower: number; diedAt?: number;
}
export interface Spend { n: number; e: number }
export interface RoundRec {
  round: number; side: number;
  toys: Record<string, Spend>; towers: Record<string, Spend>; zap: Spend; shield: Spend; combo: Spend;
  /** zaps that hit, by what they hit */
  zapAt: Record<string, number>;
  /** towers standing when the march began: per lane, kinds with levels (e.g. "snow2") */
  stood: string[][];
}
export interface Built { round: number; side: number; kind: string; cost: number }
export interface Run {
  winner: 'A' | 'B' | null; reason: string; ms: number; fell: boolean; rounds: number; health: [number, number];
  toys: Toy[]; recs: RoundRec[]; builds: Built[]; sentCards: number; sentUnits: number;
}

const zeroLost = (): Record<Src, number> => ({ snow: 0, cannon: 0, guard: 0, zap: 0, combo: 0 });
const toGo = (u: Unit) => 1 - u.pos;

/** The engine's `step`, copied, with damage handed to `rec` by source. Keep identical in effect (`selfCheck` proves it). */
interface Rec { dmg(u: Unit, amt: number, src: Src): void; fate(u: Unit, f: Fate, at: number, hpLeft: number, wdmg: number): void }
function stepCopy(f: Field, dt: number, at: number, p: LaneParams, rec: Rec | null) {
  for (const u of f.units) {
    const enemy = f.sides[1 - u.side];
    let slow = 1;
    for (const t of enemy.towers) { const k = p.towers[t.kind]; if (k.slow < 1 && t.lane === u.lane && Math.abs(toGo(u) - p.slots[t.slot]) <= (k.range * (k.dps ? 1 : powerOf(t, p)))) slow = Math.min(slow, k.slow); }
    u.v = p.units[u.kind].speed * slow;
    u.pos = Math.min(1, u.pos + (u.v * dt) / 1000);
  }
  for (const side of [0, 1]) for (const t of f.sides[side].towers) {
    const k = p.towers[t.kind];
    if (!k.dps) continue;
    const u = targetOf(f, side, t, p);
    if (!u) continue;
    const hurt = (k.dps * powerOf(t, p) * dt) / 1000;
    if (k.splash) { for (const v of f.units) if (v.side !== side && v.lane === t.lane && Math.abs(v.pos - u.pos) <= k.splash) { rec?.dmg(v, Math.min(hurt, Math.max(0, v.hp)), t.kind as Src); v.hp -= hurt; } }
    else { rec?.dmg(u, Math.min(hurt, Math.max(0, u.hp)), t.kind as Src); u.hp -= hurt; }
  }
  if (p.guard) for (const side of [0, 1]) for (let lane = 0; lane < p.lanes; lane++) {
    const u = guardTarget(f, side, lane, p);
    if (u) { const h = (p.guard * dt) / 1000; rec?.dmg(u, Math.min(h, Math.max(0, u.hp)), 'guard'); u.hp -= h; }
  }
  const left: Unit[] = [];
  for (const u of f.units) {
    const enemy = f.sides[1 - u.side];
    if (u.hp <= 0) { enemy.stopped += 1; rec?.fate(u, 'died', at, 0, 0); continue; }
    if (u.pos < 1) { left.push(u); continue; }
    if (enemy.shieldLane === u.lane && at < enemy.shieldUntil) { enemy.stopped += 1; rec?.fate(u, 'blocked', at, u.hp, 0); continue; }
    const before = enemy.hp;
    enemy.hp = Math.max(0, enemy.hp - p.units[u.kind].damage);
    rec?.fate(u, 'arrived', at, u.hp, before - enemy.hp);
    // (the engine also writes events; nothing here reads them)
  }
  f.units = left;
}
/** `advance` with the copy of step (same loop, same stops). */
function advanceCopy(field: Field, now: number, p: LaneParams, rec: Rec | null, recordAfter = -Infinity): Field {
  const f = wholeField(field, p);
  f.units = f.units.map((u) => ({ ...u }));
  f.sides = f.sides.map((s) => ({ ...s, towers: [...s.towers], sendAt: [...s.sendAt] })) as [Field['sides'][0], Field['sides'][1]];
  for (let turns = 0; turns < 6000 && f.asOf + p.stepMs <= now; turns++) {
    if (f.sides[0].hp <= 0 || f.sides[1].hp <= 0) break;
    f.asOf += p.stepMs;
    if (f.units.length) stepCopy(f, p.stepMs, f.asOf, p, f.asOf > recordAfter ? rec : null);
  }
  return f;
}
/** Proof the copy matches the engine: run both on a field with a bit of everything. */
export function selfCheck(): string {
  const p = DEFAULTS.rules;
  let f = newField(0, p);
  for (const [s, k] of [[0, 'tank'], [0, 'mouse'], [1, 'soldier'], [1, 'tank'], [0, 'soldier']] as const) { f = send(f, s, 0, k, 0, p, 1.5).field!; f = send(f, s, 1, k, 0, p, 1.5).field!; }
  f = build(f, 1, 0, 0, 'snow', 0, p).field!; f = build(f, 1, 0, 1, 'cannon', 0, p).field!; f = build(f, 0, 1, 0, 'snow', 0, p).field!; f = build(f, 0, 1, 1, 'frost', 0, p).field!;
  let bad = 0;
  for (let t = 1000; t <= 90_000; t += 1000) {
    const a = advance(f, t, p), b = advanceCopy(f, t, p, null);
    const key = (x: Field) => JSON.stringify([x.units.map((u) => [u.id, u.pos.toFixed(9), u.hp.toFixed(9)]), x.sides.map((s) => [s.hp, s.stopped])]);
    if (key(a) !== key(b)) bad++;
  }
  return bad ? `MISMATCH in ${bad} of 90 checks` : 'copy of step matches advance() in 90 of 90 checks';
}

const newRound = (round: number, side: number): RoundRec => ({ round, side, toys: {}, towers: {}, zap: { n: 0, e: 0 }, shield: { n: 0, e: 0 }, combo: { n: 0, e: 0 }, zapAt: {}, stood: [] });

class Tracker {
  toys = new Map<string, Toy>();
  hpNow = new Map<string, number>();
  recs = new Map<string, RoundRec>();
  builds: Built[] = [];
  seenRounds = new Set<number>();
  t = -Infinity;           // the last step already recorded
  sentCards = 0; sentUnits = 0;
  rec = (round: number, side: number) => { const k = `${round}|${side}`; let r = this.recs.get(k); if (!r) { r = newRound(round, side); this.recs.set(k, r); } return r; };

  private recorder: Rec = {
    dmg: (u, amt, src) => { const t = this.toys.get(u.id); if (t) t.lost[src] += amt; },
    fate: (u, f, at, hpLeft, wdmg) => { const t = this.toys.get(u.id); if (!t) return; t.fate = f; t.hpLeft = hpLeft; t.wdmg = wdmg; t.diedAt = at; this.hpNow.delete(u.id); },
  };

  /** Bring the tracker up to time `t` on the stored state (call before anything changes the game at time `t`). */
  observe(s: TowerState, t: number) {
    if (s.phase !== 'march' || s.stage === 'done') return;
    const p = s.cfg.rules, f0 = wholeField(s.field, p);
    if (!this.seenRounds.has(s.round)) {
      this.seenRounds.add(s.round);
      for (const side of [0, 1]) this.rec(s.round, side).stood = Array.from({ length: p.lanes }, (_, l) => f0.sides[side].towers.filter((x) => x.lane === l).sort((a, b) => a.slot - b.slot).map((x) => `${x.kind}${x.level || 1}`));
    }
    for (const u of f0.units) if (!this.toys.has(u.id)) {
      const en = f0.sides[1 - u.side].towers.filter((x) => x.lane === u.lane && p.towers[x.kind].dps > 0);
      this.toys.set(u.id, { id: u.id, kind: u.kind, side: u.side, lane: u.lane, round: s.round, max: u.max || p.units[u.kind].hp, fate: 'alive', hpLeft: u.hp, wdmg: 0, lost: zeroLost(), laneTowers: en.length, lanePower: en.reduce((n, x) => n + powerOf(x, p), 0) });
      this.hpNow.set(u.id, u.hp);
    }
    const until = Math.min(t, s.phaseEndsAt);
    const f = advanceCopy(s.field, until, p, this.recorder, this.t);
    this.t = Math.max(this.t, f.asOf);
    for (const u of f.units) { const tt = this.toys.get(u.id); if (tt) { this.hpNow.set(u.id, u.hp); tt.hpLeft = u.hp; } }
  }
  /** After a zap / avalanche went through: whatever it hurt or took off the field. */
  afterStrike(s: TowerState, kind: 'zap' | 'combo') {
    const f = wholeField(s.field, s.cfg.rules), now = new Map(f.units.map((u) => [u.id, u]));
    let hit: Toy | null = null;
    for (const [id, was] of [...this.hpNow]) {
      const tt = this.toys.get(id)!, u = now.get(id);
      const after = u ? u.hp : 0;
      if (after < was - 1e-9) {
        tt.lost[kind] += Math.min(was, was - after);
        if (!u) { tt.fate = 'died'; tt.hpLeft = 0; this.hpNow.delete(id); } else { this.hpNow.set(id, u.hp); tt.hpLeft = u.hp; }
        hit = hit && hit.max >= tt.max ? hit : tt;
      }
    }
    return hit;
  }
  finish() { /* units still walking keep fate 'alive' */ }
}

const st = (g: Game) => arenaOf(g)!.state as TowerState;

export function battleToys(teams: [Hands[], Hands[]], seed: number, config: Record<string, unknown> = {}): Run {
  const r: Rng = makeRng(seed);
  const n = teams[0].length + teams[1].length;
  let g = table(n);
  g.currentTurn = { phase: 'duel', challengerId: 'p1', defenderId: 'p2', pot: 2 };
  const ids = Object.keys(g.players!), rest = ids.slice(2);
  const a = ['p1', ...rest.slice(0, teams[0].length - 1)], b = ['p2', ...rest.slice(teams[0].length - 1)];
  const deal = { ...assignTeams(['p1', 'p2'], ids, makeRng(1)), teams: [{ teamId: 'A', captainId: 'p1', memberIds: a }, { teamId: 'B', captainId: 'p2', memberIds: b }] };
  const hands: Record<string, Hands> = {};
  a.forEach((id, i) => { hands[id] = teams[0][i]; });
  b.forEach((id, i) => { hands[id] = teams[1][i]; });
  const sideOf = (id: string) => (a.includes(id) ? 0 : 1);
  const tx = new Tx(g);
  const started = startArena(tx, 'elf_tower_wars', { mode: 'captain_teams', participants: ids, duelists: ['p1', 'p2'], config: { teams: deal, ...config } }, { now: NOW, rng: r });
  if (started.error) throw new Error(started.error);
  g = apply(g, tx.plan());
  const ctx = (now: number) => ({ now, rng: r });
  const mctx = (now: number) => ({ ...ctx(now), instanceId: 'x', mode: 'captain_teams' as const, participants: ids, duelists: ['p1', 'p2'] as [string, string], connected: () => true });
  const T = new Tracker();
  const pressAt: Record<string, number> = {};
  let now = NOW;
  for (; now < NOW + 900_000 && !arenaOf(g)!.result; now += 100) {
    for (let i = 0; i < 50 && !arenaOf(g)!.result; i++) {
      const d = [...arenaOf(g)!.deadlines].sort((x, y) => x.at - y.at)[0];
      if (!d || d.at > now) break;
      T.observe(st(g), d.at);
      g = apply(g, arenaDeadline(g, d.id, ctx(d.at)));
    }
    if (arenaOf(g)!.result) break;
    for (const id of ids) {
      const os: TowerAction[] = handOffers(mctx(now), st(g), id, hands[id].lean);
      if (!os.length) { delete pressAt[id]; continue; }
      if (pressAt[id] == null) { pressAt[id] = now + hands[id].react * (0.5 + r()); continue; }
      if (now < pressAt[id]) continue;
      delete pressAt[id];
      const act = os[Math.floor(r() * os.length)];
      T.observe(st(g), now);
      const before = st(g), round = before.round, side = sideOf(id), p = before.cfg.rules;
      const plan = arenaAct(g, id, { action: act }, ctx(now));
      if (plan.error) continue;
      g = apply(g, plan);
      const rr = T.rec(round, side), cost = act.kind === 'build' ? p.towers[act.tower].cost : act.kind === 'send' ? p.units[act.unit].cost : act.kind === 'zap' ? p.zapCost : act.kind === 'shield' ? p.shieldCost : act.kind === 'combo' ? p.comboCost : 0;
      const bump = (m: Record<string, Spend>, k: string) => { (m[k] ||= { n: 0, e: 0 }).n += 1; m[k].e += cost; };
      if (act.kind === 'send') { bump(rr.toys, act.unit); T.sentCards += 1; T.sentUnits += Math.max(1, p.units[act.unit].pack || 1); }
      else if (act.kind === 'build') { bump(rr.towers, act.tower); T.builds.push({ round, side, kind: act.tower, cost }); }
      else if (act.kind === 'shield') { rr.shield.n += 1; rr.shield.e += cost; }
      else if (act.kind === 'combo') { rr.combo.n += 1; rr.combo.e += cost; T.afterStrike(st(g), 'combo'); }
      else if (act.kind === 'zap') { rr.zap.n += 1; rr.zap.e += cost; const hit = T.afterStrike(st(g), 'zap'); if (hit) rr.zapAt[hit.kind] = (rr.zapAt[hit.kind] || 0) + 1; }
    }
  }
  const res = arenaOf(g)!.result, f = st(g).field;
  T.finish();
  return {
    winner: res?.status === 'resolved' ? (res.duel?.winningDuelistId === 'p1' ? 'A' : 'B') : null, reason: res?.reason || 'never ended', ms: now - NOW, fell: /fell/.test(res?.reason || ''), rounds: st(g).round,
    health: [f.sides[0].hp, f.sides[1].hp], toys: [...T.toys.values()], recs: [...T.recs.values()], builds: T.builds, sentCards: T.sentCards, sentUnits: T.sentUnits,
  };
}

// ---------------------------------------------------------------- aggregation

export const KINDS = ['soldier', 'mouse', 'tank'];
const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);
const pc = (x: number, d = 0) => `${(x * 100).toFixed(d)}%`;
const f1 = (x: number, d = 1) => (Number.isFinite(x) ? x.toFixed(d) : '-');
const table2 = (head: string[], rows: (string | number)[][]) => [`| ${head.join(' | ')} |`, `|${head.map(() => '---').join('|')}|`, ...rows.map((r) => `| ${r.join(' | ')} |`)].join('\n');

export interface Agg { runs: Run[]; label: string; filter?: (t: Toy, run: Run) => boolean }
const toysOf = (runs: Run[], f?: (t: Toy, run: Run) => boolean) => runs.flatMap((r) => r.toys.filter((t) => !f || f(t, r)));

/** Per round: toys per kind sent / arrived. Cell: share of all sent that arrived / share of those that were settled (a toy still walking when the battle ended is not settled). */
export function arrivalTable(runs: Run[], f?: (t: Toy) => boolean, rounds = 8): { md: string; cells: Record<string, { n: number; arr: number }> } {
  const ts = toysOf(runs, f), cells: Record<string, { n: number; arr: number }> = {};
  const rows: string[][] = [];
  for (const k of KINDS) {
    const row = [k];
    for (let r = 1; r <= rounds; r++) {
      const x = ts.filter((t) => t.kind === k && t.round === r), arr = x.filter((t) => t.fate === 'arrived').length, res = x.filter((t) => t.fate !== 'alive').length;
      cells[`${k}|${r}`] = { n: x.length, arr };
      row.push(x.length >= 10 ? `${pc(arr / x.length)} / ${pc(arr / Math.max(1, res))} (${x.length})` : x.length ? `${pc(arr / x.length)}* (${x.length})` : '-');
    }
    const x = ts.filter((t) => t.kind === k), arr = x.filter((t) => t.fate === 'arrived').length;
    cells[`${k}|all`] = { n: x.length, arr };
    row.push(`${pc(arr / Math.max(1, x.length))} / ${pc(arr / Math.max(1, x.filter((t) => t.fate !== 'alive').length))} (${x.length})`);
    rows.push(row);
  }
  return { md: table2(['kind', ...Array.from({ length: rounds }, (_, i) => `r${i + 1}`), 'all'], rows), cells };
}

/** Per kind: how toys end (shares), and health of the arrivals. */
export function fateTable(runs: Run[], f?: (t: Toy) => boolean): string {
  const ts = toysOf(runs, f);
  return table2(['kind', 'sent', 'arrived', 'blocked by shield', 'died', 'still walking at the end', 'health left of arrivals (share of max)', 'workshop damage per toy'], KINDS.map((k) => {
    const x = ts.filter((t) => t.kind === k), c = (fa: Fate) => x.filter((t) => t.fate === fa);
    const arr = c('arrived');
    return [k, x.length, pc(arr.length / Math.max(1, x.length)), pc(c('blocked').length / Math.max(1, x.length)), pc(c('died').length / Math.max(1, x.length)), pc(c('alive').length / Math.max(1, x.length)), arr.length ? pc(sum(arr.map((t) => t.hpLeft / t.max)) / arr.length) : '-', f1(sum(x.map((t) => t.wdmg)) / Math.max(1, x.length), 2)];
  }));
}

/** What takes each kind's health, by source. */
export function sourceTable(runs: Run[], f?: (t: Toy) => boolean, byRound?: [number, number]): string {
  const ts = toysOf(runs, f).filter((t) => !byRound || (t.round >= byRound[0] && t.round <= byRound[1]));
  return table2(['kind', 'health lost (all)', ...SRCS.map((s) => `${s}`), 'avg health lost per toy / its max'], KINDS.map((k) => {
    const x = ts.filter((t) => t.kind === k), tot = sum(x.map((t) => sum(SRCS.map((s) => t.lost[s])))) || 1;
    return [k, f1(tot, 0), ...SRCS.map((s) => pc(sum(x.map((t) => t.lost[s])) / tot)), `${f1(tot / Math.max(1, x.length), 1)} / ${f1(sum(x.map((t) => t.max)) / Math.max(1, x.length), 1)}`];
  }));
}

/** Workshop damage per energy and the defender's cost per toy stopped, per kind and round. */
export function valueTable(runs: Run[], rounds = 8, tag?: (side: number, run: Run) => boolean): { md: string; ratio: Record<string, number>; dpe: Record<string, number> } {
  const dmg: Record<string, number> = {}, en: Record<string, number> = {}, defE: Record<string, number> = {}, stopped: Record<string, number> = {}, cnt: Record<string, number> = {};
  const add = (m: Record<string, number>, k: string, v: number) => { m[k] = (m[k] || 0) + v; };
  for (const run of runs) {
    const R = Math.max(run.rounds, 1);
    // the defender's energy for each round: tower rent (a build's cost spread over the rounds it stood) plus reactions
    const rent: Record<string, number> = {};
    for (const b of run.builds) for (let j = b.round; j <= R; j++) add(rent, `${j}|${b.side}`, b.cost / (R - b.round + 1));
    for (let side = 0; side < 2; side++) {
      if (tag && !tag(side, run)) continue;
      for (const rec of run.recs.filter((x) => x.side === side)) for (const [k, v] of Object.entries(rec.toys)) add(en, `${k}|${rec.round}`, v.e);
    }
    for (const t of run.toys) {
      if (tag && !tag(t.side, run)) continue;
      add(dmg, `${t.kind}|${t.round}`, t.wdmg); add(cnt, `${t.kind}|${t.round}`, 1);
      if (t.fate === 'died' || t.fate === 'blocked') add(stopped, `${t.kind}|${t.round}`, 1);
    }
    // defender's energy by round j, split over the toys sent in round j (enemy side) by the health they lost to towers (rent) / zap / combo / blocked (shield)
    for (let dside = 0; dside < 2; dside++) {
      if (tag && !tag(1 - dside, run)) continue;
      for (let j = 1; j <= R; j++) {
        const rec = run.recs.find((x) => x.round === j && x.side === dside);
        const ts = run.toys.filter((t) => t.round === j && t.side !== dside);
        const towerLost = (t: Toy) => t.lost.snow + t.lost.cannon;
        const share = (cost: number, w: (t: Toy) => number) => { const tot = sum(ts.map(w)); if (tot > 0 && cost > 0) for (const t of ts) add(defE, `${t.kind}|${j}`, (cost * w(t)) / tot); };
        share(rent[`${j}|${dside}`] || 0, towerLost);
        if (rec) { share(rec.zap.e, (t) => t.lost.zap); share(rec.combo.e, (t) => t.lost.combo); share(rec.shield.e, (t) => (t.fate === 'blocked' ? 1 : 0)); }
      }
    }
  }
  const dpe: Record<string, number> = {}, rows: string[][] = [], rows2: string[][] = [], ratio: Record<string, number> = {};
  for (const k of KINDS) {
    const row = [k], row2 = [k];
    for (let r = 1; r <= rounds; r++) { row.push(en[`${k}|${r}`] > 5 ? f1(dmg[`${k}|${r}`] / en[`${k}|${r}`], 3) : '-'); row2.push(stopped[`${k}|${r}`] >= 5 ? f1(defE[`${k}|${r}`] / stopped[`${k}|${r}`], 1) : '-'); }
    const E = sum(Array.from({ length: rounds }, (_, i) => en[`${k}|${i + 1}`] || 0)), D = sum(Array.from({ length: rounds }, (_, i) => dmg[`${k}|${i + 1}`] || 0));
    const S = sum(Array.from({ length: rounds }, (_, i) => stopped[`${k}|${i + 1}`] || 0)), DE = sum(Array.from({ length: rounds }, (_, i) => defE[`${k}|${i + 1}`] || 0));
    dpe[k] = D / Math.max(1, E);
    // dpe averaged over rounds 1..rounds (the plain average of the per-round values with enough toys)
    const per = Array.from({ length: rounds }, (_, i) => (en[`${k}|${i + 1}`] > 5 ? dmg[`${k}|${i + 1}`] / en[`${k}|${i + 1}`] : NaN)).filter(Number.isFinite);
    ratio[k] = per.length ? sum(per) / per.length : NaN;
    row.push(f1(dpe[k], 3)); row2.push(f1(DE / Math.max(1, S), 1));
    rows.push(row); rows2.push(row2);
  }
  const head = ['kind', ...Array.from({ length: rounds }, (_, i) => `r${i + 1}`), 'all'];
  const md = `Workshop damage per energy spent on the toy (attacker's view):\n\n${table2(head, rows)}\n\nDefender's energy per toy stopped (towers amortised over the rounds they stood + reactions, split over the toys that took the damage; '-' under 5 stopped):\n\n${table2(head, rows2)}`;
  return { md, ratio, dpe };
}

/** What the hands buy: per round, average energy per side on each thing, as shares. */
export function buyTable(runs: Run[], rounds = 8): string {
  const rows: (string | number)[][] = [];
  for (let r = 1; r <= rounds; r++) {
    const recs = runs.flatMap((x) => x.recs.filter((y) => y.round === r)), nSides = Math.max(1, new Set(runs.flatMap((x) => (x.rounds >= r ? [x] : []))).size * 2);
    if (!recs.length) continue;
    const E = (f: (x: RoundRec) => number) => sum(recs.map(f)) / nSides;
    const toy = (k: string) => E((x) => x.toys[k]?.e || 0), tw = (k: string) => E((x) => x.towers[k]?.e || 0);
    const stood = recs.map((x) => x.stood);
    const lanes = sum(stood.map((s) => s.filter((l) => l.length > 0).length)) / nSides;
    const two = sum(stood.map((s) => s.filter((l) => l.length >= 2).length)) / nSides;
    const lv = sum(stood.map((s) => sum(s.flat().map((x) => Number(x.slice(-1)))))) / nSides;
    rows.push([r, f1(toy('soldier')), f1(toy('mouse')), f1(toy('tank')), f1(tw('snow')), f1(tw('cannon')), f1(E((x) => x.zap.e)), f1(E((x) => x.shield.e)), f1(E((x) => x.combo.e)), f1(E((x) => x.zap.n), 2), f1(lanes, 2), f1(two, 2), f1(lv, 1), Math.round(nSides / 2)]);
  }
  return table2(['round', 'E soldiers', 'E mice', 'E tanks', 'E snow', 'E cannon', 'E snowballs', 'E shield', 'E avalanche', 'snowballs thrown', 'lanes with a tower', 'lanes with 2 towers', 'tower levels total', 'battles reaching it'], rows);
}

/** Tank arrival by how much defence stood on its lane. */
export function coverTable(runs: Run[], kind = 'tank', f?: (t: Toy) => boolean): string {
  const ts = toysOf(runs, f).filter((t) => t.kind === kind);
  const bucket = (t: Toy) => (t.laneTowers === 0 ? '0 towers' : t.laneTowers === 1 ? '1 tower' : '2 towers');
  const rows = ['0 towers', '1 tower', '2 towers'].map((b) => { const x = ts.filter((t) => bucket(t) === b), arr = x.filter((t) => t.fate === 'arrived').length; return [b, x.length, x.length ? pc(arr / x.length) : '-', x.length ? f1(sum(x.map((t) => t.lanePower)) / x.length, 2) : '-']; });
  return table2(['defence on the lane the toy took', `${kind}s`, 'arrived', 'avg tower power (levels, 1+0.6/level)'], rows);
}

export function matchLine(label: string, runs: Run[]): string[] {
  const n = runs.length, secs = runs.map((o) => o.ms / 1000).sort((x, y) => x - y);
  return [label, String(n), pc(runs.filter((o) => o.winner === 'A').length / n), pc(runs.filter((o) => o.winner === 'B').length / n), pc(runs.filter((o) => !o.winner).length / n), pc(runs.filter((o) => o.fell).length / n), `${secs[Math.floor(n / 2)].toFixed(0)} s`, f1(sum(runs.map((o) => o.rounds)) / n)];
}
export const MATCH_HEAD = ['matchup (A v B)', 'battles', 'A wins', 'B wins', 'host decides', 'a workshop fell', 'median length', 'avg rounds'];

// ---------------------------------------------------------------- controlled tests

export interface TowerSpec { kind: string; slot: number; level: number }
export interface Lone { stopped: boolean; arrived: number; units: number; hpLeft: number }
/** One toy (a pack for mice), with or without a two-soldier escort sent just before, alone on a lane against the given towers (side 1) and `zaps` snowballs thrown as soon as it is in reach. */
export function lone(kind: string, round: number, towersSpec: TowerSpec[], zaps: number, escort = false, cfg = DEFAULTS): Lone {
  const p = cfg.rules, tough = 1 + cfg.toughen * Math.max(0, round - 1);
  let f = newField(0, p);
  for (const t of towersSpec) for (let l = 0; l < t.level; l++) f = build(f, 1, 0, t.slot, t.kind, 0, p).field!;
  const order = escort ? ['soldier', 'soldier', kind] : [kind];
  let back = 0;
  const own = new Set<string>();
  for (const k of order) {
    const did = send(f, 0, 0, k, 0, p, tough).field!;
    const pack = Math.max(1, p.units[k].pack || 1);
    f = { ...did, units: did.units.map((u, i) => (i >= did.units.length - pack ? { ...u, pos: u.pos - back } : u)) };
    if (k === kind) for (const u of f.units.slice(-pack)) own.add(u.id);
    back += pack * PACK_GAP + PACK_GAP * 1.5;
  }
  let thrown = 0, arrived = 0, hpLeft = 0, units = own.size;
  const rec: Rec = { dmg: () => {}, fate: (u, fa, _at, hp) => { if (own.has(u.id) && fa === 'arrived') { arrived += 1; hpLeft += hp; } } };
  for (let t = 100; t <= 150_000; t += 100) {
    // a snowball is thrown in the step it first can be (the team throws one every `zapMs`)
    f = advanceCopy(f, t, p, rec);
    const aim = zapTarget(f, 1, 0, p);
    if (thrown < zaps && t >= f.sides[1].zapAt && aim && own.has(aim.id)) { const d = zap(f, 1, 0, t, p); if (d.field) { f = d.field; thrown += 1; } }
    if (!f.units.length || f.sides[1].hp <= 0) break;
  }
  return { stopped: arrived === 0, arrived, units, hpLeft: arrived ? hpLeft / arrived : 0 };
}

export const DEFENCES: { name: string; towers: TowerSpec[] }[] = [
  { name: 'none', towers: [] },
  { name: 'snow L1 (near)', towers: [{ kind: 'snow', slot: 0, level: 1 }] },
  { name: 'snow L2 (near)', towers: [{ kind: 'snow', slot: 0, level: 2 }] },
  { name: 'snow L3 (near)', towers: [{ kind: 'snow', slot: 0, level: 3 }] },
  { name: '2 snow L1', towers: [{ kind: 'snow', slot: 0, level: 1 }, { kind: 'snow', slot: 1, level: 1 }] },
  { name: '2 snow L2', towers: [{ kind: 'snow', slot: 0, level: 2 }, { kind: 'snow', slot: 1, level: 2 }] },
  { name: '2 snow L3', towers: [{ kind: 'snow', slot: 0, level: 3 }, { kind: 'snow', slot: 1, level: 3 }] },
  { name: 'cannon L1 (far)', towers: [{ kind: 'cannon', slot: 1, level: 1 }] },
  { name: 'cannon L2 (far)', towers: [{ kind: 'cannon', slot: 1, level: 2 }] },
  { name: '2 cannon L1', towers: [{ kind: 'cannon', slot: 0, level: 1 }, { kind: 'cannon', slot: 1, level: 1 }] },
  { name: '2 cannon L2', towers: [{ kind: 'cannon', slot: 0, level: 2 }, { kind: 'cannon', slot: 1, level: 2 }] },
  { name: 'frost + snow L1', towers: [{ kind: 'frost', slot: 1, level: 1 }, { kind: 'snow', slot: 0, level: 1 }] },
  { name: 'bots: snow L1 near + cannon L1 far', towers: [{ kind: 'snow', slot: 0, level: 1 }, { kind: 'cannon', slot: 1, level: 1 }] },
];
export const energyOfDefence = (d: TowerSpec[], p = DEFAULTS.rules) => sum(d.map((t) => p.towers[t.kind].cost * t.level));

export function controlledTables(kinds = KINDS, rounds = [1, 2, 3, 4, 5, 6, 7, 8], zapList = [0, 1, 2, 3, 4], cfg = DEFAULTS): string {
  const out: string[] = [];
  for (const escort of [false, true]) for (const kind of escort ? ['tank'] : kinds) {
    out.push(`#### ${kind}${kind === 'mouse' ? ' (a pack of 3)' : ''}${escort ? ' with two soldiers sent just before' : ' alone'}: cell = ${kind === 'mouse' ? 'units that arrive / 3 (avg health left)' : 'STOP, or arrives with N health (of max)'}`, '');
    const rows: string[][] = [];
    for (const d of DEFENCES) for (const z of zapList) {
      const row = [`${d.name}${z ? ` + ${z} snowball${z > 1 ? 's' : ''}` : ''}`, String(energyOfDefence(d.towers, cfg.rules) + z * cfg.rules.zapCost)];
      for (const r of rounds) {
        const x = lone(kind, r, d.towers, z, escort, cfg), max = Math.round(cfg.rules.units[kind].hp * (1 + cfg.toughen * (r - 1)));
        row.push(kind === 'mouse' ? `${x.arrived}/${x.units}${x.arrived ? ` (${f1(x.hpLeft, 1)})` : ''}` : x.stopped ? 'STOP' : `${f1(x.hpLeft, 0)}/${max}`);
      }
      rows.push(row);
    }
    out.push(table2(['defence', 'energy', ...rounds.map((r) => `r${r}`)], rows), '');
  }
  return out.join('\n');
}

// ---------------------------------------------------------------- config helper for the sweep

export interface Tweak {
  tank?: Partial<{ cost: number; hp: number; speed: number; damage: number }>; soldier?: Partial<{ cost: number; hp: number; speed: number; damage: number }>; mouse?: Partial<{ cost: number; hp: number; speed: number; damage: number }>;
  snowDps?: number; cannonDps?: number; snowRange?: number; cannonRange?: number; cannonSplash?: number; snowCost?: number; cannonCost?: number;
  toughen?: number; incomeStep?: number; income?: number; baseHp?: number; guard?: number; guardReach?: number; zapShare?: number; comboShare?: number; zap?: number; combo?: number; levelUp?: number; zapCost?: number;
}
export function configOf(w: Tweak): Record<string, unknown> {
  const R = DEFAULTS.rules, units = { ...R.units }, towers = { ...R.towers };
  for (const k of ['tank', 'soldier', 'mouse'] as const) if (w[k]) units[k] = { ...units[k], ...w[k] };
  if (w.snowDps != null || w.snowRange != null || w.snowCost != null) towers.snow = { ...towers.snow, ...(w.snowDps != null ? { dps: w.snowDps } : {}), ...(w.snowRange != null ? { range: w.snowRange } : {}), ...(w.snowCost != null ? { cost: w.snowCost } : {}) };
  if (w.cannonDps != null || w.cannonRange != null || w.cannonSplash != null || w.cannonCost != null) towers.cannon = { ...towers.cannon, ...(w.cannonDps != null ? { dps: w.cannonDps } : {}), ...(w.cannonRange != null ? { range: w.cannonRange } : {}), ...(w.cannonSplash != null ? { splash: w.cannonSplash } : {}), ...(w.cannonCost != null ? { cost: w.cannonCost } : {}) };
  const rules: Record<string, unknown> = { units, towers };
  for (const k of ['baseHp', 'guard', 'guardReach', 'zapShare', 'comboShare', 'zap', 'combo', 'levelUp', 'zapCost'] as const) if (w[k] != null) rules[k] = w[k];
  return { ...(w.toughen != null ? { toughen: w.toughen } : {}), ...(w.incomeStep != null ? { incomeStep: w.incomeStep } : {}), ...(w.income != null ? { income: w.income } : {}), rules };
}
export const asCfg = (c: Record<string, unknown>) => ({ ...DEFAULTS, ...c, rules: { ...DEFAULTS.rules, ...((c.rules as object) || {}) } }) as typeof DEFAULTS;
export { toughAt, DEFAULT_LANES };

// ---------------------------------------------------------------- one line per setting, for the sweep

export interface Summary {
  tank25: number; tank25sent: number; tankBy: number[]; dpe: Record<string, number>; dpeRatio: number; dpeRatioMixedOnly: number;
  matches: Record<string, { aWins: number; fell: number; medianS: number; rounds: number }>;
  arrAll: Record<string, number>;
}
export function summarise(byMatch: Record<string, Run[]>): Summary {
  const mixed = byMatch.mixed || Object.values(byMatch)[0];
  const arr = (runs: Run[], k: string, r1: number, r2: number, resolved: boolean) => {
    const ts = runs.flatMap((r) => r.toys.filter((t) => t.kind === k && t.round >= r1 && t.round <= r2 && (!resolved || t.fate !== 'alive')));
    return ts.filter((t) => t.fate === 'arrived').length / Math.max(1, ts.length);
  };
  const dpeOf = (runs: Run[]) => {
    const dpe: Record<string, number> = {};
    for (const k of KINDS) { let d = 0, e = 0; for (const r of runs) { d += sum(r.toys.filter((t) => t.kind === k).map((t) => t.wdmg)); for (const x of r.recs) e += x.toys[k]?.e || 0; } dpe[k] = d / Math.max(1, e); }
    return dpe;
  };
  const all = Object.values(byMatch).flat(), dpe = dpeOf(all), dm = dpeOf(mixed);
  const ratio = (d: Record<string, number>) => Math.max(...KINDS.map((k) => d[k])) / Math.max(1e-9, Math.min(...KINDS.map((k) => d[k])));
  const matches: Summary['matches'] = {};
  for (const [k, runs] of Object.entries(byMatch)) { const secs = runs.map((o) => o.ms / 1000).sort((x, y) => x - y); matches[k] = { aWins: runs.filter((o) => o.winner === 'A').length / runs.length, fell: runs.filter((o) => o.fell).length / runs.length, medianS: secs[Math.floor(runs.length / 2)], rounds: sum(runs.map((o) => o.rounds)) / runs.length }; }
  return { tank25: arr(mixed, 'tank', 2, 5, true), tank25sent: arr(mixed, 'tank', 2, 5, false), tankBy: [1, 2, 3, 4, 5, 6, 7, 8].map((r) => arr(mixed, 'tank', r, r, true)), dpe: dm, dpeRatio: ratio(dpe), dpeRatioMixedOnly: ratio(dm), matches, arrAll: Object.fromEntries(KINDS.map((k) => [k, arr(mixed, k, 1, 8, true)])) };
}
