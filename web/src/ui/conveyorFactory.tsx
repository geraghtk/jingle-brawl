// The Great Gift Conveyor's factory floor, as the TV draws one team's line: a workshop wall strung
// with lights, a machine over each station (its sign, who works it, a lamp that says a toy is waiting,
// a tool that comes down when a piece goes on), the belt with its rollers, the toys riding out of the
// hopper and into the checker at the far end; and beside it the sleigh filling up and the reject bin.
// Like the belt itself (ui/conveyorBelt.tsx) it decides nothing: a toy is drawn where it is NOW from
// the view; the sparks, stamps and "+1"s are read off what changed between two views (so are a toy's
// little squash as a piece snaps on, its shake when a wrong one does, the raccoon turning up and being
// shooed off, the toy that tumbles into the bin and the creature that tumbles out of its own chute).
import { useEffect, useRef, useState } from 'react';
import type { MutableRefObject } from 'react';
import { posAt, zoneOf } from '../core/minigames/engines/belt';
import type { ConveyorCreatureView, ConveyorTeamView, ConveyorToyView, ConveyorView } from '../core/minigames/conveyor/view';
import { Avatar } from './avatar';
import { paradeTurn } from '../core/minigames/conveyor/view';
import { stationName, TEAM_COLORS } from './conveyor';
import { CreatureFigure, Toy, ToyTag } from './conveyorBelt';

const NONE = -1;
const INK = '#1d2a3a';
export interface Worker { name: string; avatar?: string | null }

/** `k`: the station it happened at; `toy`: the toy it happened to; `ghost` and `p`: something that has
    left the belt (a shooed raccoon) and where it was. */
type Fx = { id: number; kind: 'good' | 'bad' | 'delivered' | 'rejected' | 'stolen' | 'faster' | 'raccoon' | 'shooed'; k?: number; toy?: string; ghost?: ConveyorToyView; p?: number };
const FX_MS = 1100;
/** A creature's name stays up this long as it tumbles out of its chute. */
export const CREATURE_MS = 2600;

/** Do something FX_MS (or `ms`) from now, whatever else happens meanwhile (only leaving the screen calls it off).
    (An effect that cleared its own timer when the next change came left its sparks and notes up for good.) */
function useAfter(): (fn: () => void, ms?: number) => void {
  const timers = useRef(new Set<ReturnType<typeof setTimeout>>());
  useEffect(() => { const all = timers.current; return () => { for (const t of all) clearTimeout(t); all.clear(); }; }, []);
  return (fn, ms = FX_MS) => { const t = setTimeout(() => { timers.current.delete(t); fn(); }, ms); timers.current.add(t); };
}

/** What changed on a line between two views: pieces fitted (right or wrong, on which toy, at which
    station), a raccoon that has turned up, one that was shooed off (it is gone and it took nothing). */
export function lineChanges(was: { toys: ConveyorToyView[]; stolen: number }, team: Pick<ConveyorTeamView, 'toys' | 'stolen'>): Omit<Fx, 'id'>[] {
  const before = new Map(was.toys.map((t) => [t.id, t])), now = new Set(team.toys.map((t) => t.id));
  const out: Omit<Fx, 'id'>[] = [];
  for (const t of team.toys) {
    const b = before.get(t.id);
    if (!b) { if (t.stowaway) out.push({ kind: 'raccoon', toy: t.id }); continue; }
    t.fitted.forEach((f, k) => { if (f !== NONE && (b.fitted[k] ?? NONE) === NONE) out.push({ kind: f === t.want[k] ? 'good' : 'bad', k, toy: t.id }); });
  }
  if (team.stolen === was.stolen) for (const b of was.toys) if (b.stowaway && !now.has(b.id)) out.push({ kind: 'shooed', toy: b.id, ghost: b });
  return out;
}

/** What just happened on this line, from one view to the next (for about a second each). `where`: how
    far along each toy was when it was last drawn. */
function useLineFx(team: ConveyorTeamView, where: MutableRefObject<Map<string, number>>): { fx: Fx[]; stamps: number[] } {
  const [fx, setFx] = useState<Fx[]>([]);
  const [stamps, setStamps] = useState<number[]>([]);
  const seen = useRef<{ toys: ConveyorToyView[]; d: number; r: number; s: number; l: number } | null>(null);
  const n = useRef(0);
  const after = useAfter();
  const sig = `${team.delivered}.${team.rejected}.${team.stolen}.${team.level}|${team.toys.map((t) => `${t.id}:${t.fitted.join('')}`).join(',')}`;
  useEffect(() => {
    const was = seen.current;
    seen.current = { toys: team.toys, d: team.delivered, r: team.rejected, s: team.stolen, l: team.level };
    if (!was) return;
    const add: Fx[] = lineChanges({ toys: was.toys, stolen: was.s }, team).map((c) => ({ ...c, id: ++n.current, ...(c.ghost ? { p: where.current.get(c.ghost.id) } : {}) }));
    for (const id of [...where.current.keys()]) if (!team.toys.some((t) => t.id === id)) where.current.delete(id);
    if (team.delivered > was.d) add.push({ id: ++n.current, kind: 'delivered' });
    if (team.rejected > was.r) add.push({ id: ++n.current, kind: 'rejected' });
    if (team.stolen > was.s) add.push({ id: ++n.current, kind: 'stolen' });
    if (team.level > was.l) add.push({ id: ++n.current, kind: 'faster' });
    if (!add.length) return;
    setFx((cur) => [...cur, ...add]);
    setStamps((cur) => { const next = [...cur]; for (const a of add) if (a.k != null) next[a.k] = (next[a.k] || 0) + 1; return next; });
    const ids = new Set(add.map((a) => a.id));
    after(() => setFx((cur) => cur.filter((x) => !ids.has(x.id))));
  }, [sig]); // eslint-disable-line react-hooks/exhaustive-deps
  return { fx, stamps };
}

/** The tool that hangs over a station (by station: a press, a riveter, a gripper, a crane hook). */
function Tool({ k }: { k: number }) {
  return <img className={`cvf-tool t${k}`} src={`/art/conveyor/tool-${k % 4}.webp`} alt="" draggable={false} />;
}

/** One team's line. `who(id)`: the name and picture of a worker. */
export function FactoryLine({ v, team, now, who }: { v: ConveyorView; team: ConveyorTeamView; now: number; who: (id: string) => Worker }) {
  const pct = (p: number) => `${p * 100}%`;
  // the tread scrolls with the belt: how far it has run, in belt widths
  const run = (team.speed * Math.max(0, now - team.asOf)) / 1000 * 100;
  const here = team.toys.map((t) => ({ t, p: posAt(team, t.pos, now) }));
  const where = useRef(new Map<string, number>());
  for (const { t, p } of here) where.current.set(t.id, p);
  const { fx, stamps } = useLineFx(team, where);
  /** What has just been done to a toy: a piece snapped on (`snap`), a wrong one (`jolt`). */
  const done = (id: string) => { const x = fx.find((y) => y.toy === id && (y.kind === 'good' || y.kind === 'bad')); return x ? (x.kind === 'good' ? ' snap' : ' jolt') : ''; };
  // a raccoon still at the mouth of the hopper: the hopper sounds the alarm
  const sneaking = here.some(({ t, p }) => t.stowaway && p < 0.24);
  return (
    <div className={`cvf${fx.some((x) => x.kind === 'faster') ? ' faster' : ''}`} data-testid={`conveyor-belt-${team.teamId}`}>
      <div className="cvf-wall" aria-hidden />
      <div className="cvf-garland" aria-hidden>
        {Array.from({ length: 28 }, (_, i) => (
          <svg key={i} viewBox="0 0 60 26" className="cvf-garland-bit">
            <path d="M0,3 Q30,22 60,3" fill="none" stroke={INK} strokeWidth="2" />
            {[[12, 9.5], [30, 12.5], [48, 9.5]].map(([x, y], j) => (
              <ellipse key={j} cx={x} cy={y + 5} rx="4.2" ry="5.6" fill={['#e23b3b', '#f2b705', '#1fa36b', '#38b6e6'][(i * 3 + j) % 4]} stroke={INK} strokeWidth="1.6" className={`cvf-bulb b${(i + j) % 3}`} />
            ))}
          </svg>
        ))}
      </div>
      <div className="cvf-floor" aria-hidden />
      <div className="cvf-gantry" aria-hidden />

      {v.zones.map((z, k) => {
        const waiting = here.some(({ t, p }) => zoneOf(v.zones, p) === k && (t.stowaway || (t.fitted[k] ?? NONE) === NONE));
        const alarm = here.some(({ t, p }) => t.stowaway && zoneOf(v.zones, p) === k);
        const crew = team.crew[k] || [];
        const burst = fx.filter((x) => x.k === k);
        return (
          <div key={k} className={`cvf-station${waiting ? ' waiting' : ''}${alarm ? ' alarm' : ''}`} style={{ left: pct(z.from), width: pct(z.to - z.from) }} data-testid={`conveyor-zone-${team.teamId}-${k}`}>
            {waiting && <i className="cvf-cone" aria-hidden />}
            <div className="cvf-head">
              <div className={`cvf-sign${burst.some((b) => b.kind === 'good') ? ' good' : ''}`}><i className="cvf-lamp" aria-hidden /><span>{stationName(k)}</span></div>
              <div className={`cvf-crew${crew.length > 2 ? ' crowd' : ''}`}>
                {crew.map((id) => { const w = who(id); return <span key={id} className="cvf-worker"><Avatar name={w.name} avatar={w.avatar} size={40} /><b>{w.name}</b></span>; })}
                {!crew.length && <span className="cvf-worker nobody"><b>nobody here</b></span>}
              </div>
              {/* the machine lights up as a piece goes on (red for a wrong one) */}
              {burst.map((b) => (b.kind === 'good' || b.kind === 'bad' ? <i key={b.id} className={`cvf-flash ${b.kind}`} aria-hidden /> : null))}
            </div>
            {/* the toy in reach of this station: a ring on the belt under it */}
            {waiting && <i className="cvf-reach" aria-hidden />}
            <div className="cvf-arm" key={stamps[k] || 0} data-stamped={stamps[k] ? '' : undefined} aria-hidden><Tool k={k} /></div>
            {burst.map((b) => (
              <span key={b.id} className={`cvf-burst ${b.kind}`} aria-hidden>
                {b.kind === 'good' ? Array.from({ length: 8 }, (_, i) => <i key={i} style={{ ['--a' as string]: `${i * 45}deg` }} />) : <b>✕</b>}
              </span>
            ))}
          </div>
        );
      })}

      <div className="cvf-belt" aria-hidden>
        <div className="cvf-tread" style={{ backgroundPositionX: `${run}cqw` }} />
        <div className="cvf-rail" />
        <div className="cvf-rollers" style={{ backgroundPositionX: `${run}cqw` }} />
      </div>
      <div className="cvf-legs" aria-hidden />

      {here.map(({ t, p }) => (p < -0.08 || p > 1.08 ? null : (
        <div key={t.id} className={`cvf-rider${t.stowaway ? ' stowaway' : ''}${t.boss ? ' boss' : ''}${done(t.id)}`} style={{ left: pct(p) }} data-testid={`conveyor-toy-${t.id}`}>
          <Toy toy={t} />
          {t.stowaway && <span className="cvf-alert" aria-hidden>!</span>}
        </div>
      )))}
      {/* a raccoon shooed off the belt: it jumps clear, from where it was */}
      {fx.map((x) => (x.kind === 'shooed' && x.ghost && x.p != null ? (
        <div key={x.id} className="cvf-shooed" style={{ left: pct(Math.max(0.13, x.p)) }} aria-hidden>
          <span className="cvf-rider stowaway"><Toy toy={x.ghost} /></span>
          <i /><i /><i />
          <b>Shoo!</b>
        </div>
      ) : null))}

      <div className={`cvf-hopper${sneaking ? ' alarm' : ''}`} aria-hidden>
        <img className="cvf-machine" src="/art/conveyor/hopper.webp" alt="" draggable={false} />
        <span className="cvf-plate">IN</span>
      </div>
      <div className={`cvf-checker${fx.some((x) => x.kind === 'delivered') ? ' ok' : ''}${fx.some((x) => x.kind === 'rejected' || x.kind === 'stolen') ? ' no' : ''}`} aria-hidden>
        <img className="cvf-machine" src="/art/conveyor/checker.webp" alt="" draggable={false} />
        <span className="cvf-eye" />
        <span className="cvf-plate">CHECK</span>
      </div>

      {/* each toy's tag, over the machines so it is never hidden, and held inside the line at either end */}
      {here.map(({ t, p }) => (t.stowaway || p < 0.05 || p > 0.985 ? null : (
        <div key={t.id} className={`cvf-tagger${t.boss ? ' boss' : ''}`} style={{ left: pct(Math.min(0.88, Math.max(0.12, p))) }}><ToyTag toy={t} /></div>
      )))}

      {fx.some((x) => x.kind === 'faster') && <div className="cvf-faster" role="status">Faster!</div>}
      {fx.filter((x) => x.kind === 'stolen').map((x) => <div key={x.id} className="cvf-note" role="status">The raccoon got one!</div>)}
      {fx.filter((x) => x.kind === 'raccoon').map((x) => <div key={x.id} className="cvf-note warn" aria-hidden>Raccoon on the belt!</div>)}
    </div>
  );
}

const GIFT_COLORS = ['#e23b3b', '#1fa36b', '#2f6fde', '#f2b705', '#ff7ab6', '#8a7bff'];
/** Where the first gifts of the pile sit in the sleigh (x, y of each box's bottom centre; then they just stack higher). */
const PILE: [number, number][] = [[38, 47], [62, 47], [86, 47], [106, 47], [50, 28], [74, 28], [97, 28], [62, 9], [86, 9], [74, -10]];

/** The sleigh at the end of a line, with a gift on it for every toy delivered. */
export function Sleigh({ count, quota, teamId, bump }: { count: number; quota: number; color?: string; teamId: string; bump: boolean }) {
  return (
    <div className={`cvf-sleigh${bump ? ' bump' : ''}${count >= quota ? ' full' : ''}`} data-testid={`conveyor-sleigh-${teamId}`}>
      <svg viewBox="0 -38 130 130" className="cvf-sleigh-art" aria-hidden>
        {PILE.slice(0, Math.min(count, PILE.length)).map(([x, y], i) => (
          <g key={i} className={bump && i === count - 1 ? 'cvf-gift new' : 'cvf-gift'}>
            <rect x={x - 12} y={y - 19} width="24" height="19" rx="3" fill={GIFT_COLORS[i % GIFT_COLORS.length]} stroke={INK} strokeWidth="2.5" />
            <path d={`M${x},${y - 19} L${x},${y} M${x - 12},${y - 10} L${x + 12},${y - 10}`} stroke="#fff" strokeWidth="3.5" />
            <path d={`M${x},${y - 19} q-6,-7 -8,-1 M${x},${y - 19} q6,-7 8,-1`} fill="none" stroke={INK} strokeWidth="2" strokeLinecap="round" />
          </g>
        ))}
        {/* the sleigh, in the team's colour, in front of its pile */}
        <image href={`/art/conveyor/sleigh-${teamId === 'B' ? 'b' : 'a'}.webp`} x="5" y="3" width="120" height="86.3" />
      </svg>
      <div className="cvf-tally"><b key={count}>{count}</b><span>of {quota}</span></div>
      {bump && <span className="cvf-plus" aria-hidden>+1</span>}
    </div>
  );
}

/** The creature parade, over both factories: the line-up, shown off one at a time (the room's clock says whose turn it
 *  is), each with its name and who built it. Nothing to press. Once it is over they all stand together. */
export function ParadePanel({ v, now, name }: { v: ConveyorView; now: number; name: (id: string) => string }) {
  const p = v.parade;
  if (!p) return null;
  const turn = v.stage === 'done' ? p.candidates.length : paradeTurn(p, now);
  return (
    <div className="cvp" data-testid="conveyor-parade">
      <div className="cvp-head mo-down">
        <h2>The creature parade!</h2>
        <p>{v.winner ? `Team ${v.winner} wins. Now, what else came off the line` : 'What came off the line'}</p>
      </div>
      <ol className="cvp-line" style={{ ['--n' as string]: p.candidates.length }}>
        {p.candidates.map((c, i) => (
          <li key={c.id} className={`cvp-card${i === turn ? ' on mo-pop' : i < turn ? ' seen' : ' wait'}`} style={{ ['--team' as string]: TEAM_COLORS[c.teamId] }} data-testid={`conveyor-candidate-${c.id}`}>
            {i > turn ? <span className="cvp-q" aria-hidden>?</span> : (
              <>
                <span className="cvp-toy"><CreatureFigure c={c} /></span>
                <b className="cvp-name">{c.name}</b>
                <span className="cvp-team">Team {c.teamId}</span>
                <span className="cvp-by">Built by {buildersOf(c).map(name).join(', ')}</span>
              </>
            )}
          </li>
        ))}
      </ol>
    </div>
  );
}
/** Who fitted a creature's pieces, each once, in station order. */
export const buildersOf = (c: { by: string[] }): string[] => [...new Set(c.by.filter(Boolean))];

/** The creature chute beside the bin: how many creatures this team has made. */
export function Chute({ count, teamId, bump }: { count: number; teamId: string; bump: boolean }) {
  return (
    <div className={`cvf-chute${bump ? ' bump' : ''}`} aria-label={`${count} creatures`} data-testid={`conveyor-chute-${teamId}`}>
      <svg viewBox="0 0 40 40" aria-hidden>
        <path d="M4,6 L22,6 L36,30 L36,36 L26,36 L12,14 L4,14 Z" fill="#c9b8ff" stroke={INK} strokeWidth="3" strokeLinejoin="round" />
        <circle cx="28" cy="20" r="3" fill={INK} /><circle cx="18" cy="10" r="2.2" fill={INK} />
      </svg>
      <span>creatures <b key={count}>{count}</b></span>
    </div>
  );
}

/** A creature tumbling out of its chute, its name up for a moment (CREATURE_MS). */
export function CreaturePop({ c }: { c: ConveyorCreatureView }) {
  return (
    <div className="cvf-creature" role="status" data-testid={`conveyor-creature-${c.id}`}>
      <span className="cvf-creature-toy"><CreatureFigure c={c} /></span>
      <b className="mo-pop" style={{ ['--i' as string]: 3 }}>{c.name}</b>
    </div>
  );
}

/** The reject bin under it. `lost`: the toy that has just been thrown out (it tumbles in). */
export function Bin({ count, teamId, bump, lost }: { count: number; teamId: string; bump: boolean; lost?: ConveyorToyView | null }) {
  return (
    <div className={`cvf-bin${bump ? ' bump' : ''}`} aria-label={`${count} lost`} data-testid={`conveyor-bin-${teamId}`}>
      {bump && lost && <span key={lost.id} className="cvf-tumble" aria-hidden><Toy toy={lost} /></span>}
      <img src="/art/conveyor/bin.webp" alt="" draggable={false} />
      <span>lost <b key={count}>{count}</b></span>
    </div>
  );
}

/** The toy that went into the bin between two views: it was on the belt, now it is not (the one furthest along, if several). */
export function binned(was: ConveyorToyView[], toys: ConveyorToyView[]): ConveyorToyView | null {
  const still = new Set(toys.map((t) => t.id));
  return was.filter((t) => !t.stowaway && !still.has(t.id)).sort((a, b) => b.pos - a.pos)[0] || null;
}

/** The toys thrown in the bin (rejects that were not creatures) and the raccoons that got away with one. */
export const lostCount = (t: Pick<ConveyorTeamView, 'rejected' | 'made' | 'stolen'>) => Math.max(0, t.rejected - t.made) + t.stolen;

/** The creature that came off the belt between two views (the newest, if the team made one). */
export function newCreature(was: { made: number }, team: Pick<ConveyorTeamView, 'made' | 'creatures'>): ConveyorCreatureView | null {
  return team.made > was.made ? team.creatures[team.creatures.length - 1] ?? null : null;
}

type EndFx = { delivered: boolean; rejected: boolean; made: boolean; lost: ConveyorToyView | null };
const QUIET: EndFx = { delivered: false, rejected: false, made: false, lost: null };
/** What changed at the end of the line just now (the stage uses it for the sleigh's, the chute's and the bin's bump).
    `lost`: the toy that was thrown out, as it was when it left the belt; `creature`: one that has just tumbled out of
    its chute (up for CREATURE_MS). */
export function useEndFx(team: ConveyorTeamView): EndFx & { creature: ConveyorCreatureView | null } {
  const [on, setOn] = useState<EndFx>(QUIET);
  const [creature, setCreature] = useState<ConveyorCreatureView | null>(null);
  const was = useRef({ d: team.delivered, r: lostCount(team), thrown: team.rejected - team.made, made: team.made, toys: team.toys });
  const turn = useRef(0), shown = useRef(0);
  const after = useAfter();
  const sig = `${team.delivered}.${team.rejected}.${team.stolen}.${team.made}|${team.toys.map((t) => `${t.id}:${t.fitted.join('')}`).join(',')}`;
  useEffect(() => {
    const before = was.current;
    const lost = lostCount(team), thrown = team.rejected - team.made;
    const d = team.delivered > before.d, r = lost > before.r, m = team.made > before.made;
    was.current = { d: team.delivered, r: lost, thrown, made: team.made, toys: team.toys };
    if (!d && !r && !m) return;
    const c = newCreature(before, team);
    // (the toy in the bin is not the creature that went down its chute in the same moment)
    setOn({ delivered: d, rejected: r, made: m, lost: thrown > before.thrown ? binned(before.toys.filter((t) => t.id !== c?.id), team.toys) : null });
    const mine = ++turn.current;                                        // (a later bump keeps the lamp on for its own second)
    after(() => { if (turn.current === mine) setOn(QUIET); });
    if (c) {
      setCreature(c);
      const n = ++shown.current;
      after(() => { if (shown.current === n) setCreature(null); }, CREATURE_MS);
    }
  }, [sig]); // eslint-disable-line react-hooks/exhaustive-deps
  return { ...on, creature };
}
