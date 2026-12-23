// The shared village: the toys on the street, each team's defenders on their own footpath beside it, and what flies.
import type { ReactNode } from 'react';
import { branchOf, charged, healthOf, defenderArt, stunned, targetsOf, throwing, together, unitAt, walkRunner } from '../core/minigames/engines/paths';
import type { PathEvent, PathField, PathParams, PathUnit, Shooter } from '../core/minigames/engines/paths';
import { shotOf } from '../core/minigames/towerproto/towerproto';
import { FIELD, footPoint, huddle, knocked, LANE, stretch, sidestep, tagRows, unitPoint, unitPointBeside } from '../core/minigames/towerproto/view';
import type { Pt } from '../core/minigames/towerproto/view';
import { SIDE_COLORS } from '../ui/teamColors';
import { toyArt, villageMap } from '../ui/villageArt';

const F = FIELD;
const pct = (q: Pt) => ({ left: `${(q.x / F.w) * 100}%`, top: `${(q.y / F.h) * 100}%` });
const line = (pts: Pt[]) => pts.map((q) => `${q.x.toFixed(2)},${q.y.toFixed(2)}`).join(' ');
const recent = (e: PathEvent, now: number, ms: number) => now - e.at >= 0 && now - e.at < ms;
/** A present being stolen: how long the whole of it lasts, and the share of that the toy spends holding it up at the tree. */
const STEAL_MS = 1900, GRAB = 0.36;
/** A number from an id, the same every time (so each toy keeps its own step). */
const seedOf = (id: string) => [...id].reduce((n, c) => (n * 31 + c.charCodeAt(0)) % 997, 7);
/** How high on the map a name may go: under the scoreboard, never behind it. */
const TOP = 21;
/** How tall a name tag is, in the map's units. */
const TAG = 3.3;
/** For this long after the start each person's name is held up large, so everybody finds themselves. */
const FIND_MS = 4500;

/** A team's footpath: along the street as far as its runners may go, and round each fork's other branch. */
const footpaths = (p: PathParams, side: number): Pt[][] => {
  const run = (a: number, b: number, lane: number) => Array.from({ length: 81 }, (_, i) => footPoint(p, side, a + ((b - a) * i) / 80, lane));
  const front = Math.max(0.03, p.front ?? 0);
  return [run(front, 0.97, 0), ...(p.forks || []).map((k) => (side === 1 ? [k.from, k.to] : [1 - k.to, 1 - k.from])).filter(([a]) => a >= front).map(([a, b]) => run(a + 0.001, b - 0.001, 1))];
};

export function VillageField({ f, p, now, fnow, over, name, bot = () => false, startedAt = 0, children }: {
  f: PathField; p: PathParams; /** The screen's clock. */ now: number; /** The moment the field is drawn at. */ fnow: number; over: boolean; name: (id: string) => string;
  /** Is this a bot? People's names stand out from bots'. */ bot?: (id: string) => boolean; /** When the game began. */ startedAt?: number; children?: ReactNode;
}) {
  const posOf = (u: { pos: number; v: number }) => unitAt(u, f.asOf, fnow);
  /** Everyone where they are at this moment (the room last said where they were a moment ago). */
  const here = f.shooters.map((s) => { const at = { ...s }; walkRunner(at, p, Math.max(0, fnow - f.asOf)); return at; });
  const elfAt = (s: Shooter) => { const at = here.find((x) => x.id === s.id)!; return footPoint(p, at.side, at.pos + huddle(here, s.id), at.lane); };
  /** Launch from the defender's upper body. */
  const muzzle = (s: Shooter) => { const q = elfAt(s); return { x: q.x, y: q.y - 6.5 }; };
  // the name over each defender's head, in rows where they would lie over each other
  const names = f.shooters.map((s) => name(s.id)), feet = f.shooters.map(elfAt);
  const rows = tagRows(feet, names.map((n, i) => (bot(f.shooters[i].id) ? Math.min(15, 2 + n.length * 0.95) : Math.min(19, 2.6 + n.length * 1.4))), TAG);
  const finding = !over && fnow - startedAt < FIND_MS;
  /** Which branch of a fork a toy is on where it is drawn (0 where the street is one). */
  const laneOf = (u: PathUnit) => Math.max(0, branchOf(f, u, p, posOf(u))) % 2;
  /** Where a toy is drawn: on the street, a step to its own right while it gets round one coming the other way. */
  const toyAt = (u: PathUnit) => unitPointBeside(p, u.foe, posOf(u), LANE * sidestep(u, f, p, posOf, fnow, (a, b) => together(branchOf(f, a, p, posOf(a)), branchOf(f, b, p, posOf(b)))), laneOf(u));
  /** How far each layer's foot is down the picture: what is lower is drawn over what is higher. */
  const depth = (y: number) => Math.round(y * 10);

  return (
    <div className="tp-field vl-field" data-testid="tp-field">
      <img className="vl-map" src={villageMap(p.map)} alt="" draggable={false} data-map={p.map || 0} />
      <svg className="tp-svg vl-under" viewBox={`0 0 ${F.w} ${F.h}`} aria-hidden>
        {/* the two footpaths, trodden in the snow either side of the street: one for each team */}
        <g className="vl-foots">{[0, 1].flatMap((side) => footpaths(p, side).map((pts, k) => <polyline key={`${side}${k}`} className="vl-foot" stroke={SIDE_COLORS[side]} points={line(pts)} />))}</g>
        {/* the stretch of street each defender reaches, laid on the cobbles */}
        {here.map((s) => <polyline key={s.id} className={'vl-reach ' + s.weapon} stroke={SIDE_COLORS[s.side]} points={line(stretch(p, s.side, s.pos - p.range, s.pos + p.range, 20, s.lane))} />)}
      </svg>

      {/* the toys, nearest the bottom of the picture drawn last */}
      {f.units.map((u) => {
        const pos = posOf(u);
        if (pos < 0) return null;                    // (not out yet)
        const q = toyAt(u), here = unitPoint(p, u.foe, pos, laneOf(u)), ahead = unitPoint(p, u.foe, Math.min(1, pos + 0.01), laneOf(u));
        const team = 1 - u.foe, kind = toyArt(u.kind, team), hp = healthOf(u), n = seedOf(u.id);
        const dizzy = stunned(u, fnow);
        return (
          <div key={u.id} className={`vl-toy ${u.kind}${knocked(u, p, fnow) ? ' knocked' : ''}${u.cold && !dizzy ? ' slowed' : ''}${dizzy ? ' stunned' : ''}`} style={{ ...pct(q), zIndex: depth(q.y) + 2, ['--h' as string]: kind.h, ['--team' as string]: SIDE_COLORS[team], ['--d' as string]: `${-(n % 9) * 60}ms` }} data-testid={`tp-unit-${u.id}`}>
            <i className="vl-disc" />
            <span className="vl-step"><img className={ahead.x > here.x + 0.01 ? 'flip' : ''} src={kind.src} alt="" draggable={false} /></span>
            {dizzy && <span className="vl-dizzy" data-testid="tp-stunned"><i /><i /><i /></span>}
            {u.by && <b className="vl-from" data-testid="tp-sent">{name(u.by)}&rsquo;s bear</b>}
            {hp < 0.995 && <span className="vl-hp"><i style={{ width: `${Math.max(0, hp) * 100}%` }} /></span>}
          </div>
        );
      })}

      {/* a toy that got to a tree: it grabs a present, holds it up with a hop, and scampers off back down the street */}
      {f.events.filter((e) => e.kind === 'leak' && recent(e, now, STEAL_MS)).map((e) => {
        const t = (now - e.at) / STEAL_MS, thief = 1 - e.side, art = toyArt(e.what || 'soldier', thief);
        const run = Math.max(0, (t - GRAB) / (1 - GRAB)), at = 1 - run * 0.075;
        const q = unitPoint(p, e.side, at), on = unitPoint(p, e.side, at - 0.01);
        const hop = t < GRAB ? Math.sin((Math.PI * t) / GRAB) * 3.2 : Math.abs(Math.sin(run * Math.PI * 5)) * 0.9;
        const aside = ((e.n % 3) - 1) * 1.7;                                  // (a swarm arrives together: not all on one spot)
        return (
          <div key={`thief${e.n}`} className={`vl-toy vl-thief ${e.what || 'soldier'}`} data-testid="tp-thief" style={{ ...pct({ x: q.x + aside, y: q.y - hop }), zIndex: depth(q.y) + 60, opacity: t > 0.86 ? (1 - t) / 0.14 : 1, ['--h' as string]: art.h, ['--team' as string]: SIDE_COLORS[thief], ['--theirs' as string]: SIDE_COLORS[e.side] }}>
            <i className="vl-disc" />
            <span className="vl-step"><img className={on.x > q.x + 0.01 ? 'flip' : ''} src={art.src} alt="" draggable={false} /></span>
            <i className={`vl-present${t < GRAB ? ' up' : ''}`} />
          </div>
        );
      })}

      {f.shooters.map((s, i) => {
        const q = feet[i];
        return (
          <div key={s.id} className={`vl-runner${!over && charged(s, p) ? ' charged' : ''}`} data-running={here[i].goal != null && !over} style={{ ...pct(q), zIndex: depth(q.y) + 4, ['--team' as string]: SIDE_COLORS[s.side] }}
            data-testid={'tp-elf-' + s.id} data-pos={s.pos} data-weapon={s.weapon} data-character={s.character}>
            <i />{!bot(s.id) && <em className="vl-ping" />}<img src={defenderArt(s.character, s.side)} alt={s.character} draggable={false} />
          </div>
        );
      })}
      {/* (the names over everything that walks, so none is hidden behind a toy) */}
      {f.shooters.map((s, i) => <b key={s.id} className={`vl-name${bot(s.id) ? ' bot' : ''}${finding && !bot(s.id) ? ' find' : ''}`} data-testid={'tp-name-' + s.id} style={{ ...pct({ x: feet[i].x, y: Math.max(TOP, feet[i].y - 12.4 - rows[i] * TAG) }), ['--team' as string]: SIDE_COLORS[s.side] }}>{names[i]}</b>)}

      <svg className="tp-svg vl-over" viewBox={`0 0 ${F.w} ${F.h}`} aria-hidden>
        {/* what each elf throws. A snowball and a cannonball fly in an arc with a tail behind them and burst where they
            land; a frost launcher blows a stream of snowflakes at every toy it is slowing */}
        {!over && f.shooters.map((s, i) => {
          if (!throwing(s, now)) return null;
          const a = muzzle(s);
          if (p.weapons[s.weapon]?.slow != null) {
            return targetsOf(f, s, p).slice(0, 3).map((u, k) => {
              const b = toyAt(u);
              return (
                <g key={`frost${s.id}-${u.id}`} className="vl-frost">
                  <line x1={a.x} y1={a.y} x2={b.x} y2={b.y - 2} />
                  {[0, 1, 2, 3].map((j) => { const t = ((now + i * 97 + k * 53 + j * 180) % 720) / 720; return <path key={j} className="vl-flake" transform={`translate(${a.x + (b.x - a.x) * t} ${a.y + (b.y - 2 - a.y) * t + Math.sin(t * 9 + j) * 0.7}) rotate(${t * 240}) scale(${0.6 + t * 0.7})`} d="M-1 0H1M0-1V1M-.7-.7L.7.7M-.7.7L.7-.7" style={{ opacity: t < 0.85 ? 1 : (1 - t) / 0.15 }} />; })}
                </g>
              );
            });
          }
          const u = shotOf(f, s.id, p, now);
          if (!u) return null;
          const cannon = s.weapon === 'cannon', b = toyAt(u), hit = { x: b.x, y: b.y - 2 };
          const span = Math.hypot(hit.x - a.x, hit.y - a.y), lift = Math.max(3, span * 0.28);
          const at = (t: number) => ({ x: a.x + (hit.x - a.x) * t, y: a.y + (hit.y - a.y) * t - Math.sin(Math.PI * t) * lift });
          const t = ((now + i * 97) % (cannon ? 760 : 520)) / (cannon ? 520 : 360);      // (a flight, then its burst)
          if (t >= 1) {
            const k = Math.min(1, (t - 1) / 0.45);
            return cannon
              ? <g key={`shot${s.id}`} className="vl-blast" style={{ opacity: 1 - k }}><circle cx={hit.x} cy={hit.y} r={1.4 + k * 4.2} /><circle className="core" cx={hit.x} cy={hit.y} r={1.8 * (1 - k)} /></g>
              : <g key={`shot${s.id}`} className="vl-splat" style={{ opacity: 1 - k }}>{[0, 1, 2, 3, 4, 5].map((j) => <circle key={j} cx={hit.x + Math.cos(j * 1.05) * (0.8 + k * 2.6)} cy={hit.y + Math.sin(j * 1.05) * (0.6 + k * 2)} r={0.75 * (1 - k * 0.6)} />)}</g>;
          }
          const q = at(t), r = cannon ? 1.55 : 1.25;
          return (
            <g key={`shot${s.id}`} className={`vl-shot ${s.weapon}`}>
              {cannon && t < 0.3 && <circle className="vl-smoke" cx={a.x} cy={a.y - 1 - t * 4} r={1.2 + t * 5} style={{ opacity: 0.7 * (1 - t / 0.3) }} />}
              {[3, 2, 1].map((j) => { const w = at(Math.max(0, t - j * 0.07)); return <circle key={j} className="vl-tail" cx={w.x} cy={w.y} r={r * (1 - j * 0.2)} style={{ opacity: 0.5 - j * 0.13 }} />; })}
              <circle className={`vl-ball ${s.weapon}`} cx={q.x} cy={q.y} r={r} />
              <circle className="vl-glint" cx={q.x - r * 0.3} cy={q.y - r * 0.35} r={r * 0.3} />
            </g>
          );
        })}
        {/* two toys that have just bumped: a bonk between them */}
        {!over && f.units.filter((u) => u.foe === 1 && knocked(u, p, fnow)).map((u) => {
          const v = f.units.find((x) => x.id === u.vs);
          if (!v) return null;
          const a = toyAt(u), b = toyAt(v), x = (a.x + b.x) / 2, y = (a.y + b.y) / 2 - 3.2, k = Math.min(1, 1 - ((u.until || 0) - fnow - p.bumpMs * 0.55) / (p.bumpMs * 0.45));
          return <polygon key={`bonk${u.id}`} className="vl-bonk" style={{ opacity: 1 - k * k }} transform={`translate(${x} ${y}) scale(${0.7 + k * 0.9}) rotate(${k * 30})`} points="0,-2.6 .7,-.9 2.5,-1 1.1,.2 1.9,2.1 0,1 -1.9,2.1 -1.1,.2 -2.5,-1 -.7,-.9" />;
        })}
        {/* for a moment: a Big One going off round whoever fired it (bigger, and said so, when it landed on toys a
            teammate's had stunned), a toy knocked over, a present taken */}
        {f.events.filter((e) => e.kind === 'big' && recent(e, now, 900)).map((e) => {
          const on = unitPoint(p, e.side, e.pos ?? 0, e.lane || 0), t = (now - e.at) / 900, out = 1 - (1 - t) ** 3, r = (e.pair ? 24 : 17) * (0.35 + 0.65 * out);
          return (
            <g key={`big${e.n}`} className={`vl-bigshot${e.pair ? ' pair' : ''}`} style={{ opacity: 1 - t * t }} data-testid={e.pair ? 'tp-together' : 'tp-bigone'}>
              <circle className="vl-boom" cx={on.x} cy={on.y - 1} r={r} />
              <circle className="vl-bang" cx={on.x} cy={on.y - 1} r={r * 0.72} />
              {[0, 1, 2, 3, 4, 5, 6, 7].map((k) => <polygon key={k} className="vl-star" transform={`translate(${on.x + Math.cos(k * 0.785) * r * 0.9} ${on.y - 1 + Math.sin(k * 0.785) * r * 0.9}) scale(${0.75 - t * 0.35}) rotate(${t * 90 + k * 20})`} points="0,-4 1,-1.2 4,-1.3 1.6,.5 2.6,3.4 0,1.7 -2.6,3.4 -1.6,.5 -4,-1.3 -1,-1.2" />)}
              {e.pair && <text className="vl-together" x={on.x} y={Math.max(24, on.y - 15 - out * 3)}>Together!</text>}
            </g>
          );
        })}
        {f.events.filter((e) => e.kind === 'died' && recent(e, now, 420)).map((e) => {
          const q = unitPoint(p, e.side, e.pos ?? 0, e.lane || 0), t = (now - e.at) / 420;
          return <g key={`pop${e.n}`} className="vl-puff" style={{ opacity: 1 - t }}>{[0, 1, 2, 3, 4].map((k) => <circle key={k} cx={q.x + Math.cos(k * 1.26) * (1 + t * 4)} cy={q.y - 1.5 + Math.sin(k * 1.26) * (0.8 + t * 3) - t * 2} r={1.5 - t * 0.8} />)}</g>;
        })}
        {f.events.filter((e) => e.kind === 'leak' && recent(e, now, 1100)).map((e) => {
          const q = unitPoint(p, e.side, 1);
          return <text key={`leak${e.n}`} className="vl-loss" x={q.x} y={q.y - 15 - ((now - e.at) / 1100) * 4}>-{p.units[e.what || '']?.leak ?? 1}</text>;
        })}
      </svg>
      {children}
    </div>
  );
}
