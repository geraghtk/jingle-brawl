// The two Elf Tower Wars prototypes on the shared screen (one stage for both battlefields). Grey boxes on
// purpose: the rules are being judged, not the look. The path(s) as a thick line, the posts as numbered
// rings, the toys as circles with a ring of health, every elf as its player's avatar on its post with a
// letter for its launcher, pips for its level and the stretch of path it reaches; over it each team's
// presents, what is queued to walk at it, every player's purse, and the clock. No sound, no art.
import { nameOf } from '../core/names';
import { healthOf, incoming, postPlace, reachOf, throwing, unitAt } from '../core/minigames/engines/paths';
import type { PathEvent, Shooter } from '../core/minigames/engines/paths';
import { shotOf } from '../core/minigames/towerproto/towerproto';
import { FIELD_H, FIELD_W, postNumber, postPoint, protoClock, protoView, stretch, trackLine, unitPoint } from '../core/minigames/towerproto/view';
import type { ProtoTeamView, Pt } from '../core/minigames/towerproto/view';
import { useFrameNow } from '../net/hooks';
import { ArenaClock, ArenaHud, TeamPanel } from '../ui/ArenaHud';
import { Avatar } from '../ui/avatar';
import { secsLeft } from '../ui/clock';
import { SIDE_COLORS } from '../ui/teamColors';
import '../ui/arena.css';
import '../ui/towerproto.css';
import { useHost } from './HostContext';
import { VillageField } from './VillageField';

/** How big a toy is drawn, in the picture's units. */
const SIZE: Record<string, number> = { mouse: 1.3, soldier: 2, brute: 3.3 };
/** What a toy is called on a screen, one and many. */
export const TOY_WORDS: Record<string, [string, string]> = { mouse: ['mouse', 'mice'], soldier: ['soldier', 'soldiers'], brute: ['brute', 'brutes'] };
/** "4 mice, 1 brute" (nothing: an empty string). */
export const toyList = (kinds: Record<string, number>) => Object.entries(kinds).map(([k, n]) => `${n} ${(TOY_WORDS[k] || [k, k])[n === 1 ? 0 : 1]}`).join(', ');
const pct = (q: Pt) => ({ left: `${(q.x / FIELD_W) * 100}%`, top: `${(q.y / FIELD_H) * 100}%` });
const line = (pts: Pt[]) => pts.map((q) => `${q.x.toFixed(2)},${q.y.toFixed(2)}`).join(' ');
const recent = (e: PathEvent, now: number, ms: number) => now - e.at >= 0 && now - e.at < ms;

export function TowerProtoStage() {
  const { game } = useHost();
  const live = useFrameNow();
  const av = game.arenaView!;
  const now = av.pausedAt ?? live;                       // paused: the field stands as it was
  const v = protoView(av.view);
  const f = v.field, p = v.rules;
  const fnow = protoClock(v, now);
  const over = v.stage === 'done';
  const name = (id: string) => nameOf(game, id, 'Someone');
  const winner = over ? v.teams.find((t) => t.teamId === v.winner) : null;
  const paths = p.layout === 'race' ? [0, 1] : [0];
  const village = p.layout === 'clash';                  // the one field is Santa's village (VillageField)
  const posOf = (u: { pos: number; v: number }) => unitAt(u, f.asOf, fnow);
  const elfAt = (s: Shooter) => postPoint(p, s.side, s.post);
  const elf = (id: string | undefined) => f.shooters.find((s) => s.id === id);
  /** A toy's colour: in the race the waves are nobody's; on the one field each team's toys wear its colour. */
  const toyColor = (foe: number) => (p.layout === 'race' ? '#39465a' : SIDE_COLORS[1 - foe]);

  const panel = (t: ProtoTeamView, i: number) => {
    const s = f.sides[i], lives = Math.max(0, s.lives), next = toyList(incoming(f, i, p));
    return (
      <TeamPanel className="tp-team" side={i === 0 ? 'left' : 'right'} color={SIDE_COLORS[i]} won={winner === t} lost={!!winner && winner !== t} testId={`tp-team-${t.teamId}`}>
        <div className="ah-team-head tp-team-head">
          <span className="ah-team-name">{village ? (i === 0 ? 'Red elves' : 'Green elves') : `Team ${t.teamId}`}</span>
          <span className="tp-presents" role="img" aria-label={`${lives} of ${p.lives} presents`} data-testid={`tp-presents-${t.teamId}`}>
            <span className="tp-boxes" aria-hidden>{Array.from({ length: p.lives }, (_, k) => <i key={k} className={k < lives ? 'on' : ''} />)}</span>
            <b>{lives}</b>
          </span>
        </div>
        <div className="ah-crew tp-crew">
          {t.members.map((id) => {
            const pl = game.players?.[id];
            return (
              <span key={id} className={`ah-job tp-job${s.active.includes(id) ? '' : ' away'}`} data-testid={`tp-member-${id}`}>
                <span className="ah-who on" title={name(id)}><Avatar name={pl?.name || id} avatar={pl?.avatar} size={30} /></span>
                {t.members.length <= 3 && <i>{name(id)}</i>}
                <b className="tp-purse" data-testid={`tp-purse-${id}`}>{Math.floor(s.purses[id] || 0)}</b>
              </span>
            );
          })}
        </div>
        <div className="tp-incoming" data-testid={`tp-incoming-${t.teamId}`}>Incoming: {next || 'nothing extra'}</div>
      </TeamPanel>
    );
  };

  return (
    <div className={`tp-stage ${p.layout}${over ? ' over' : ''}`} data-testid="tp-stage" data-layout={p.layout}>
      <ArenaHud className="tp-hud">
        {v.teams[0] && panel(v.teams[0], 0)}
        <ArenaClock className="tp-clock" testId="tp-clock" labelTestId="tp-wave" hurryAt={10} secs={v.stage === 'running' ? secsLeft(v.endsAt, now) : null}
          label={over ? 'Game over' : v.stage === 'sudden' ? 'Sudden death' : f.wave ? `Wave ${f.wave}` : 'Here they come'}
          after={v.stage === 'sudden' ? <span className="tp-sudden" data-testid="tp-sudden">The next present taken decides</span> : village ? null : <span className="tp-proto">Prototype</span>} />
        {v.teams[1] && panel(v.teams[1], 1)}
      </ArenaHud>
      <div className="tp-fieldwrap">
        {village ? <VillageField game={game} f={f} p={p} now={now} fnow={fnow} over={over} name={name} /> : (
        <div className="tp-field" data-testid="tp-field">
          <svg className="tp-svg" viewBox={`0 0 ${FIELD_W} ${FIELD_H}`} aria-hidden>
            {/* the path(s), and the tree at the end the toys walk at */}
            {paths.map((path) => <polyline key={`road${path}`} className="tp-road" points={line(trackLine(p.layout, path))} />)}
            {paths.map((path) => <polyline key={`mid${path}`} className="tp-road-mid" points={line(trackLine(p.layout, path))} />)}
            {[0, 1].map((side) => {
              const q = unitPoint(p, side, 1);
              return (
                <g key={`tree${side}`} className="tp-tree" data-testid={`tp-tree-${side}`}>
                  <polygon points={`${q.x},${q.y - 7} ${q.x - 4.6},${q.y + 2.6} ${q.x + 4.6},${q.y + 2.6}`} fill={SIDE_COLORS[side]} />
                  <text x={q.x} y={q.y + 1.4}>{Math.max(0, f.sides[side].lives)}</text>
                </g>
              );
            })}
            {/* the stretch of path each elf reaches (a frost launcher: the stretch it slows) */}
            {f.shooters.map((s) => {
              const at = p.posts[s.post], r = reachOf(s, p);
              return <polyline key={`reach${s.id}`} className={`tp-reach ${s.weapon}${throwing(s, now) ? '' : ' idle'}`} stroke={SIDE_COLORS[s.side]} points={line(stretch(p, s.side, at - r, at + r, 16))} />;
            })}
            {/* the posts: numbered rings beside the path */}
            {[0, 1].flatMap((side) => p.posts.map((_q, k) => {
              const q = postPoint(p, side, k), taken = f.shooters.some((s) => s.side === side && s.post === k);
              return (
                <g key={`post${side}-${k}`} className={`tp-post${taken ? ' taken' : ''}`} data-testid={`tp-post-${side}-${k}`}>
                  <circle cx={q.x} cy={q.y} r={2.7} stroke={SIDE_COLORS[side]} />
                  <text x={q.x} y={q.y + 1.05}>{postNumber(p, side, k)}</text>
                </g>
              );
            }))}
            {/* what each elf is throwing at */}
            {!over && f.shooters.map((s, i) => {
              const u = shotOf(f, s.id, p, now);
              if (!u || (now + i * 97) % 360 > 250) return null;
              const a = elfAt(s), b = unitPoint(p, u.foe, posOf(u));
              return <line key={`shot${s.id}`} className={`tp-shot ${s.weapon}`} x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke={SIDE_COLORS[s.side]} />;
            })}
            {/* the toys: a circle, with a ring of what health it has left */}
            {f.units.map((u) => {
              const pos = posOf(u);
              if (pos < 0) return null;                    // (not out yet)
              const q = unitPoint(p, u.foe, pos), r = SIZE[u.kind] ?? 2, round = 2 * Math.PI * (r + 0.7);
              return (
                <g key={u.id} className={`tp-unit ${u.kind}`} data-testid={`tp-unit-${u.id}`}>
                  <circle cx={q.x} cy={q.y} r={r} fill={toyColor(u.foe)} />
                  <circle className="tp-unit-hp" cx={q.x} cy={q.y} r={r + 0.7} strokeDasharray={`${(round * healthOf(u)).toFixed(2)} ${round.toFixed(2)}`} transform={`rotate(-90 ${q.x} ${q.y})`} />
                </g>
              );
            })}
            {/* for a moment: a Big One, a toy knocked over, a present taken */}
            {f.events.filter((e) => e.kind === 'big' && recent(e, now, 450)).map((e) => {
              const s = elf(e.who);
              if (!s) return null;
              const a = elfAt(s), b = unitPoint(p, e.side, e.pos ?? 0);
              return <line key={`big${e.n}`} className="tp-big" x1={a.x} y1={a.y} x2={b.x} y2={b.y} />;
            })}
            {f.events.filter((e) => e.kind === 'died' && recent(e, now, 400)).map((e) => {
              const q = unitPoint(p, e.side, e.pos ?? 0);
              return <circle key={`pop${e.n}`} className="tp-pop" cx={q.x} cy={q.y} r={2 + ((now - e.at) / 400) * 3} />;
            })}
            {/* the one path: how far each team's toys have got this wave (a flag in the team's colour), and who took the street */}
            {p.street != null && [0, 1].map((side) => {
              if (!(f.reach[side] > 0.02)) return null;
              const q = unitPoint(p, side, f.reach[side]);
              return <g key={`flag${side}`} className="tp-flag" data-testid={`tp-flag-${1 - side}`}><line x1={q.x} y1={q.y + 4.4} x2={q.x} y2={q.y - 6.4} /><polygon points={`${q.x},${q.y - 6.4} ${q.x + (side === 0 ? -4 : 4)},${q.y - 5} ${q.x},${q.y - 3.6}`} fill={SIDE_COLORS[1 - side]} /></g>;
            })}
            {f.events.filter((e) => e.kind === 'street' && recent(e, now, 1800)).map((e) => {
              const q = unitPoint(p, e.side, 1);
              return <text key={`street${e.n}`} className="tp-leak" data-testid="tp-street" x={q.x} y={q.y - 8 - ((now - e.at) / 1800) * 3}>-1 street</text>;
            })}
            {f.events.filter((e) => e.kind === 'leak' && recent(e, now, 1100)).map((e) => {
              const q = unitPoint(p, e.side, 1);
              return <text key={`leak${e.n}`} className="tp-leak" x={q.x} y={q.y - 8 - ((now - e.at) / 1100) * 3}>-{p.units[e.what || '']?.leak ?? 1}</text>;
            })}
          </svg>
          {/* the elves: each player's avatar on its post, the letter of its launcher, a pip for each level */}
          {f.shooters.map((s) => {
            const pl = game.players?.[s.id], at = postPlace(s.side, s.post, p);
            const missed = f.events.some((e) => e.kind === 'miss' && e.who === s.id && recent(e, now, 700));
            return (
              <div key={s.id} className={`tp-elf side-${s.side}${throwing(s, now) ? '' : ' idle'}`} style={{ ...pct(elfAt(s)), ['--team' as string]: SIDE_COLORS[s.side] }}
                data-testid={`tp-elf-${s.id}`} data-post={s.post} data-weapon={s.weapon} data-level={s.level || 1} data-path={at.path} title={name(s.id)}>
                <Avatar name={pl?.name || s.id} avatar={pl?.avatar} size={30} />
                <b className={`tp-weapon ${s.weapon}`}>{s.weapon.slice(0, 1).toUpperCase()}</b>
                <span className="tp-pips" aria-label={`level ${s.level || 1}`}>{Array.from({ length: s.level || 1 }, (_, k) => <i key={k} />)}</span>
                {missed && <span className="tp-miss">miss</span>}
              </div>
            );
          })}
        </div>
        )}
      </div>
    </div>
  );
}
