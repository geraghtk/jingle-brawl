// The Toy Workshop on the shared screen: two felt workshops side by side, stretched to the window's edges, the order on each back wall. Each floor is walked on from the room's last word (`floorAt`) and eased, so nobody jumps.
import { useLayoutEffect, useRef, useState } from 'react';
import { fillInId, isBot } from '../core/bots';
import { KINDS } from '../core/minigames/conveyor/conveyor';
import { KIND_NAMES } from '../core/minigames/conveyor/words';
import { heldBy, moving, thingAt } from '../core/minigames/engines/floor';
import type { Thing, Walker } from '../core/minigames/engines/floor';
import { tagRows } from '../core/minigames/towerproto/view';
import { BENCHES, PLAN, STATIONS } from '../core/minigames/workshop/plan';
import type { Station } from '../core/minigames/workshop/plan';
import { bigWanted, floorAt, holder, NONE, orderOf, spread, WORKSHOP_TEAMS, workshopView, wantsHand } from '../core/minigames/workshop/workshop';
import type { Bench, Did, Order, WorkshopTeam, WorkshopView } from '../core/minigames/workshop/workshop';
import { nameOf } from '../core/names';
import { useFrameNow } from '../net/hooks';
import { ArenaClock, ArenaHud, TeamPanel } from '../ui/ArenaHud';
import { secsLeft } from '../ui/clock';
import { hear } from '../ui/sfx';
import { SIDE_COLORS } from '../ui/teamColors';
import { useNewEvents, useStageSound } from '../ui/useHeard';
import { PART_BOX, STATION_BOX } from '../ui/workshopArt';
import '../ui/arena.css';
import '../ui/workshop.css';
import { useHost } from './HostContext';

/** The picture is 108 high and as wide as its window: `wide` is how much wider than 16:9 (192). Places and furniture
 *  spread out with it; elves, toys and words keep their shape. Past these limits there are margins. */
const NARROW = 0.82, WIDE = 1.4;
/** Where each workshop's left wall is at 16:9, and where the window is whose sill its silly toys stand on. */
const AT = [0, 97], SILL = [11, 84.5];
/** Where the front boards of the big parts' box begin. */
const CRATE_FRONT = 99.6;
/** How far down the front of a bench is. */
const footOf = (k = 0) => S[BENCHES[k]].y + S[BENCHES[k]].h;
function useWide() {
  const ref = useRef<HTMLDivElement>(null), [wide, setWide] = useState(1);
  useLayoutEffect(() => {
    const el = ref.current!, read = () => { if (el.clientHeight) setWide(Math.max(NARROW, Math.min(WIDE, (el.clientWidth / el.clientHeight) * (108 / 192)))); };
    read();
    const see = new ResizeObserver(read);
    see.observe(el);
    return () => see.disconnect();
  }, []);
  return { ref, wide };
}
const S = STATIONS;
/** The three parts of a toy as the four pictures it is drawn from (the sides go with the body), back to front. */
const LAYERS = [[0, 0], [1, 2], [1, 1], [2, 3]] as const;
/** The picture of one part by itself. */
const PIECE = [0, 1, 3];

const art = (name: string) => `/art/workshop/${name}.webp`;
const teamKey = (side: number) => (side ? 'green' : 'red');

/** One layer of a toy on the 100 x 84 skeleton. */
function Layer({ kind, slot, ghost }: { kind: number; slot: number; ghost?: boolean }) {
  return <image className={ghost ? 'cv-ghost' : undefined} href={art(`toy${kind}-${slot}`)} width="100" height="84" />;
}
function Toy({ x, y, w, kind, fitted }: { x: number; y: number; w: number; kind: number; fitted?: number[] }) {
  return (
    <svg x={x} y={y} width={w} height={w * 0.84} viewBox="0 0 100 84">
      {LAYERS.map(([slot, pic]) => { const f = fitted ? fitted[slot] : kind; return <Layer key={pic} kind={f === NONE ? kind : f} slot={pic} ghost={f === NONE} />; })}
    </svg>
  );
}
/** One part by itself, centred on a point. */
function Part({ x, y, w, kind, slot }: { x: number; y: number; w: number; kind: number; slot: number }) {
  const box = PART_BOX[kind][slot];
  return <svg x={x - w / 2} y={y - w / 2} width={w} height={w} viewBox={box.join(' ')}><Layer kind={kind} slot={slot} /></svg>;
}
function Gift({ x, y, w, side }: { x: number; y: number; w: number; side: number }) {
  return <image href={art(`gift-${teamKey(side)}`)} x={x - w / 2} y={y - w / 2} width={w} height={w} />;
}
function Held({ x, at, side }: { x: Thing; at: { x: number; y: number }; side: number }) {
  if (x.what === 'gift') return <Gift {...at} w={8} side={side} />;
  if (x.what === 'toy') return <Toy x={at.x - 5.5} y={at.y - 4.8} w={11} kind={x.kind} />;
  return <Part {...at} w={x.what === 'body' ? 13 : 7.4} kind={x.kind} slot={x.what === 'body' ? 1 : PIECE[x.piece ?? 2]} />;
}
/** A sheet of poses: 27 across (stand, 8 of a walk, the same nine carrying, 4 hammering, 4 cheering, glum), five ways down
 *  (towards us, round by the right, to away from us); the left is the right turned over. */
const CELL = { w: 160, h: 176, across: 27, down: 5, foot: 166 }, ELF_W = 14.4, ELF_H = (ELF_W * CELL.h) / CELL.w;
const wayRow = (w: Walker) => Math.round(Math.acos(Math.max(-1, Math.min(1, w.fy))) / (Math.PI / 4));
function ElfSheet({ side, who, row, col, left }: { side: number; who: number; row: number; col: number; left: boolean }) {
  return (
    <g transform={left ? 'scale(-1 1)' : undefined}>
      <svg x={-ELF_W / 2} y={(-ELF_H * CELL.foot) / CELL.h} width={ELF_W} height={ELF_H} viewBox={`${col * CELL.w} ${row * CELL.h} ${CELL.w} ${CELL.h}`}>
        <image href={art(`elf${who % 4}-${teamKey(side)}`)} width={CELL.w * CELL.across} height={CELL.h * CELL.down} />
      </svg>
    </g>
  );
}
/** Bits flying out of a point, `k` of the way through (0 to 1). */
function Bits({ x, y, k, colors, reach = 8 }: { x: number; y: number; k: number; colors: string[]; reach?: number }) {
  if (k < 0 || k >= 1) return null;
  return <g opacity={1 - k * k}>{Array.from({ length: 9 }, (_, i) => { const a = i * 2.4 + 0.5, r = reach * (1 - (1 - k) ** 2) * (0.6 + 0.4 * ((i * 7) % 5) / 4); return <rect key={i} x={-0.55} y={-0.35} width="1.1" height=".7" rx=".2" fill={colors[i % colors.length]} transform={`translate(${x + Math.cos(a) * r} ${y + Math.sin(a) * r * 0.7 + 6 * k * k}) rotate(${a * 60 + k * 260})`} />; })}</g>;
}
/** One order on the wall: the toy's name and its three parts, a big one bigger, ticked as they go in. */
function OrderCard({ x, o, b }: { x: number; o: Order; b: Bench }) {
  const done = b.toy || b.fitted.every((f) => f !== NONE);
  return (
    <g transform={`translate(${x} 0)`}>
      <text className="ws-order" y="7.8">{KIND_NAMES[KINDS[o.kind]]}</text>
      {PIECE.map((pic, k) => { const big = o.big && k === 1, on = done || b.fitted[k] !== NONE; return (
        <g key={k} transform={`translate(${(k - 1) * 6.4} ${big ? 11.2 : 11.3})`}>
          <g opacity={on ? 0.35 : 1}><Part x={0} y={0} w={big ? 6.4 : 4.6} kind={o.kind} slot={pic} /></g>
          {on && <path className="ws-tick" d="M-1.5 .1 L-.4 1.3 L1.7 -1.4" />}
        </g>); })}
    </g>
  );
}
/** What a station is for, numbered as the instructions are: up until the team has loaded its first toy. */
const STEPS = ['Fetch', 'Build', 'Wrap', 'Load'] as const;
function Step({ x, y, n }: { x: number; y: number; n: number }) {
  const word = STEPS[n - 1], w = word.length * 1.7 + 5.6;
  return <g className="ws-step" data-testid="ws-step" transform={`translate(${x} ${y})`}><rect x={-w / 2} y="-2.1" width={w} height="4.2" rx="2.1" /><circle cx={2.1 - w / 2} r="2.1" /><text x={2.1 - w / 2} y="1" className="n">{n}</text><text x="1.9" y="1">{word}</text></g>;
}
function Bar({ x, y, w, k }: { x: number; y: number; w: number; k: number }) {
  return <g className="ws-bar"><rect x={x} y={y} width={w} height="1.8" rx=".9" /><rect className="on" x={x} y={y} width={Math.max(1.8, w * Math.min(1, k))} height="1.8" rx=".9" /></g>;
}

function Workshop({ v, t, side, wide, now, since, over, name, bot }: { since: number; over: boolean; v: WorkshopView; t: WorkshopTeam; side: number; wide: number; now: number; name: (id: string) => string; bot: (id: string) => boolean }) {
  const eased = useRef<Record<string, { x: number; y: number }>>({});
  const f = floorAt(v, t, now), color = SIDE_COLORS[side];
  /** A quarter of the way there each frame: a push heard late does not make anybody jump. */
  const ease = (id: string, to: { x: number; y: number }) => {
    const was = eased.current[id], far = !was || Math.hypot(was.x - to.x, was.y - to.y) > 14;
    return (eased.current[id] = far ? { x: to.x, y: to.y } : { x: was.x + (to.x - was.x) * 0.25, y: was.y + (to.y - was.y) * 0.25 });
  };
  // two on the same spot stand beside each other on the picture (the floor lets them share it)
  const spots = spread(f.walkers.map((w) => ease(w.id, w))).map((q) => ({ x: q.x * wide, y: q.y }));
  const width = PLAN.w * wide, mid = (n: Station) => (S[n].x + S[n].w / 2) * wide;
  const building = t.benches.map((b) => !b.toy && b.fitted.every((k) => k !== NONE)), big = bigWanted(v, t);
  // the names under everybody's feet, stacked where two would lie over each other
  const tags = f.walkers.map((w, i) => { const n = name(w.id), short = n.length > 11 ? `${n.slice(0, 10)}…` : n, words = !moving(w) && building.some((on, k) => on && holder({ ...t, floor: { ...f, walkers: [w] } }, k, '', v.cfg.floor)) && now - (t.taps[w.id] ?? -1e9) > 1200 ? `${short}: holding` : wantsHand({ ...t, floor: f }, w.id) && !over ? `${short}: help!` : short; return { w, q: spots[i], words, long: words.length * 1.45 + 2 }; });
  // (turned upside down for `tagRows`, which stacks upwards: these go down from the feet)
  const rows = tagRows(tags.map((g) => ({ x: Math.max(g.long / 2, Math.min(width - g.long / 2, g.q.x)), y: -g.q.y })), tags.map((g) => g.long), 3.6);
  const said = [...t.did].reverse().find((d) => now - d.at < 1300 && (d.kind === 'silly' || d.kind === 'loaded'));
  const learning = t.loaded === 0 && !over;
  const lastOf = (...kinds: Did[]) => { for (let i = t.did.length - 1; i >= 0; i--) if (kinds.includes(t.did[i].kind)) return t.did[i]; return undefined; };
  const last = lastOf('loaded', 'built'), silly = lastOf('silly'), won = over && v.winner === t.teamId, lost = over && !!v.winner && !won;
  // the full sleigh hops, then is off over the roof with its bells on (before the shared ending comes up)
  const off = won ? Math.max(0, Math.min(1, (since - 450) / 1200)) ** 2 : 0, hop = won && since < 450 ? -3 * Math.abs(Math.sin((since / 225) * Math.PI)) : 0;
  const pop = (k: number) => (last?.kind === 'built' && last.bench === k && now - last.at < 420 ? -4 * Math.sin(((now - last.at) / 420) * Math.PI) : 0);
  const glad = won || (!!last && now - last.at < 900);
  const colors = [color, '#ffc21a', '#ffffff'];
  /** Which pose somebody is in, and which way they are turned. */
  const poseOf = (w: Walker, i: number): { row: number; col: number } => {
    const row = wayRow(w), held = !!w.holds, tapped = now - (t.taps[w.id] ?? -1e9), threw = f.events.some((e) => e.kind === 'throw' && e.who === w.id && now - e.at < 260);
    const stride = Math.floor(now / 60 + i * 3) % 8;
    if (lost) return { row: 0, col: 26 };
    if (won) return { row: 0, col: 22 + (Math.floor(since / 110 + i) % 4) };
    if (threw) return { row, col: 22 };
    if (moving(w) && !over) return { row, col: (held ? 10 : 1) + stride };
    if (held) return { row, col: 9 };
    if (tapped >= 0 && tapped < 320) return { row, col: 18 + Math.min(3, Math.floor(tapped / 80)) };
    return glad ? { row: 0, col: 22 + (Math.floor(now / 110 + i) % 4) } : { row, col: 0 };
  };
  const station = (n: string, more?: React.ReactNode) => { const [x, y, w, h] = STATION_BOX[n]; return <g key={n}><image href={art(n)} x={x * wide} y={y} width={w * wide} height={h} preserveAspectRatio="none" />{more}</g>; };
  const tapAt = (where: Station) => Math.max(-1e9, ...f.walkers.filter((w) => Math.hypot(w.x - (S[where].x + S[where].w / 2), w.y - (S[where].y + S[where].h / 2)) < 18).map((w) => t.taps[w.id] ?? -1e9));
  return (
    <g transform={`translate(${AT[side] * wide} 0)`} style={{ ['--team' as string]: color }} data-testid={`ws-floor-${t.teamId}`}>
      {/* the order, big enough to read from the sofa */}
      <g data-testid={`ws-order-${t.teamId}`} transform={`translate(${53 * wide - Math.max(0, 1 - wide) * 12} ${Math.max(0, 1 - wide) * 9}) scale(${Math.min(1, wide)})`}>
        {t.benches.map((b, k) => <OrderCard key={k} x={k ? 10.2 : -10.2} o={orderOf(v, b)} b={b} />)}
        <path className="ws-seam" d="M0 5.2 V13.4" />
      </g>
      <g data-testid={`ws-silly-${t.teamId}`}>{t.silly.slice(-3).map((c, i, all) => <Toy key={c.id} x={SILL[side] * wide + (i - (all.length - 1) / 2) * 5.4 - 3.4} y={8} w={6.8} kind={c.kind} fitted={[c.fitted[0], c.fitted[1], c.fitted[3]]} />)}</g>

      {[
      // (furniture is as far back as its back edge: whoever stands beside it is in front of it)
      ...KINDS.map((_, i) => ({ y: S[`shelf${i}` as 'shelf0'].y, el: () => station(`shelf${i}`, learning && !i && <Step x={7.6} y={19} n={1} />) })),
      ...t.benches.map((b, k) => { const at = BENCHES[k], foot = S[at].y + S[at].h, o = orderOf(v, b); return { y: S[at].y, el: () => station(at, <g data-testid={`ws-bench-${t.teamId}${k}`}>
        <Toy x={mid(at) - 7.25} y={foot - 18 + pop(k)} w={14.5} kind={o.kind} fitted={b.toy ? undefined : b.fitted} />
        {learning && <Step x={mid(at)} y={foot - 2.4} n={2} />}
        {building[k] && <Bar x={mid(at) - 8.5} y={foot - 20.4} w={17} k={b.hits / v.cfg.build} />}
        <Bits x={mid(at)} y={foot - 11} k={(now - tapAt(at)) / 380} colors={['#ffc21a', '#fff', '#ff9d2e']} />
      </g>) }; }),
      { y: S.wrap.y, el: () => station('wrap', <>
        {learning && <Step x={mid('wrap') - 1.2} y={S.wrap.y + 11.2} n={3} />}
        {t.wrap && <>{t.wrap.hits >= v.cfg.wrap ? <Gift x={mid('wrap')} y={S.wrap.y + 3.5} w={9} side={side} /> : <><Toy x={mid('wrap') - 5.2} y={S.wrap.y - 1.4} w={10.4} kind={t.wrap.kind} /><Bar x={mid('wrap') - 4.7} y={S.wrap.y - 3.6} w={9.4} k={t.wrap.hits / v.cfg.wrap} /></>}
        <Bits x={mid('wrap')} y={S.wrap.y + 4} k={(now - tapAt('wrap')) / 420} colors={['#ff9fbc', color, '#ffc21a']} reach={7} /></>}
      </>) },
      // the big part stands in its box: the box, the part, then the box's front over it
      { y: S.crate.y, el: () => { const [x, y, w, h] = STATION_BOX.crate; return station('crate', <>
        {big && <Part x={mid('crate')} y={95.2} w={12.5} kind={big.kind} slot={1} />}
        <svg x={x * wide} y={CRATE_FRONT} width={w * wide} height={y + h - CRATE_FRONT}><image href={art('crate')} y={y - CRATE_FRONT} width={w * wide} height={h} preserveAspectRatio="none" /></svg>
        <g className="ws-label" transform={`translate(${mid('crate')} 103)`}><rect x="-8" y="-1.9" width="16" height="3.8" rx=".8" /><text y=".95">BIG PARTS</text></g>
      </>); } },
      { y: won ? 999 : S.sleigh.y, el: () => <g key="sleigh" data-testid={`ws-sleigh-${t.teamId}`} transform={won ? `translate(${off * (side ? -34 : 34)} ${hop - off * 125}) rotate(${off * (side ? 14 : -14)} ${mid('sleigh')} 98)` : undefined}>{station(`sleigh-${teamKey(side)}`, <>
        {Array.from({ length: t.loaded }, (_, i) => <Gift key={i} x={mid('sleigh') + 0.3 + (i - (t.loaded - 1) / 2) * Math.min(3.7, 17 / t.loaded)} y={94.4 + (i % 2) * 0.8} w={6.6} side={side} />)}
        {learning && <Step x={mid('sleigh')} y={102.4} n={4} />}
        {last?.kind === 'loaded' && <Bits x={mid('sleigh')} y={92} k={(now - last.at) / 900} colors={colors} reach={16} />}
        {won && [0, 1, 2, 3].map((i) => <Bits key={i} x={mid('sleigh') - 10 + i * 7} y={102} k={((since + i * 160) % 640) / 640} colors={colors} reach={12} />)}
      </>)}</g> },
      // a silly toy waddles off along the bench on its own two feet (or wheels)
      ...(silly && now - silly.at < 3000 && t.silly.length ? [{ y: footOf(silly.bench) + 5, el: () => { const k = (now - silly.at) / 3000, made = t.silly[t.silly.length - 1]; return <g key="silly" data-testid={`ws-silly-walk-${t.teamId}`} opacity={Math.min(1, (1 - k) * 5)} transform={`translate(${mid(BENCHES[silly.bench ?? 0]) - 4 + k * 22} ${footOf(silly.bench) + 5 - Math.abs(Math.sin(k * 24)) * 1.6}) rotate(${Math.sin(k * 24) * 9})`}><ellipse className="ws-shade" rx="4" ry="1.2" /><Toy x={-6} y={-10} w={12} kind={made.kind} fitted={[made.fitted[0], made.fitted[1], made.fitted[3]]} /></g>; } }] : []),
      ...f.things.filter((x) => !x.by.length).map((x) => ({ y: x.y, el: () => {
        const at = thingAt(x, now), e = x.fly ? at : ease(x.id, at), q = { x: e.x * wide, y: e.y };
        return <g key={x.id}><ellipse className="ws-shade" cx={q.x} cy={q.y + 2.4} rx="3" ry="1" />{!x.fly && <circle className="ws-lying" cx={q.x} cy={q.y} r={x.heavy ? 7 : 4.4} />}<Held x={x} at={{ x: q.x, y: q.y - at.up }} side={side} /></g>;
      } })),
      ...f.things.filter((x) => x.heavy && x.by.length).map((x) => ({ y: x.y + 0.1, el: () => <Held key={x.id} x={x} at={{ x: ease(x.id, x).x * wide, y: ease(x.id, x).y - 6 }} side={side} /> })),
      ...f.walkers.map((w, n) => ({ y: w.y, el: () => {
        const q = spots[n], held = heldBy(f, w), dazed = !!w.dazedUntil && now < w.dazedUntil, i = Math.max(0, t.members.indexOf(w.id));
        const p = poseOf(w, i), left = w.fx < -0.05 && p.row > 0;
        const hands = p.row === 0 || p.row === 4 ? 0 : (left ? -1 : 1) * (p.row === 2 ? 4.6 : 3.4), load = held && !held.heavy ? <Held x={held} at={{ x: hands, y: -5.4 }} side={side} /> : null;
        return (
          <g key={w.id} transform={`translate(${q.x} ${q.y})${dazed ? ` rotate(${Math.sin(now / 45) * 9})` : ''}`} className="ws-elf" data-testid={`ws-elf-${w.id}`} data-x={w.x.toFixed(1)} data-y={w.y.toFixed(1)}>
            <ellipse className={`ws-feet${bot(w.id) ? ' bot' : ''}`} rx="3.9" ry="1.6" />
            {p.row >= 3 && load}
            <ElfSheet side={side} who={i} row={p.row} col={p.col} left={left} />
            {p.row < 3 && load}
            {dazed && <text className="ws-tip" y="-17">ouch!</text>}
          </g>
        );
      } })),
      ...(f.thief ? [{ y: f.thief.y, el: () => { const was = eased.current.thief, q = ease('thief', f.thief!); const back = q.x < (was?.x ?? q.x) - 0.01 || (!was && !!f.thief!.flee), step = Math.floor(now / 90) % 4;
        return <g key="thief" transform={`translate(${q.x * wide} ${q.y}) scale(${back ? -1 : 1} 1)`} data-testid={`ws-thief-${t.teamId}`}><ellipse className="ws-shade" rx="3" ry="1" /><svg x="-6" y="-10.4" width="12" height="12" viewBox={`${step * 300} 0 300 300`}><image href={art('raccoon')} width="1200" height="300" /></svg></g>; } }] : []),
      ].sort((a, b) => a.y - b.y).map((d) => d.el())}

      {/* names under everybody's feet, so nobody's face or order is covered */}
      {tags.map(({ w, q, words, long }, i) => <g key={w.id} className={`ws-name${bot(w.id) ? ' bot' : ''}`} transform={`translate(${Math.max(long / 2, Math.min(width - long / 2, q.x))} ${Math.min(106.4, q.y + 4.3 + rows[i] * 3.6)})`}><rect x={-long / 2} y="-2" width={long} height="3.2" rx="1" /><text y=".5">{words}</text></g>)}
      {f.events.map((e) => (e.kind === 'land' || e.kind === 'lost' || e.kind === 'bonk' || e.kind === 'catch') && <Bits key={e.n} x={e.x * wide} y={e.y} k={(now - e.at) / 420} colors={e.kind === 'lost' ? ['#dff4ff', '#8fd0ee'] : e.kind === 'catch' ? colors : ['#fff', '#d8c3a0']} reach={6} />)}
      {said && !over && <text key={said.n} className={`ws-said ${said.kind}`} x={mid(said.kind === 'loaded' ? 'sleigh' : BENCHES[said.bench ?? 0])} y={said.kind === 'loaded' ? S.sleigh.y + 7.5 : footOf(said.bench) - 16} style={{ fontSize: said.kind === 'silly' ? Math.min(5, 66 / (t.silly[t.silly.length - 1]?.name.length || 1)) : undefined }}>{said.kind === 'loaded' ? 'On the sleigh!' : t.silly[t.silly.length - 1]?.name}</text>}
    </g>
  );
}

export function WorkshopStage() {
  const { game, tv } = useHost();
  const live = useFrameNow(), av = game.arenaView!, now = av.pausedAt ?? live;
  const { ref, wide } = useWide(), v = workshopView(av.view), over = v.stage === 'done', name = (id: string) => nameOf(game, id, 'Someone');
  useNewEvents(v.teams.map((t) => t.did), { on: tv, onEach: (d, i) => {
    const t = v.teams[i], low = i ? 0.92 : 1;                                   // (the Green side a little lower)
    if (d.kind === 'hammer') hear('workshop.hammer', low * (0.9 + (0.25 * t.benches[d.bench ?? 0].hits) / v.cfg.build), 0.8);
    else if (d.kind === 'loaded') hear('workshop.loaded', low * (1 + 0.08 * t.loaded));
    else if (d.kind === 'fit') hear('workshop.drop', low);
    else hear(`workshop.${d.kind}`, low);
  } });
  useNewEvents(v.teams.map((t) => t.floor.events), { on: tv, onEach: (e, i) => hear(e.kind === 'land' ? 'workshop.drop' : `workshop.${e.kind}`, i ? 0.92 : 1) });
  useStageSound(v.stage as string, tv, (_was, stage) => { if (stage === 'done') hear(v.winner ? 'workshop.away' : 'game.end'); });
  const panel = (t: WorkshopTeam, i: number) => (
    <TeamPanel className="ws-team" side={i ? 'right' : 'left'} color={SIDE_COLORS[i]} won={over && v.winner === t.teamId} lost={over && !!v.winner && v.winner !== t.teamId} testId={`ws-team-${t.teamId}`}>
      <span className="ah-team-name" aria-label={WORKSHOP_TEAMS[i]}>{WORKSHOP_TEAMS[i].split(' ')[0]}</span><b className="ws-score" data-testid={`ws-score-${t.teamId}`}>{t.loaded}<small> of {v.cfg.quota}</small></b>
    </TeamPanel>
  );
  return (
    <div ref={ref} className={`ws-stage${over ? ' over' : ''}`} data-testid="ws-stage">
      <svg className="ws-field" viewBox={`0 0 ${192 * wide} 108`} role="img" aria-label="Two toy workshops">
        <image href={art('plate')} width={192 * wide} height="108" preserveAspectRatio="none" />
        {v.teams.map((t, i) => <Workshop key={`${t.teamId}`} over={over} v={v} t={t} side={i} wide={wide} now={over ? t.floor.asOf : now} since={over ? Math.max(0, live - t.floor.asOf) : 0} name={name} bot={(id) => isBot(game, id) || id === fillInId(game)} />)}
      </svg>
      <ArenaHud className="ws-hud">{panel(v.teams[0], 0)}<ArenaClock testId="ws-clock" label={over ? 'Game over' : 'Fill the sleigh'} secs={over ? null : secsLeft(v.endsAt, now)} />{panel(v.teams[1], 1)}</ArenaHud>
    </div>
  );
}
