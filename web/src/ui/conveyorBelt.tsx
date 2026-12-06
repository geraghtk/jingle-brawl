// The Great Gift Conveyor's belt, as both the TV and the phones draw it: a strip with its stations,
// and the toys riding it, each drawn as far as it has been built. A toy is placed where it is NOW
// (engines/belt posAt: where it was, how fast the belt runs), so it glides with no message per frame.
// The TV shows the whole belt; a phone shows a close-up of one station (`from`..`to`).
//
// A toy is four pieces on one skeleton (base, body, sides, top), the same for every kind, so any kind's
// piece lines up with any other's in every slot: that is what makes a creature. Each piece is one small
// component (PIECE_ART), so a picture can replace any of them later. A piece not fitted yet is a dashed
// outline of the one the order asks for.
import type { CSSProperties, ReactNode } from 'react';
import { posAt } from '../core/minigames/engines/belt';
import type { ToyKind } from '../core/minigames/conveyor/conveyor';
import type { ConveyorCreatureView, ConveyorTeamView, ConveyorToyView, ConveyorView } from '../core/minigames/conveyor/view';
import { KIND_COLORS, kindAt, kindName, orderName, pieceName, stationName } from './conveyor';

const NONE = -1;
const INK = '#1d2a3a';
const LINE = { stroke: INK, strokeWidth: 2.5, strokeLinejoin: 'round' as const, strokeLinecap: 'round' as const };
/** The order the slots are drawn in (back to front): base, sides, body, top. */
const DRAW = [0, 2, 1, 3];

// --- the pieces: the skeleton is 100 x 84; the top meets the body at y 30, the body the base at y 62, the sides
// --- the body at x 26 and 74 -------------------------------------------------------------------------------
type Art = (p: { c: { main: string; dark: string; light: string } }) => ReactNode;
/** A side piece drawn on the left, and its mirror on the right. */
const both = (left: ReactNode) => <>{left}<g transform="translate(100 0) scale(-1 1)">{left}</g></>;

const BearLegs: Art = ({ c }) => (
  <g {...LINE}>
    <rect x="30" y="56" width="17" height="24" rx="8" fill={c.main} />
    <rect x="53" y="56" width="17" height="24" rx="8" fill={c.main} />
    <ellipse cx="38.5" cy="74" rx="5.5" ry="3.6" fill={c.light} strokeWidth="1.6" />
    <ellipse cx="61.5" cy="74" rx="5.5" ry="3.6" fill={c.light} strokeWidth="1.6" />
  </g>
);
const BearTummy: Art = ({ c }) => (
  <g {...LINE}>
    <ellipse cx="50" cy="46" rx="27" ry="19.5" fill={c.main} />
    <ellipse cx="50" cy="48" rx="15" ry="11.5" fill={c.light} strokeWidth="1.8" />
  </g>
);
const BearArms: Art = ({ c }) => both(
  <g {...LINE}>
    <rect x="6" y="38" width="26" height="13" rx="6.5" fill={c.main} transform="rotate(-18 19 44.5)" />
    <circle cx="10" cy="48" r="4.2" fill={c.light} strokeWidth="1.6" />
  </g>,
);
const BearHead: Art = ({ c }) => (
  <g {...LINE}>
    <circle cx="37" cy="6.5" r="6" fill={c.main} /><circle cx="63" cy="6.5" r="6" fill={c.main} />
    <circle cx="37" cy="6.5" r="2.8" fill={c.light} strokeWidth="1.4" /><circle cx="63" cy="6.5" r="2.8" fill={c.light} strokeWidth="1.4" />
    <circle cx="50" cy="17.5" r="14" fill={c.main} />
    <ellipse cx="50" cy="22.5" rx="6.5" ry="4.8" fill={c.light} strokeWidth="1.8" />
    <ellipse cx="50" cy="20.6" rx="2.4" ry="1.7" fill={INK} stroke="none" />
    <circle cx="44" cy="14.5" r="1.9" fill={INK} stroke="none" /><circle cx="56" cy="14.5" r="1.9" fill={INK} stroke="none" />
  </g>
);

const RobotTracks: Art = ({ c }) => (
  <g {...LINE}>
    <rect x="21" y="59" width="58" height="21" rx="10.5" fill={c.dark} />
    {[32, 50, 68].map((x) => <circle key={x} cx={x} cy="69.5" r="5.4" fill={c.light} strokeWidth="2" />)}
    <path d="M27,62.5 L73,62.5 M27,77 L73,77" stroke="rgba(255,255,255,.35)" strokeWidth="1.6" strokeDasharray="3 3" />
  </g>
);
const RobotChassis: Art = ({ c }) => (
  <g {...LINE}>
    <rect x="25" y="28" width="50" height="36" rx="5" fill={c.main} />
    <rect x="35" y="35" width="30" height="13" rx="2.5" fill={c.light} strokeWidth="2" />
    <path d="M40,41.5 L46,41.5 M51,41.5 L60,41.5" strokeWidth="1.8" />
    <circle cx="40" cy="56" r="2.6" fill="#e23b3b" strokeWidth="1.5" /><circle cx="50" cy="56" r="2.6" fill="#ffd84a" strokeWidth="1.5" /><circle cx="60" cy="56" r="2.6" fill="#7cc242" strokeWidth="1.5" />
  </g>
);
const RobotClaws: Art = ({ c }) => both(
  <g {...LINE}>
    <rect x="13" y="42" width="16" height="7" rx="2" fill={c.main} />
    <path d="M15,34.5 Q3,35 3.5,45.5 Q3,56 15,56.5 L15,51 Q9,51 9,45.5 Q9,40 15,40 Z" fill={c.dark} />
  </g>,
);
const RobotHead: Art = ({ c }) => (
  <g {...LINE}>
    <path d="M50,8 L50,2.5" />
    <circle cx="50" cy="2.5" r="2.6" fill="#e23b3b" strokeWidth="1.6" />
    <rect x="33" y="8" width="34" height="24" rx="4.5" fill={c.main} />
    <rect x="38" y="13" width="24" height="8.5" rx="4.2" fill={c.light} strokeWidth="2" />
    <circle cx="44.5" cy="17.2" r="2" fill={INK} stroke="none" /><circle cx="55.5" cy="17.2" r="2" fill={INK} stroke="none" />
    <path d="M42,26.5 L58,26.5 M45,24.5 L45,28.5 M50,24.5 L50,28.5 M55,24.5 L55,28.5" strokeWidth="1.6" />
  </g>
);

const TrainWheels: Art = ({ c }) => (
  <g {...LINE}>
    {[34, 66].map((x) => (
      <g key={x}>
        <circle cx={x} cy="71" r="10.5" fill={c.dark} />
        <path d={`M${x - 7},71 L${x + 7},71 M${x},64 L${x},78`} stroke={c.light} strokeWidth="1.8" />
        <circle cx={x} cy="71" r="3.3" fill={c.light} strokeWidth="1.6" />
      </g>
    ))}
    <path d="M34,74 L66,74" strokeWidth="3.4" stroke={INK} />
  </g>
);
const TrainBoiler: Art = ({ c }) => (
  <g {...LINE}>
    <rect x="23" y="29" width="54" height="34" rx="15" fill={c.main} />
    <rect x="34" y="29" width="5" height="34" fill="#f2b705" strokeWidth="1.8" /><rect x="61" y="29" width="5" height="34" fill="#f2b705" strokeWidth="1.8" />
    <circle cx="50" cy="46" r="7" fill={c.light} strokeWidth="2" />
    <circle cx="50" cy="46" r="2.4" fill={INK} stroke="none" />
  </g>
);
const TrainPistons: Art = ({ c }) => both(
  <g {...LINE}>
    <path d="M14,49 L29,49" strokeWidth="3" />
    <rect x="4" y="41" width="14" height="15" rx="3" fill={c.dark} />
    <path d="M7,45 L15,45 M7,52 L15,52" stroke={c.light} strokeWidth="1.6" />
  </g>,
);
const TrainFunnel: Art = ({ c }) => (
  <g {...LINE}>
    <path d="M42.5,32 L44.5,13 L37,6 L63,6 L55.5,13 L57.5,32 Z" fill={c.dark} />
    <rect x="35" y="2" width="30" height="5.5" rx="2" fill={INK} />
    <path d="M47,15 L46,29" stroke="rgba(255,255,255,.45)" strokeWidth="2" />
  </g>
);

const CarWheels: Art = ({ c }) => (
  <g {...LINE}>
    {[32, 68].map((x) => (
      <g key={x}>
        <circle cx={x} cy="71" r="10.5" fill={INK} />
        <circle cx={x} cy="71" r="4.6" fill={c.main} strokeWidth="1.8" />
      </g>
    ))}
  </g>
);
const CarBody: Art = ({ c }) => (
  <g {...LINE}>
    <rect x="22" y="30" width="56" height="34" rx="9" fill={c.main} />
    <rect x="24" y="55" width="52" height="5" rx="2.5" fill={c.light} strokeWidth="1.6" />
    <circle cx="31" cy="43" r="4.6" fill="#fffbe6" strokeWidth="2" /><circle cx="69" cy="43" r="4.6" fill="#fffbe6" strokeWidth="2" />
    <path d="M42,40 L58,40 M42,45 L58,45" strokeWidth="2" />
  </g>
);
const CarDoors: Art = ({ c }) => both(
  <g {...LINE}>
    <rect x="7" y="34" width="20" height="24" rx="4" fill={c.main} />
    <rect x="10" y="37" width="14" height="8" rx="2" fill="#dff0ff" strokeWidth="1.8" />
    <path d="M13,50 L19,50" strokeWidth="2.2" />
  </g>,
);
const CarRoof: Art = ({ c }) => (
  <g {...LINE}>
    <path d="M30,32 L37,12 Q39,7.5 45,7.5 L55,7.5 Q61,7.5 63,12 L70,32 Z" fill={c.main} />
    <path d="M37.5,29 L42,14 Q43,12 46,12 L54,12 Q57,12 58,14 L62.5,29 Z" fill="#dff0ff" strokeWidth="2" />
    <path d="M44,26 L47,16" stroke="#fff" strokeWidth="2" />
  </g>
);

/** Every piece, by kind and station (base, body, sides, top): one small component each. */
export const PIECE_ART: Record<ToyKind, [Art, Art, Art, Art]> = {
  bear: [BearLegs, BearTummy, BearArms, BearHead],
  robot: [RobotTracks, RobotChassis, RobotClaws, RobotHead],
  train: [TrainWheels, TrainBoiler, TrainPistons, TrainFunnel],
  car: [CarWheels, CarBody, CarDoors, CarRoof],
};

/** Kind `kind`'s piece at station `slot`, in place on the skeleton. `ghost`: a dashed outline (not fitted yet). */
export function ToyPiece({ kind, slot, ghost = false }: { kind: number; slot: number; ghost?: boolean }) {
  const k = kindAt(kind);
  const Draw = PIECE_ART[k][slot];
  if (!Draw) return null;
  return <g className={`cv-piece${ghost ? ' cv-ghost' : ''}`} data-kind={k} data-slot={slot}>{Draw({ c: KIND_COLORS[k] })}</g>;
}

/** A toy as far as it has been built: the pieces fitted, and a dashed outline of what is still wanted. */
export function ToyFigure({ want, fitted, label, className = '' }: { want: number[]; fitted: number[]; label: string; className?: string }) {
  return (
    <svg viewBox="0 0 100 84" className={`cv-toy ${className}`.trim()} role="img" aria-label={label}>
      <ellipse cx="50" cy="81.5" rx="38" ry="3" fill="rgba(20, 30, 50, .2)" />
      {DRAW.map((k) => {
        const f = fitted[k] ?? NONE;
        return f === NONE ? (want[k] != null ? <ToyPiece key={k} kind={want[k]} slot={k} ghost /> : null) : <ToyPiece key={k} kind={f} slot={k} />;
      })}
    </svg>
  );
}

/** The crop of the skeleton that shows one slot's piece on its own. */
const SLOT_BOX = ['18 52 64 32', '18 24 64 44', '0 30 100 30', '30 0 40 34'];
/** One piece on its own, for a button. */
export function PieceIcon({ kind, slot }: { kind: number; slot: number }) {
  return <svg viewBox={SLOT_BOX[slot]} className={`cv-piece-icon slot-${slot}`} aria-hidden><ToyPiece kind={kind} slot={slot} /></svg>;
}
/** A kind in a small picture (its top piece), for a tag. */
export function KindIcon({ kind }: { kind: number }) {
  return <svg viewBox={SLOT_BOX[3]} className="cv-kind-icon" aria-hidden><ToyPiece kind={kind} slot={3} /></svg>;
}

/** The pieces on a toy, said ("bear legs, base missing, ..."). */
const pieces = (fitted: number[], parts: number) => Array.from({ length: parts }, (_, k) => ((fitted[k] ?? NONE) === NONE ? `${stationName(k).toLowerCase()} missing` : pieceName(fitted[k], k).toLowerCase())).join(', ');
/** What a toy is and has, said (the drawing's label). */
const said = (kind: number, fitted: number[], parts: number) => `A ${kindName(kind).toLowerCase()}: ${pieces(fitted, parts)}`;

function Raccoon() {
  return (
    <svg viewBox="0 0 100 84" className="cv-toy stowaway" role="img" aria-label="A raccoon">
      <ellipse cx="50" cy="56" rx="30" ry="22" fill="#8b8f99" stroke={INK} strokeWidth="3" />
      <circle cx="50" cy="34" r="20" fill="#a7abb5" stroke={INK} strokeWidth="3" />
      <path d="M34,18 L30,6 L42,14 Z M66,18 L70,6 L58,14 Z" fill="#8b8f99" stroke={INK} strokeWidth="3" strokeLinejoin="round" />
      <path d="M30,32 Q50,22 70,32 Q62,44 50,38 Q38,44 30,32 Z" fill={INK} />
      <circle cx="42" cy="33" r="3.5" fill="#fff" /><circle cx="58" cy="33" r="3.5" fill="#fff" />
      <ellipse cx="50" cy="42" rx="3.5" ry="2.5" fill={INK} />
      <path d="M78,62 Q96,54 90,38" fill="none" stroke={INK} strokeWidth="9" strokeLinecap="round" />
      <path d="M78,62 Q96,54 90,38" fill="none" stroke="#a7abb5" strokeWidth="5" strokeLinecap="round" strokeDasharray="6 6" />
    </svg>
  );
}

/** A toy on the belt (or a raccoon riding it). */
export function Toy({ toy }: { toy: ConveyorToyView }) {
  if (toy.stowaway) return <Raccoon />;
  return <ToyFigure want={toy.want} fitted={toy.fitted} label={said(toy.kind, toy.fitted, toy.want.length)} className={toy.boss ? 'boss' : ''} />;
}
/** A creature, as it left the belt. */
export function CreatureFigure({ c }: { c: ConveyorCreatureView }) {
  return <ToyFigure want={c.want} fitted={c.fitted} label={`${c.name}, meant to be a ${kindName(c.kind).toLowerCase()}: ${pieces(c.fitted, c.fitted.length)}`} />;
}

/** The tag a toy wears: its kind in a word and a small picture; a mix (or a boss) also says the other kind's piece it
 *  asks for, with that piece drawn; a boss has its "x2". */
export function ToyTag({ toy, style }: { toy: ConveyorToyView; style?: CSSProperties }) {
  if (toy.stowaway) return null;
  const odd = toy.want.findIndex((w) => w !== toy.kind);
  return (
    <span className={`cv-tag${toy.boss ? ' boss' : odd >= 0 ? ' mixed' : ''}`} style={style} data-testid={`conveyor-tag-${toy.id}`}>
      <KindIcon kind={toy.kind} />{odd >= 0 && <PieceIcon kind={toy.want[odd]} slot={odd} />}<span>{orderName(toy.kind, toy.want)}</span>{toy.boss && <b>x2</b>}
    </span>
  );
}

/** One team's belt between `from` and `to` (the whole belt by default), with its stations and its toys
 *  where they are at `now`. `booth(k)`: what stands at station k (who works it, on the TV). */
export function Belt({ v, team, now, from = 0, to = 1, tags = false, booth, mine }: {
  v: ConveyorView; team: ConveyorTeamView; now: number; from?: number; to?: number;
  /** Show each toy's tag above it. */
  tags?: boolean;
  booth?: (k: number) => ReactNode;
  /** Stations to light up as "yours". */
  mine?: number[];
}) {
  const span = to - from;
  const pct = (p: number) => `${((p - from) / span) * 100}%`;
  const w = (d: number) => `${(d / span) * 100}%`;
  // the tread scrolls with the belt: how far it has run, in tread marks
  const run = ((team.speed * Math.max(0, now - team.asOf)) / 1000 / span) * 100;
  return (
    <div className="cv-belt" data-testid={`conveyor-belt-${team.teamId}`}>
      <div className="cv-tread" style={{ backgroundPositionX: `${run}cqw` }} aria-hidden />
      {v.zones.map((z, k) => (z.to < from || z.from > to ? null : (
        <div key={k} className={`cv-zone${mine?.includes(k) ? ' mine' : ''}`} style={{ left: pct(z.from), width: w(z.to - z.from) }} data-testid={`conveyor-zone-${team.teamId}-${k}`}>
          <span className="cv-zone-name">{stationName(k)}</span>
          {booth?.(k)}
        </div>
      )))}
      {team.toys.map((toy) => {
        const p = posAt(team, toy.pos, now);
        if (p < from - 0.08 || p > to + 0.08) return null;
        return (
          <div key={toy.id} className={`cv-rider${toy.boss ? ' boss' : ''}`} style={{ left: pct(p) }} data-testid={`conveyor-toy-${toy.id}`}>
            {tags && <ToyTag toy={toy} />}
            <Toy toy={toy} />
          </div>
        );
      })}
    </div>
  );
}
