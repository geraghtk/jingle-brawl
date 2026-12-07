// The Great Gift Conveyor's belt, as both the TV and the phones draw it: a strip with its stations,
// and the toys riding it, each drawn as far as it has been built. A toy is placed where it is NOW
// (engines/belt posAt: where it was, how fast the belt runs), so it glides with no message per frame.
// The TV shows the whole belt; a phone shows a close-up of one station (`from`..`to`).
//
// A toy is four pieces on one skeleton (base, body, sides, top), the same for every kind, so any kind's
// piece lines up with any other's in every slot: that is what makes a creature. Each piece is a picture
// (web/public/art/conveyor). A piece not fitted yet is the one the order asks for, pale and grey.
import type { CSSProperties, ReactNode } from 'react';
import { posAt } from '../core/minigames/engines/belt';
import type { ConveyorCreatureView, ConveyorTeamView, ConveyorToyView, ConveyorView } from '../core/minigames/conveyor/view';
import { kindAt, kindName, orderName, pieceName, stationName } from './conveyor';
import { PIECE_BOX } from './conveyorArt';

const NONE = -1;
/** The order the slots are drawn in (back to front): base, sides, body, top. */
const DRAW = [0, 2, 1, 3];
/** A slot's name in its picture's file. */
const SLOT_FILE = ['base', 'body', 'sides', 'top'];

/** Kind `kind`'s piece at station `slot`, in place on the skeleton (100 x 84: the top meets the body at y 30, the
 *  body the base at y 62, a side tucks behind the body's edge). Each piece is a picture the size of the whole
 *  skeleton (tools/art/conveyor_place.py), so any kind's piece sits right in any slot. `ghost`: pale and grey (the
 *  piece the order asks for, not fitted yet). */
export function ToyPiece({ kind, slot, ghost = false }: { kind: number; slot: number; ghost?: boolean }) {
  const k = kindAt(kind);
  if (!SLOT_FILE[slot]) return null;
  return <image className={`cv-piece${ghost ? ' cv-ghost' : ''}`} data-kind={k} data-slot={slot} href={`/art/conveyor/${k}-${SLOT_FILE[slot]}.webp`} x="0" y="0" width="100" height="84" />;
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

/** A piece's own box on the skeleton, for a picture of it alone. */
const boxOf = (kind: number, slot: number) => (PIECE_BOX[kindAt(kind)]?.[slot] ?? [0, 0, 100, 84]).join(' ');
/** One piece on its own, for a button. */
export function PieceIcon({ kind, slot }: { kind: number; slot: number }) {
  return <svg viewBox={boxOf(kind, slot)} className={`cv-piece-icon slot-${slot}`} aria-hidden><ToyPiece kind={kind} slot={slot} /></svg>;
}
/** A kind in a small picture (its top piece), for a tag. */
export function KindIcon({ kind }: { kind: number }) {
  return <svg viewBox={boxOf(kind, 3)} className="cv-kind-icon" aria-hidden><ToyPiece kind={kind} slot={3} /></svg>;
}

/** The pieces on a toy, said ("bear legs, base missing, ..."). */
const pieces = (fitted: number[], parts: number) => Array.from({ length: parts }, (_, k) => ((fitted[k] ?? NONE) === NONE ? `${stationName(k).toLowerCase()} missing` : pieceName(fitted[k], k).toLowerCase())).join(', ');
/** What a toy is and has, said (the drawing's label). */
const said = (kind: number, fitted: number[], parts: number) => `A ${kindName(kind).toLowerCase()}: ${pieces(fitted, parts)}`;

function Raccoon() {
  return (
    <svg viewBox="0 0 100 84" className="cv-toy stowaway" role="img" aria-label="A raccoon">
      <image href="/art/conveyor/raccoon.webp" x="0" y="0" width="100" height="84" />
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
