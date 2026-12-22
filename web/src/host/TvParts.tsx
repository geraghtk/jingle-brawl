// The pieces the TV's main-game scenes are built from (host/TvStage.tsx, host/TvScenes.tsx): a name set
// as big as fits, an avatar and a gift box sized in the picture's own unit, the players' rail.
import { useEffect, useState } from 'react';
import type { CSSProperties, ReactNode } from 'react';
import type { Gift, PlayerId } from '../core/types';
import { chipWord, nameOf } from '../core/names';
import { Avatar, avatarColor } from '../ui/avatar';
import { GiftBox as GiftBoxArt, NaughtyDots, naughtyOf } from '../ui/GiftBox';
import { breakable, fitRow, fitText, PIC_W, railShape, railWidths } from '../ui/tvLayout';
import { useHost } from './HostContext';
import { leaderOf } from '../core/standings';
import { Icon } from '../ui/icons';

/** n hundredths of the picture's height, as a CSS length. */
export const u = (n: number) => `calc(var(--tvu) * ${n})`;
export const vars = (o: Record<string, string | number>) => o as CSSProperties;

export { chipWord, nameOf };

/** Text set as big as fits its box: it shrinks, then wraps between words; it never breaks a word or leaves the box. */
/** How wide the TV's picture is, in its own unit: 16:9 (`PIC_W`) or wider, when the window is wider (the picture fills the
 *  window's width: grids laid out in the unit get the extra room instead of leaving it empty). */
export function usePicWidth(): number {
  const read = () => (typeof window === 'undefined' ? PIC_W : Math.max(PIC_W, (window.innerWidth / Math.max(1, window.innerHeight)) * 100));
  const [w, setW] = useState(read);
  useEffect(() => { const on = () => setW(read()); window.addEventListener('resize', on); return () => window.removeEventListener('resize', on); }, []);
  return w;
}

export function Fit({ text, width, max, min, lines = 1, upper = false, className = '', testid, id, row, rowWidth, boxH }: {
  text: string; width: number; max: number; min: number; lines?: number; upper?: boolean; className?: string; testid?: string; id?: string;
  /** Every text of the row this one is in: they are all set at the size the hardest needs (`fitRow`). */
  row?: string[];
  /** The width the row is fitted at, when this box is wider than the others (a grown rail tile). */
  rowWidth?: number;
  /** A one-line box's fixed height (u): a name too long for one line at a fair size may break once (at a space or a
   *  hyphen) into two lines in the same height, instead of being set tiny (Kevin's TV review, 2026-11-27). */
  boxH?: number;
}) {
  const shown = upper ? text.toUpperCase() : text;
  const own = fitText(shown, { width, max, min, maxLines: lines, upper });
  const rowSize = row ? fitRow(row, { width: rowWidth ?? width, max, min, maxLines: lines, upper }) : own.size;
  const f = { ...own, size: Math.min(own.size, rowSize) };
  const two = boxH && lines === 1 && own.size < rowSize && breakable(shown).length > 1
    ? fitText(shown, { width, max: Math.min(rowSize, boxH / 2.3), min, maxLines: 2, upper }) : null;
  if (two && !two.tight && two.size > own.size + 0.2) {
    return (
      <div id={id} data-testid={testid} className={`tvs-fit two ${className}`}
        style={{ fontSize: u(two.size), maxWidth: u(width), lineHeight: u(boxH! / 2), whiteSpace: 'normal', WebkitLineClamp: 2 }}>{shown}</div>
    );
  }
  return (
    <div id={id} data-testid={testid} className={`tvs-fit${f.tight ? ' tight' : ''} ${className}`}
      style={{ fontSize: u(f.size), maxWidth: u(width), WebkitLineClamp: lines }}>{shown}</div>
  );
}

export function Av({ id, size, className = '' }: { id?: PlayerId | null; size: number; className?: string }) {
  const { game } = useHost();
  const p = id ? game.players?.[id] : undefined;
  return <span className={`tvs-av ${className}`} style={vars({ '--av': u(size) })}><Avatar name={p?.name || '?'} avatar={p?.avatar} /></span>;
}

export function GiftBox({ name, size, color }: { name?: string; size: number; color?: string }) {
  return (
    <GiftBoxArt className="tvs-gift" color={color ?? avatarColor(name || 'gift')} style={vars({ '--gift': u(size) })} />
  );
}

export const Naughty = ({ level }: { level?: number }) => {
  const n = naughtyOf(level);
  return <span className="tvs-naughty" aria-label={`Naughty level ${n}`}>NAUGHTY <i><NaughtyDots level={n} /></i></span>;
};

/** A line that says who the table is waiting for. */
export const Wait = ({ children }: { children: ReactNode }) => <div className="tvs-wait mo-up"><span className="tvs-wait-dot" />{children}</div>;

/** A few gifts as tiles (who holds each): the targets of a reprisal or a steal, the Misfit pile. */
export function GiftTiles({ gifts, max = 6 }: { gifts: [string, Gift][]; max?: number }) {
  const { game } = useHost();
  if (!gifts.length) return null;
  const shown = gifts.slice(0, gifts.length > max ? max - 1 : max);
  return (
    <div className="tvs-gifts">
      {shown.map(([id, g], i) => (
        <div key={id} className="tvs-gifttile mo-pop" style={vars({ '--i': i })}>
          <GiftBox name={g.name} size={6} />
          <div className="tvs-gifttile-txt">
            <Fit text={g.name} width={36} max={2.7} min={1.7} lines={2} className="tvs-gifttile-name" />
            <div className="tvs-gifttile-owner">{g.ownerId === 'misfit' ? 'Misfit pile' : nameOf(game, g.ownerId)}</div>
          </div>
        </div>
      ))}
      {gifts.length > shown.length && <div className="tvs-gifttile more">+{gifts.length - shown.length} more</div>}
    </div>
  );
}

/** Everyone at the table along the bottom: who holds what, their chips when chips are public, who the turn is about. */
export function Rail({ focus }: { focus: Set<PlayerId> }) {
  const { game, cfg } = useHost();
  const players = Object.entries(game.players || {});
  const picW = usePicWidth();   // (before the early return: hooks in the same order on every render)
  if (!players.length) return null;
  const shape = railShape(players.length, picW - 6);
  const av = shape.compact ? 5 : Math.min(8, shape.tileW * 0.32);
  const chips = !!cfg.publicChips;
  const chrome = av + (shape.compact ? 3.4 : 4.4);
  const textW = shape.tileW - chrome;
  const names = players.map(([, p]) => p.name);
  const nameMax = shape.compact ? 2.2 : 2.6;
  // one row: a long name's tile takes some of the rail's spare room, so it is set at the row's size (railWidths)
  const widths = shape.compact ? null
    : railWidths(names, { width: picW - 6, tileW: shape.tileW, chrome, gap: 1.2, size: fitRow(names, { width: textW, max: nameMax, min: 1.1 }) });
  const cols = widths ? { gridTemplateColumns: widths.map(u).join(' ') } : {};
  // who leads on Party Score, for the whole game: a tab on their seat (nobody until somebody has a point)
  const lead = game.phase === 'ended' ? null : leaderOf(game);
  return (
    <footer className={`tvs-rail${shape.compact ? ' compact' : ''}`} id="players-grid" style={{ ...vars({ '--cols': shape.cols, '--tile': u(shape.tileW) }), ...cols }}>
      {players.map(([id, p], i) => {
        const gift = p.giftId ? game.gifts?.[p.giftId]?.name || 'A gift' : null;
        return (
          <div key={id} className={`tvs-seat${focus.has(id) ? ' on' : ''}${gift ? ' has' : ''}${lead?.ids.includes(id) ? ' lead' : ''}`} data-player-id={id}>
            {lead?.ids.includes(id) && <span className="tvs-seat-lead" data-testid="tv-leader"><Icon name="goat" /> {lead.ids.length > 1 ? 'Joint lead' : 'In the lead'} <b className="f6-num">{lead.score}</b></span>}
            <Av id={id} size={av} />
            <div className="tvs-seat-txt">
              <Fit text={p.name} row={names} width={widths ? widths[i] - chrome : textW} rowWidth={textW} max={nameMax} min={1.1} lines={1} className="tvs-seat-name" />
              <div className="tvs-seat-sub">
                {chips && typeof p.chips === 'number' && <span className="tvs-seat-chips f6-num"><span className="f6-coin" />{p.chips}</span>}
                {(gift || !chips) && <span className="tvs-seat-gift">{gift ?? 'In the bag'}</span>}
              </div>
            </div>
          </div>
        );
      })}
    </footer>
  );
}
