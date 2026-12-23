// The wrapped gift (a box with a ribbon and bow) and the Naughty Level's words, the same on the console, the TV and
// the phone. Each page's CSS dresses `.f6-gift` its own way, so the classes stay; this only owns the markup.
import type { CSSProperties } from 'react';

/** A gift's Naughty Level as a whole number, as high as it goes. */
export const naughtyOf = (level?: number | null) => Math.max(0, Math.floor(level ?? 0));

/** A gift's Naughty Level in words, the same on every screen (a row of dots stopped at five and nobody could read it). */
export const naughtyWord = (level?: number | null) => (naughtyOf(level) ? `Naughty ${naughtyOf(level)}` : 'Not naughty yet');
/** What challenging for it costs, beside the level: the reason the level matters. */
export const challengeWord = (cost: number) => (cost > 0 ? `costs ${cost} to challenge` : 'free to challenge');
/** Both, on one line. */
export function NaughtyLine({ level, cost }: { level?: number | null; cost: number }) {
  return <>{naughtyWord(level)} · {challengeWord(cost)}</>;
}

export function GiftBox({ color, mini, tag = 'div', className = '', style, id, hidden }: {
  /** The box's colour (`--gift-color`). */
  color: string;
  /** The small box lists and phones use. */
  mini?: boolean;
  tag?: 'div' | 'span';
  /** More classes (the TV adds its own). */
  className?: string;
  /** More custom properties (the TV sets its size in `--gift`). */
  style?: CSSProperties;
  id?: string;
  /** Decorative: hidden from screen readers. */
  hidden?: boolean;
}) {
  const Tag = tag;
  return (
    <Tag className={`f6-gift${mini ? ' mini' : ''}${className ? ` ${className}` : ''}`} id={id} aria-hidden={hidden ? true : undefined}
      style={{ ['--gift-color' as string]: color, ...style }}>
      <span className="ribbon-v" /><span className="ribbon-h" /><span className="bow" />
    </Tag>
  );
}
