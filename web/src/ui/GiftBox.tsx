// The wrapped gift (a box with a ribbon and bow) and the Naughty dots, drawn the same way on the console, the TV and
// the phone. Each page's CSS dresses `.f6-gift` its own way, so the classes stay; this only owns the markup.
import type { CSSProperties } from 'react';

/** A gift's Naughty level as a whole number from 0 to 5 (what the dots can show). */
export const naughtyOf = (level?: number | null) => Math.max(0, Math.min(5, Math.floor(level ?? 0)));

/** The dots as text: filled for the level, hollow for the rest of five. */
export const naughtyDots = (level?: number | null) => {
  const n = naughtyOf(level);
  return '●'.repeat(n) + '○'.repeat(5 - n);
};

/** Just the dots (the caller's own element and label go around them). */
export function NaughtyDots({ level }: { level?: number | null }) {
  return <>{naughtyDots(level)}</>;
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
