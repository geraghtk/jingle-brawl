/** The two-sided bar over a team mini-game's picture (Mecha Santa, Elf Snowball Chaos, Knockout): a panel for each side with the clock
 *  between. Each game passes its own middle; the look is `.ah-*` in arena.css (`px` for a screen sized in pixels, else cqh). */
import type { CSSProperties, ReactNode } from 'react';

const cx = (...parts: (string | false | null | undefined)[]) => parts.filter(Boolean).join(' ');

export function ArenaHud({ className, px, children }: { className?: string; px?: boolean; children: ReactNode }) {
  return <div className={cx('ah-hud', px && 'ah-px', className)}>{children}</div>;
}

/** One side's panel. `color` is `--team`; a game that reads another variable too passes it in `style`. */
export function TeamPanel({ side, color, won, lost, testId, className, px, style, children }: {
  side: 'left' | 'right'; color: string; won?: boolean; lost?: boolean; testId?: string; className?: string; px?: boolean; style?: CSSProperties; children: ReactNode;
}) {
  return (
    <div className={cx('ah-team', side, won && 'won', lost && 'lost', px && 'ah-px', className)} style={{ ['--team' as string]: color, ...style }} data-testid={testId}>
      {children}
    </div>
  );
}

/** The clock: a label, whatever the game puts under it (`children`), the seconds (none when `secs` is null) and `after`. */
export function ArenaClock({ label, secs, hurryAt = 10, testId, labelTestId, className, labelClass, px, children, after }: {
  label: ReactNode; secs?: number | null; hurryAt?: number; testId?: string; labelTestId?: string; className?: string; labelClass?: string; px?: boolean; children?: ReactNode; after?: ReactNode;
}) {
  return (
    <div className={cx('ah-clock', px && 'ah-px', className)} data-testid={testId}>
      <span className={cx('ah-clock-label', labelClass)} data-testid={labelTestId}>{label}</span>
      {children}
      {secs != null && <span className={cx('ah-secs', secs <= hurryAt && 'hurry')}>{secs}</span>}
      {after}
    </div>
  );
}
