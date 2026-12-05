// "Look at your device": the one mark the shared screen uses whenever guests have something to do on their own
// screens (bid, vote, press Ready). The same glyph and the same rock every time, so the table learns it.
import type { ReactNode } from 'react';

export function DeviceCue({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <span className={`device-cue${className ? ` ${className}` : ''}`} data-testid="device-cue">
      <span className="device-glyph mo-nudge" aria-hidden><i /></span>
      <span className="device-cue-text">{children}</span>
    </span>
  );
}
