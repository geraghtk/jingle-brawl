// The bar that says what this device is waiting for its owner to do (call the duel, vote for a drawing). It lands
// with a slam and a buzz, then keeps rocking until the thing is done and the bar goes.
import { useEffect } from 'react';
import type { ReactNode } from 'react';
import { buzz } from '../ui/sound';

/** The buzz a prompt arrives with: two short taps. */
export const ASK_BUZZ = [60, 40, 60];

export function AskBar({ children, testid }: { children: ReactNode; testid: string }) {
  useEffect(() => { buzz(ASK_BUZZ); }, []);
  return (
    <div className="ask-land mo-slam">
      <div className="callit-ask mo-nudge" role="status" data-testid={testid}>{children}</div>
    </div>
  );
}
