import { createContext, useContext } from 'react';
import type { ReactNode } from 'react';
import { createPortal } from 'react-dom';

export const BannerSlot = createContext<HTMLElement | null>(null);

/** Keep the clock in the header's flow even when the game has a positioned playfield. */
export function ArenaBanner({ children }: { children: ReactNode }) {
  const slot = useContext(BannerSlot);
  return slot ? createPortal(children, slot) : children;
}
