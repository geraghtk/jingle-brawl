// The TV and a phone in words (for simulated guests): a running phone game is told by its own name. It used to call
// every one of them "Pass the Gremlin" (found in the 2026-11-27 sweep).
import { describe, expect, it } from 'vitest';
import { getDef } from './minigames/registry';
import { phoneScreen, tvScreen } from './screens';
import { NOW, table } from './testkit';
import type { Game } from './types';

const arena = (gameId: string): Game => ({
  ...table(2),
  currentTurn: { phase: 'minigame_arena', challengerId: 'p1', defenderId: 'p2', giftId: 'g1' },
  arenaView: { instanceId: 'i1', gameId, mode: 'direct_duel', lifecycle: 'running', stateVersion: 1, participants: ['p1', 'p2'], view: { stage: 'fight' } },
} as unknown as Game);

describe('screens in words: the running phone game', () => {
  it('Nutcracker Knockout is called by its name on the TV and the phones, not Pass the Gremlin', () => {
    const label = getDef('nutcracker_knockout')!.label;
    expect(tvScreen(arena('nutcracker_knockout'), NOW).title).toBe(label);
    expect(phoneScreen(arena('nutcracker_knockout'), 'p1', NOW).title).toBe(label);
    expect(tvScreen(arena('nutcracker_knockout'), NOW).title).not.toMatch(/Gremlin/);
  });
});
