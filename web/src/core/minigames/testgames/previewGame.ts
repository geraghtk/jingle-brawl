// A game behind the server's switch (`preview`), for the tests of that switch only: Tap Race under another id,
// marked as a prototype, and able to settle a duel between two of a bigger table (the more taps wins). Not
// registered in the app; a test registers it.
import type { GameDefinition } from '../contracts';
import { tapRace } from './tapRace';

export const previewGame: GameDefinition<unknown, unknown, unknown> = {
  ...(tapRace as unknown as GameDefinition<unknown, unknown, unknown>),
  id: 'test_preview', label: 'Test Preview', emoji: '🧪', rules: 'Tap fast. A prototype.',
  canAlwaysResolve: () => ({ ok: true }),
  preview: true,
};
