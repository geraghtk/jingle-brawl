// When a mini-game's start sound plays: once, as the instructions (or "Now for real") give way to the game.
// A game's TV stage is mounted under the Briefing, so a stage that sounded its start on its first render
// (Mecha Santa and Elf Snowball Chaos did) played it as the instructions appeared, and again at "Now for real"
// (the real game is a new stage), never at the start itself (Kevin, 2026-11-28). The start is the room's
// lifecycle turning from `briefing` to `active`; ArenaStage plays it then, for every game but these.
import type { MomentId } from './sfx';

/** Games whose stage opens with a sound of its own at its own moment (the boxing bell for round 1). */
export const OWN_START = new Set(['nutcracker_knockout']);

/** The shared start sound for a game, or null when its stage makes its own. */
export const startCueFor = (gameId: string): MomentId | null => (OWN_START.has(gameId) ? null : 'game.go');

/** True as a game goes from its instructions to running: the moment it really starts. */
export const startsNow = (before: string | undefined, now: string | undefined): boolean => before === 'briefing' && now === 'active';
