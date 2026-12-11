// How long one go of each game on phones lasts: Setup's game cards say it (web/src/host/Setup.tsx).
import type { DuelApp } from './duelgame';

/** In seconds: the middle game of a simulated family table (`npm run analyze:game -- <id> --table family`),
 *  and the fixed clocks of the others. */
export const ABOUT_SECS: Record<string, number> = {
  whack_elf: 27, sketch_off: 97, draw_off: 110,
  pass_the_gremlin: 82, reindeer_ring_toss: 45, gift_conveyor: 99, nutcracker_knockout: 97, mecha_santa: 90, elf_tower_wars: 105,
  north_pole_snowboard_cross: 390,   // the knockout for six riders (two at the table: one race, about a minute)
};
/** The length a game's card says ('' for a game with no measure). */
export function aboutLength(app: DuelApp): string {
  const secs = ABOUT_SECS[app];
  if (!secs) return '';
  if (secs < 40) return 'Under a minute';
  const minutes = Math.round(secs / 60);
  return minutes === 1 ? 'About 1 minute' : `About ${minutes} minutes`;
}
