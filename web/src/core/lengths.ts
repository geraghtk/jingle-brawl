// How long one go of each game on phones lasts: Setup's game cards say it (web/src/host/Setup.tsx).
import type { DuelApp } from './duelgame';

/** In seconds: the middle game of a simulated family table (`npm run analyze:game -- <id> --table family`),
 *  and the fixed clocks of the others. */
export const ABOUT_SECS: Record<string, number> = {
  whack_elf: 27, sketch_off: 97, draw_off: 110,
  pass_the_gremlin: 82, reindeer_ring_toss: 45, toy_workshop: 135, nutcracker_knockout: 97, mecha_santa: 90, elf_tower_wars: 105,
  north_pole_snowboard_cross: 390,   // the knockout for six riders (two at the table: one race, about a minute)
};
/** The same for a bonus round, where Pass the Gremlin plays on until one is left (its fuses and the beats between). */
export const bonusSecs = (app: string, players: number): number => {
  const n = Math.max(2, Math.min(8, players));
  return app === 'pass_the_gremlin' ? 60 + 12 * n + 4 * (n - 2) : ABOUT_SECS[app] ?? 90;
};
/** The length a game's card says ('' for a game with no measure). */
export function aboutLength(app: DuelApp): string {
  const secs = ABOUT_SECS[app];
  if (!secs) return '';
  if (secs < 40) return 'Under a minute';
  const minutes = Math.round(secs / 60);
  return minutes === 1 ? 'About 1 minute' : `About ${minutes} minutes`;
}

/** One line on each game on phones, as Setup's cards and an invitation say it (a game without one: the first
 *  sentence of its rules). */
export const GAME_LINE: Record<string, string> = {
  whack_elf: 'Everyone whacks elves, the best score wins',
  sketch_off: 'Everyone draws, everyone votes',
  draw_off: 'The two duellists draw, an AI critic judges',
  pass_the_gremlin: 'Hot potato with a puzzle to solve',
  reindeer_ring_toss: 'Flick rings onto the reindeer',
  toy_workshop: 'Two teams of elves fetch, build and load toys',
  nutcracker_knockout: 'The duellists box wind-up robots',
  mecha_santa: 'Each team drives one giant Santa',
  elf_tower_wars: 'Two teams of elves stop toys stealing presents',
  north_pole_snowboard_cross: 'Race down the hill: two teams ride a knockout',
};
