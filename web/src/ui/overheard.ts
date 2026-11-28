// Overheard at the gift pile while the next gift waits. The room code picks the order the lines come in
// (ui/quips/pick.ts) and each gift opened moves on to the next, so the shared screen and the console agree
// and a night does not hear one twice.
import { OVERHEARD_LINES } from './quips/mascotPools';
import { quip } from './quips/pick';

/** The line for this moment (`_bag`, the players still in the bag, is kept for callers: the steps do not need it): `wrapped` (gifts not yet opened) goes down by one each turn, so its negative steps the list on by one. */
export const overheardFor = (room: string, wrapped: number, _bag = 0) => quip(OVERHEARD_LINES, `${room}|overheard`, -wrapped);
