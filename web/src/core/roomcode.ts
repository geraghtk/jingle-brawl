// A room's code: what a guest types to join and what the shared screen shows. Six characters from an alphabet
// with no 0/O or 1/I (it is read off a screen across the room): about a billion codes, so a code cannot be
// found by guessing at the rate the server allows.
export const CODE_LEN = 6;
export const CODE_CHARS = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';

/** A code as typed, tidied: letters and digits, upper case, no longer than a code. */
export function cleanCode(raw: string): string {
  return raw.replace(/[^a-z0-9]/gi, '').toUpperCase().slice(0, CODE_LEN);
}

/** Has the whole code been typed? */
export const isCode = (raw: string) => cleanCode(raw).length === CODE_LEN && cleanCode(raw) === raw.trim().toUpperCase();

/** A new code, from a function that picks a whole number below `n`. */
export function newCode(pick: (n: number) => number): string {
  return Array.from({ length: CODE_LEN }, () => CODE_CHARS[pick(CODE_CHARS.length)]).join('');
}
