// How to play each duel played in the room: a card a host can open from Setup (web/src/host/Setup.tsx). The one
// line under a game's name says how it is won (remote.ts `how`); this is the rest: how to set it up and play it,
// in two or three steps, and the win said in full. A game the host adds has no card (its line is the host's own).
import { MORE_ROOM_GAMES, ROOM_GAMES, ROOM_IDEAS } from './remote';
import type { Settings } from '../types';

export interface RoomHowTo { steps: string[]; won: string }

export const ROOM_HOW_TO: Record<string, RoomHowTo> = {
  'Rock, Paper, Scissors': { steps: ['Face each other with one fist out.', 'Count "rock, paper, scissors, shoot" and throw your shape on "shoot".', 'Rock beats scissors, scissors beat paper, paper beats rock. The same shape twice is thrown again.'], won: 'The first to win two throws.' },
  'Thumb War': { steps: ['Hook the fingers of your right hands together, thumbs up.', 'Chant "one, two, three, four, I declare a thumb war", crossing thumbs on each count.', 'Trap the other thumb under yours. Elbows stay off the table.'], won: 'Hold their thumb down for a count of three.' },
  'Staring Contest': { steps: ['Sit face to face, about an arm apart.', 'The host counts down from three, then both stare.', 'No hands near a face and no touching. Pulling faces is fair.'], won: 'The first to blink, look away or laugh loses.' },
  'Odds & Evens': { steps: ['One duellist takes odds, the other evens.', 'On "one, two, three, shoot", each holds out one to five fingers.', 'Add the fingers together.'], won: 'An odd total is a point for odds, an even one for evens. First to two points.' },
  'Arm Wrestle': { steps: ['Sit across a table and grip right hands, elbows on the table.', 'The host holds both hands level and lets go on "go".', 'Elbows stay down and the other hand stays off the table.'], won: 'Press the back of their hand to the table.' },
  'Rhyme Battle': { steps: ['The host gives a word, such as "sleigh".', 'Take turns saying a line that ends on a rhyme for it.', 'No rhyme twice, and about five seconds to answer.'], won: 'The first to stall, repeat a rhyme or miss one loses.' },
  'Tongue Twister': { steps: ['The host picks a twister, such as "Seven Santas sang silly songs".', 'Take turns saying it three times, fast.', 'The room listens for a slip.'], won: 'The first to fluff it loses. Both clean? Go again, faster.' },
  'Dance-Off': { steps: ['The host plays a song.', 'Each duellist dances for ten seconds, one after the other.', 'The room cheers for each in turn.'], won: 'The louder cheer wins, and the host calls it.' },
  'Trivia Showdown': { steps: ['The host asks a question out loud.', 'Shout the answer as soon as you know it.', 'A wrong answer gives the other duellist a free guess.'], won: 'The first right answer wins.' },
  'Paper Plane Throw': { steps: ['Each folds a plane from one sheet of paper. Two minutes at most.', 'Stand on the same line.', 'One throw each.'], won: 'The plane that lands furthest from the line wins.' },
  'Cup Stack': { steps: ['Each starts with six cups in one stack.', 'On "go", build a pyramid: three cups, then two, then one.', 'Then take it down into one stack again.'], won: 'The first back to a single stack wins.' },
  'Cookie Face': { steps: ['Sit down, tip your head back and put a biscuit on your forehead.', 'On "go", work it down to your mouth using only your face.', 'No hands. If it falls, start again from the forehead.'], won: 'The first to eat the biscuit wins.' },
  'Candy Cane Hook': { steps: ['Put a pile of candy canes on the table between you.', 'Hold one cane in your teeth, hook down.', 'Hook canes off the pile and lift them clear. No hands.'], won: 'The most canes hooked in one minute wins.' },
  'Wrap It': { steps: ['Each gets a box, paper and tape, and puts on mittens.', 'On "go", wrap the box. Two minutes.', 'Hold both parcels up for the room.'], won: 'The room picks the neater parcel.' },
  'Magnetic Soccer': { steps: ['Lay the rope in a ring on the table and share the magnets out evenly.', 'Take turns placing one magnet inside the ring.', 'If any magnets snap together on your turn, you take every one in that clump.'], won: 'The first to place all their magnets wins.' },
  'Robot Rumble': { steps: ['Take a controller each and stand the robots face to face on a table or the floor.', 'On "go", drive in and swing.', 'A round ends when a hit pops the other robot. Reset it and go again.'], won: 'The first to win two rounds wins.' },
  'One-Minute Challenge': { steps: ['Somebody not duelling draws a card from the box and reads it out.', 'Set out what the card asks for. Both do the challenge, together or in turn as the card says.', 'One minute on the clock.'], won: 'Whoever does the challenge best, or first, wins. A draw means another card.' },
  'Antler Ring Toss': { steps: ['A helper puts the antlers on and stands a few steps away.', 'Take turns throwing five rings each.', 'The helper stands still: no ducking under a ring to catch it.'], won: 'The most rings on the antlers wins.' },
  'Sock in the Stocking': { steps: ['Hang a stocking, or stand a bucket, a few steps away.', 'Take turns throwing five rolled socks each.', 'Feet stay behind the line.'], won: 'The most in wins. Level? One more sock each.' },
  'Snowball in a Cup': { steps: ['Stand a cup on the table.', 'Take turns bouncing five ping-pong balls each.', 'A ball must bounce once on the table before it goes in.'], won: 'The most in the cup wins.' },
  'Speed Block Tower': { steps: ['Build the tower of blocks.', 'Take turns pulling one block out and putting it on top.', 'Five seconds a turn, and one hand only.'], won: 'Whoever topples the tower loses.' },
  'Wobbly Tower': { steps: ['Put something that rocks on the table: a book on a ball will do.', 'Take turns adding one block on top.', 'Once you let go, the block stays where it is.'], won: 'Whoever knocks it over loses.' },
  'Balance Tower': { steps: ['Set the balance base on the table.', 'Take turns: draw a card, find the block it shows and add it to the tower.', 'Once you let go, the block stays where it is.'], won: 'Whoever knocks the tower over loses.' },
  'Card House': { steps: ['Each gets a pack of cards and a flat bit of table.', 'On "go", build upwards. One minute.', 'Hands off when the minute is up.'], won: 'The taller house still standing wins.' },
  'Tiny Puzzle Race': { steps: ['Each gets the same small puzzle, pieces face down.', 'On "go", turn them over and build.', 'No help from the room.'], won: 'The first to finish wins.' },
  'Untangle the Lights': { steps: ['Tangle two strings of lights about as badly as each other.', 'On "go", untangle yours.', 'No scissors, and no pulling a plug off.'], won: 'The first to lay theirs out in a straight line wins.' },
  'Sweet Sort': { steps: ['Each gets a bowl of mixed sweets.', 'On "go", sort them into piles by colour.', 'One hand only, and no eating until it is over.'], won: 'The first with tidy piles wins.' },
  'Tail Hook': { steps: ['Each ties a tail to their belt: a hook or a candy cane on a string.', 'Scatter rings on the floor.', 'Hook the rings with your tail. No hands.'], won: 'The most rings hooked in one minute wins.' },
  'Snowman Roll': { steps: ['Each picks a helper and takes a roll of paper.', 'On "go", wrap the helper up as a snowman. Two minutes.', 'The helper stands still and does not help.'], won: 'The room picks the better snowman.' },
};

/** Every room game Setup offers, by name (a host's own are not among them). */
export const OFFERED_ROOM_GAMES = [...ROOM_GAMES, ...MORE_ROOM_GAMES, ...ROOM_IDEAS].map((g) => g.name);

/** A room duel's steps for the shared screen. None for a game the host wrote a line of their own for: theirs may be
 *  another game by the same name. */
export function roomGameSteps(s: Settings | undefined, name: string): string[] | undefined {
  const key = name.trim().toLowerCase();
  if (Object.values(s?.roomGames || {}).some((g) => g?.name?.trim().toLowerCase() === key)) return undefined;
  return Object.entries(ROOM_HOW_TO).find(([n]) => n.toLowerCase() === key)?.[1].steps;
}
