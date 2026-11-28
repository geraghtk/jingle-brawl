// Overheard at the gift pile while the next gift waits (the room code picks where the list starts)
export const OVERHEARD = [
  '“Oh no. A scented candle. Again.”',
  '“I can hear it ticking. That\'s normal, right?”',
  '“Whoever wrapped this used an entire roll of tape.”',
  '“It\'s either socks or a lawsuit.”',
  '“Re-gifted? That\'s MY handwriting on the tag.”',
  '“It\'s soft. Please don\'t be socks. Please be socks.”',
  '“Why is it heavy? Why is it sloshing?”',
  '“That\'s a mug. I can spot a mug through three layers of paper.”',
  '“The tag just says \'To: Whoever\'. Very personal.”',
  '“Somebody wrapped a shoebox. The question is what\'s IN the shoebox.”',
  '“I spent exactly the limit. To the cent. Did anyone else?”',
  '“That bow is doing a LOT of heavy lifting.”',
  '“It\'s shaped like a book. It\'s always shaped like a book.”',
  '“A gift bag with one sad tissue. Somebody gave up.”',
  '“I wrapped mine in the comics section. It\'s called style.”',
  '“If it\'s another bath set, I\'m moving to the North Pole.”',
  '“Is that a fruitcake? Nobody has ever eaten a fruitcake.”',
  '“I\'m bidding three chips and pretending I don\'t want it.”',
  '“If it beeps, I\'m out.”',
  '“There\'s a gift receipt taped to the outside. Subtle.”',
  '“I brought the candle. Please act surprised.”',
];
export const roomSeed = (room: string) => [...room].reduce((sum, c) => sum + c.charCodeAt(0), 0);

/** The line for this moment: the room code picks where the list starts, the gifts left and players in the bag move it on. */
export const overheardFor = (room: string, wrapped: number, bag: number) => OVERHEARD[(roomSeed(room) + wrapped + bag) % OVERHEARD.length];
