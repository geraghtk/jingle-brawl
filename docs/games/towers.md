# Elf Snowball Chaos

Two teams defend ten presents each. Wind-up soldiers, mice and bears march from each tree to the other. A soldier or mouse steals one present and a bear steals two. The first tree left bare loses. At five minutes more presents wins. A tie goes to sudden death, then toys stopped and damage dealt.

## Controls

The phone is a controller with no map and no toys on it: everything to look at is on the shared screen. It has a thumb pad, three launchers, Big One and Send a bear, and says how many presents each tree has left.

- **Running.** Push the pad the way to go on the shared screen and hold it; let go to stand still. The arrow keys do the same on a laptop. At a fork the push chooses the branch lying that way (`steerTo` in `web/src/core/minigames/towerproto/view.ts`). A defender changing branch runs through a connecting junction. Teammates can pass each other. A runner may go only as far as the front (`front`), past the middle and short of the other team's fork: nobody stands where the other team's toys set out, and everybody can get home in time.
- **Throwing** is automatic, while running too. Snowball hits the leading toy in reach. Cannon does less to a toy and splashes a group. Frost does no damage itself: it halves the speed of toys in reach, and they take a tenth more from everyone. Changing launcher stops the throwing for 0.4 seconds.
- **Charge.** Stopping toys fills a charge (10: a soldier is worth 1, a mouse half, a bear 4). A full charge buys one of two things.
  - **Big One**: hits every toy near you and leaves them seeing stars for 2 seconds. A teammate's Big One on stunned toys hits three times as hard, and the shared screen says "Together!".
  - **Send a bear**: a bear a little quicker and softer than a wave's sets out for the other tree, with your name on it. Stopping a sent bear charges nobody.

## Characters

Six looks, in the team's colour. Everyone picks on the Ready screen, with one chosen already so nobody has to (`web/src/player/DefenderPick.tsx`); the phone remembers the pick for the next game. Teammates never wear the same one. A character has no effect on strength. The same picture is on the phone, on the shared screen under the player's name, and in the score panel.

Telling who is who on the shared screen:

- Defenders run on a footpath beside the road with snow between (`FOOTPATH` in `view.ts`). Where it is below the road it runs further out (`BELOW`), because a defender stands up from their feet. It is drawn only as far as its team may go.
- Defenders have a white edge and stand on a bright disc of their team's colour. Toys are smaller, on a dull shadow.
- People's names are large and in their team's colour; bots' are small and plain. For the first seconds each person's name is held up larger still.
- A ring goes out from a person's feet as they set off, so pushing the pad shows them who they are. The phone names their character.
- Name tags move apart when defenders stand close (`tagRows`).

## Waves and teams

The first wave sets out six seconds in, then a new one every six seconds, the same recipe for both teams. Each has soldiers, half of them mice too, and from the third every fourth wave has a bear. Toys get very slightly sturdier with each wave, and sturdier with more players a side. Where opposing toys meet they briefly bump before passing. The team that is behind charges faster.

The two duelists captain teams of up to four. An uneven team gets a bot. A simulated hand keeps to its own half, goes back for a toy that has got past everybody, and returns to its own post when it has nothing to do (`handOffers`). A larger party plays best of three with rotating crews. The shared mini-game runtime handles pause, reconnect, ending and party points.

## Numbers

All in `CLASH_PATHS` (`web/src/core/minigames/engines/paths.ts`). What stops what is a table pinned by a test (`web/src/sim/towerproto-matchups.ts`): one defender standing still stops a soldier but not a bear, even with a Big One, and two Big Ones together stop a bear at any wave. `npm run analyze:towers` measures lengths, the first and the sixth present to go, Big Ones and how many land together; `npm run test:balance` holds them in range.

## Implementation

The server advances movement and attacks in fixed steps in `web/src/core/minigames/engines/paths.ts`. The game definition, valid actions and bot decisions live in `web/src/core/minigames/towerproto/towerproto.ts`. The phone and shared screen use the same map geometry in `web/src/core/minigames/towerproto/view.ts`. Regenerate the twelve defender sprites with Blender in background mode using `tools/art/village/defenders.py`. The script renders the Snowboard Cross characters in their rest poses without boards.

## The maps

Nine village maps, eight with forks; a game picks one from its seed.
