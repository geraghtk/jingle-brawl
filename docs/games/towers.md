# Elf Tower Wars

Two teams defend ten presents each. Wind-up soldiers, mice and bears march from each tree to the other. A soldier or mouse steals one present and a bear steals three. The first tree left bare loses. At five minutes more presents wins. A tie goes to sudden death, then toys stopped and damage dealt.

## Controls

Each player starts with a distinct full-body defender on their team. Choose character on the phone offers six looks. A suggested character fills each seat. Choosing one reserves it for that player and reassigns any unclaimed suggestion on the same team. Players can change to an available character during the game. Character has no effect on strength. The same picture appears on the phone, on the street with the player's name and in the shared score panel.

Tap the winding road on the phone to run there. Both ends and either branch are reachable. At a fork a defender changing sides runs through a connecting junction. Teammates can pass each other. The phone marks your defender, destination and incoming toys. A defender keeps throwing while moving. Snowball hits the leading toy in reach, Cannon splashes a group, and Frost slows enemies for teammates. Changing projectile briefly interrupts throwing.

## Waves and teams

The first wave sets out eight seconds in, then a new wave every nine seconds. Both teams get the same seeded recipe. The first two waves introduce soldiers, the third can introduce mice, and every fourth wave includes a bear. Enemies become sturdier with each wave. Where opposing toys meet they briefly bump before passing.

The two duelists captain teams of up to four. An uneven team gets a bot. A larger party plays best of three with rotating crews. The shared mini-game runtime handles pause, reconnect, ending and party points.

## Implementation

The server advances movement and attacks in fixed steps in `web/src/core/minigames/engines/paths.ts`. The game definition, valid actions and bot decisions live in `web/src/core/minigames/towerproto/towerproto.ts`. The phone and shared screen use the same map geometry in `web/src/core/minigames/towerproto/view.ts`. Regenerate the six defender sprites with Blender in background mode using `tools/art/village/defenders.py`. The script renders the Snowboard Cross characters in their rest poses without boards.
