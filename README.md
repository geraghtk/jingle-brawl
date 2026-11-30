# YuleDuel

A real-time party game for a gift exchange. Guests bid Jingle Chips on opened gifts from their phones, duel for
them, and strike back with Grump's Gambits and Reindeer Reprisals. Duels are played in the room or as mini-games
on the phones, with the shared screen as the stage.

Three kinds of screen, one room server:

| Screen | Page | For |
|---|---|---|
| Host console | `host.html` | setting up, starting, judging a duel played in the room, fixing things |
| Shared screen | `tv.html?room=CODE` | the shared picture everyone watches; no controls |
| Phone | `player.html?room=CODE` | each guest's own game |

The host plays too: "Join as a player too" gives their phone two tabs, My game and Host.

Rules: [`rules.html`](web/public/rules.html), [`quick-reference.html`](web/public/quick-reference.html); the
source text is [`docs/RULES.md`](docs/RULES.md).

## Quick start

```bash
npm install
npm run dev          # the room server and the app, on :5173
```

Open http://localhost:5173/host.html, create a game, then join from the QR code (it carries this PC's Wi-Fi
address, so phones on the same Wi-Fi can join). Alone? Add bots on the lobby card and play a whole night, or open
the Game Lab to try one mini-game. Many players in one browser: `player.html?room=CODE&testId=1&name=Alice`.

## Tests

```bash
npm run test:unit    # the rules engine, the server, the screens' logic
npm run test:e2e     # Playwright: host, shared screen and phones on the real room server
```

See [`TESTING.md`](TESTING.md). Every fix and every new code path ships with a test.

## Game night

1. On a PC: `npm run build && npm start`. It prints its address on this Wi-Fi; on the host's phone open that address with `/host.html`, choose the settings,
   create the game, then **Join as a player too**.
2. On the screen the room will watch (a TV, laptop, projector or tablet) open the shared screen link from the console. Guests scan the join code and enter a name.
3. Press Start. From there the room runs the turn: it draws names, reveals bids and starts duels when both
   duellists are ready. The host judges a duel played in the room.
4. If a phone dies, the console's **A phone died?** card makes a link that seats that player on another phone.
   Every waiting step has a **Manual Override**, and the Admin tab edits chips and gifts and undoes the last duel.
5. A reloaded page goes straight back in. Rooms live in `rooms.db`; a restarted server picks them up.

| Symptom | Fix |
|---|---|
| Phones can't open the join link | same Wi-Fi as the PC? Is the firewall allowing Node on private networks? |
| "please reload: the game was updated" | the page is older than the server: reload it |
| AI Art Critic cannot be judged | give the console a key, or start the local critic ([`AI_ART_CRITIC.md`](AI_ART_CRITIC.md)) |

Hosting it online: [`DEPLOY.md`](DEPLOY.md). What a game keeps and for how long: `web/public/privacy.html`.

## Docs

| Read | For |
|---|---|
| [`CLAUDE.md`](CLAUDE.md) | the rules for changing code here; start with it |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | how the system fits together |
| [`docs/MINIGAMES.md`](docs/MINIGAMES.md), [`docs/games/`](docs/games) | the mini-game platform and a page per game |
| [`docs/DESIGN.md`](docs/DESIGN.md) | the look, motion, sound and how to check a screen |
| [`ROADMAP.md`](ROADMAP.md), [`CHANGELOG.md`](CHANGELOG.md) | what is open, and what was done |
| [`ECONOMICS.md`](ECONOMICS.md), [`agents/README.md`](agents/README.md) | the chip economy and the play-testing agents |
