---
name: trace-mechanic
description: "Trace a game mechanic end to end through the rules engine, the room server and the screens. Use when investigating how a feature works, debugging a cross-screen issue, or before changing a mechanic."
argument-hint: "[mechanic name, e.g. 'bidding', 'grump gambit', 'minigame', 'duel']"
allowed-tools: Read Grep Glob
model: sonnet
context: fork
agent: Explore
---

Trace the game mechanic "$ARGUMENTS" through the YuleDuel codebase. The rules live in `web/src/core/`
(pure, no DOM), the referee is the room server in `server/`, and the screens (`web/src/host/`,
`web/src/player/`, the TV) only send intents and draw the view they are sent. Follow it in this order,
reading each file at the place the mechanic touches it (use Grep for the mechanic's name, intent type
or setting first):

1. **The button.** Find where a screen presses it: `web/src/host/` (`TurnPanel.tsx`, `Sidebar.tsx`,
   `DuelModal.tsx`, `PartyPanel.tsx`) or `web/src/player/` (`BidPanel.tsx`, `StatusCard.tsx`,
   `PartyCard.tsx`). It calls `send({ type: ... })`; it never builds a plan (`core/boundary.test.ts`
   fails if a screen imports an action).
2. **The intent's shape.** `web/src/core/intents.ts`: `parseIntent` (the shape and bounds) and `dispatch`
   (who may send it; a host `admin_*` intent or a table offer).
3. **The offer and the perform case.** `web/src/core/table.ts`: `offers(game, who, now)` says who may
   press it and when; `perform(game, who, offer, ctx)` builds the plan. Anything not on that person's
   screen is refused.
4. **The action.** `web/src/core/actions.ts`, `duel.ts`, `admin.ts`, `voting.ts`, `party.ts` and
   `partyflow.ts`, `duelgame.ts`, or a mini-game under `web/src/core/minigames/` (`runtime.ts`, its
   `<game>/` folder). An action returns a `Plan` built with `Tx` (`tx.ts`); a chip-moving one claims a
   path first (`tx.claim`). Target helpers are in `rules.ts`; settings are read through `config()`
   in `settings.ts`.
5. **The commit.** `web/src/core/commit.ts` (`commitPlan`): claims, then the updates are applied.
6. **The room.** `server/src/room/actor.ts`: the intent arrives, is checked, dispatched and committed,
   saved, then the room's own follow-ups run: timers come from `hostAuto(game)` in
   `web/src/core/hostauto.ts` (reveal, duel start, wheel, in-app duel games, draw, end of the night),
   and bots from `core/botplay.ts`. Registry and tokens: `server/src/room/rooms.ts`; the wire types:
   `web/src/net/protocol.ts`.
7. **The projection.** `web/src/core/projection.ts` `projectGame(game, viewer)`: what each screen
   (phone, TV, console) is allowed to see (sealed bids, drawings, the host's own views). Then
   `core/diff.ts` sends only what changed.
8. **The screens that draw it.** The console (`host/TurnPanel.tsx`, `host/DuelModal.tsx`), the TV
   (`host/TvStage.tsx` `sceneOf` and `host/TvScenes.tsx`; mini-games `host/ArenaStage.tsx`), the phone
   (`player/StatusCard.tsx`, `player/GameScreen.tsx`). Shared text and helpers: `core/turn.ts`,
   `core/reveal.ts`, `core/names.ts`, `ui/notes.tsx`.
9. **The tests that pin it.** Unit: `web/src/core/*.test.ts` (and `web/src/core/minigames/**`),
   `server/src/room/*.test.ts`, the simulators in `web/src/sim/`. Browser: `e2e/*.spec.js` (see
   `TESTING.md`; `e2e/regressions.spec.js` for fixes).

Also note, where they apply: the settings that change the mechanic (`core/settings.ts` `DEFAULTS` and
`config()`), edge cases (ties, timeouts, a dropped phone, a bot in the seat), and the rule pages that
describe it (`docs/RULES.md`, `web/public/rules.html`, `web/public/quick-reference.html`).

## Output format

```
## [Mechanic] end-to-end trace

### Flow
1. Button: web/src/...:L### send({ type: 'x' })
2. Intent: web/src/core/intents.ts:L###
3. Offer / perform: web/src/core/table.ts:L###
4. Action and plan: web/src/core/<file>.ts:L### (paths written, chips moved, claims)
5. Room: server/src/room/actor.ts:L### (timers from hostauto: key)
6. Projection: what each of phone / TV / console sees
7. Screens: file:L### per screen
8. Tests: files

### Settings
- `settings.x`: what it changes

### Edge cases
- [scenario]: how it is handled (file:L###)
```
