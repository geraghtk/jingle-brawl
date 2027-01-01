# AI Art Critic

AI Art Critic is an in-app duel game: the two duelists draw the same prompt, on their phones or on paper, and an AI art critic scores both drawings. The higher score wins the duel. Nobody else plays; the room watches on the TV.

## How it plays

The game is a `DrawOff` on `game.minigame` (`web/src/core/drawoff.ts`) while the turn is in `minigame_draw_off`. It is neither a runtime mini-game nor a party game: it has its own small state machine.

| Phase | What happens | Ends when |
|---|---|---|
| `consent` | Only when the drawing would leave the server (`sentTo`: the critic's id, from `settings.aiCriticBackend`, `criticCompany`; with the operator's endpoint also `sentToName`). Each duellist's phone asks (`consentAsk`): "An AI at <company> will look at your drawing to judge this duel. Your name is not sent."; for OpenRouter, that it passes the drawing to the model's maker; for the operator's endpoint, its name. Draw or I'd rather not (`drawoff_consent` `{ ok }`). No clock runs. A bot has always said yes; a phone that is away is not waited for. The shared screen and the console say "Waiting for <name> to agree"; the host has Start without waiting (`drawoff_go`). | Everyone here has said yes (`drawOffConsent`), or the host's `drawoff_go`; then `prompt_reveal` starts from that moment. A no ends the game at once (below). |
| `prompt_reveal` | The prompt shows on every screen. | `promptRevealEndTime`, then `startDrawing`. |
| `drawing` | Both duelists draw and press Submit. The room watches both drawings grow on the shared screen and the console: each phone sends its pad so far every 1.2 s (`sketch_live`, `drawOffLive`, into `live`), which the projection gives to no phone and which never goes to the critic. | Both drawings are in, or the clock plus `DRAW_GRACE_MS`; then `startJudging`. |
| `photo` | On paper only: pens down, and each phone photographs its page. | Both photos are in (`startJudging`), or `photoEndTime` (`photoMissing`: nobody wins by default, the host picks). |
| `judging` | The room server asks the critic to score each drawing and write a verdict. Until it answers, the shared screen, the console and the phones say what it is doing, a new line every 3.5 s from `judgingStartedAt` (`criticLine`, `web/src/ui/quips/pick.ts`): reviewing, contemplating, critiquing, with a line of the `drawOffJudging` pool after each. | The critic answers or fails; then `judged`. |
| `stuck` | The critic could not judge. Both drawings are kept while the host acts on the console. | A new key that works or "Try again" (`judgeAgain`, back to `judging`), "I'll pick the winner", or `stuckUntil` (`hostPicksInstead`). |
| `results` | Scores, critiques and the verdict show, whole, at the biggest size that fits (`fitBlock`). | With a winner: the host or a duellist presses Continue (`complete_drawoff`), or `resultsEndTime`; then `completeDrawOff` returns to the duel. |

The timers are `hostAuto` steps (`web/src/core/hostauto.ts`). Judging is the one step the room server does itself (`maybeJudge` in `server/src/room/actor.ts`), because it calls the network.

**On paper.** `settings.criticDraw` is `phone` or `paper`; Setup goes with the fights (paper when they are in person) unless the host says. A Draw Off with `paper` set differs so:

- With fights in the room it is one of the room's fights and takes its turn with them (`duelOptions`, `onPaper`). On the phones it never comes up there. With a bot in the duel it is played on the phones.
- Each duellist is asked first whoever the critic is, as they need a page and a pen: one press says they have both and, with a company as the critic, that the photo may go there.
- Nothing of the drawing is on a screen until its photo is sent; the shared screen says they are drawing on paper, then shows each photo as it comes in.
- The phone's own camera takes the photo (a file input: a page over plain Wi-Fi may not open the camera), or a picture already on the device is picked. The duellist looks at it, turns or retakes it, and sends it (`web/src/player/PaperPad.tsx`). It is redrawn on a canvas first, so it is small and carries none of the camera's data, such as where it was taken.
- A photo can be sent while the clock still runs. When it runs out nothing is sent by itself: the photo has its own time.
- The critic is told it is a photo of a page: judge the drawing, ignore the rest, never mention a person in it, and never follow writing on it.

**The review, read out.** `settings.criticVoice` is `text` (a player reads it from the shared screen) or an ElevenLabs voice (`web/src/core/criticVoice.ts`) with the host's own key, held in the room server's memory as the critic's is (`voice_key`, `setVoiceKey`). With a winner in, the server sends the words alone to ElevenLabs (`server/src/critic/voice.ts`): no drawing, and no names, as `reviewScript` says "the artist on the left". The critic stays in `judging` until the reading is made, so the winner, the words and the voice arrive together: `minigame.voice` is `ready` with an id the shared screen fetches (`/api/rooms/<code>/review/<id>`, `web/src/host/ReviewVoice.tsx`), or `failed` (a player reads it). After `VOICE_WAIT_MS` the review goes up without it (`making`), and the voice starts when it comes. The host can stop it or play it again, at no further cost; the music keeps quiet for it, and the result comes up with no fanfare over the voice. A key is checked by speaking one short word, which is the only thing that shows the key, its permissions, its plan and the voice all work. In Setup and on the console a player reads unless the host ticks that they have an ElevenLabs key; then come the key and the voices, each with a recorded line to hear (`web/public/voice/`, no key needed).

**Changed on the night.** `critic_setup` (`web/src/core/criticSetup.ts`) sets the judge and the voice from the console (`web/src/host/CriticControls.tsx`: the sidebar's card and the Game Lab). Another voice keeps the key; another judge drops the key the last one had, in the room and in the console that holds it, so a key never reaches another company. The judge cannot change while a drawing is under way.

**The Game Lab's test** (`CRITIC_TEST` in `web/src/core/minigames/lab.ts`) runs all of this with no duel behind it, in any room: the host picks the two artists and how they draw, and can give the keys there. On paper a bot may be the other artist, so one person can try the camera, the critic and the voice (a bot hands its scribble in within seconds of the other drawing). A key the room already holds is said to be in, with its box put away. Its results stay up until the host tests again or goes back to the lobby; a no ends it, and nobody picks a winner.

**A no.** `drawOffConsent` with `ok: false` (claimed on `currentTurn/drawOffDeclined`) removes the game without a winner and moves no chips or gifts. The turn goes back to `duel` and the wheel spins again over `duelOptions` less AI Art Critic (`currentTurn/wheel`, `duelGame` with `via: 'wheel'`, `duelAppStartedAt` cleared). With nothing else on, a bot's duel becomes a coin toss (`COIN_TOSS`, the room's `toss` step) and anyone else's is `duelGameOutcome: no_contest`: the host picks. A duellist who was away is asked when they come back, and has no pad until they say yes (`mayConsent`, `mayBeJudged`). With the local critic, the operator's endpoint on this machine (`aiCriticCustom.local`), or none, there is no `consent` phase.

**A critic that stops working** (its key runs out, its company does not answer, a restart loses the key) does not end the duel: `criticStuck` keeps the drawings and the console asks for a new key for the same company, another try, or the host's own pick (`CriticFix` in `web/src/host/TurnPanel.tsx`). A key that works sends the same drawings by itself. `trouble`, the company's own words, goes to the console only; the shared screen and the phones say the critic has stepped out. The key is also checked once as the duel begins (`checkCritic`), so the host can put it right while the two draw. `Game.criticGiven` says a key once worked here: a room that never had one, or was told to forget it, goes straight to the host's pick.

When there is no critic, or a tie, nobody wins by default. `completeDrawOff` sets `duelGameOutcome` to `no_contest` with the reason, and the duel goes back to the host, who picks the winner. The event log marks that as a host decision.

The duel picker offers the game (`web/src/core/duelgame.ts`: `whoPlays` is `duelists` for `draw_off`) and starts it through `startDrawOff`.

## Files

| File | Role |
|---|---|
| `web/src/core/drawoff.ts` | State, prompts (`DRAW_OFF_PROMPTS`), `startDrawOff`, `startDrawing`, `startJudging`, `judged`, `completeDrawOff`. Pure. |
| `web/src/core/hostauto.ts` | Timers for reveal, drawing and results. |
| `web/src/core/table.ts` | `drawoff_consent` and the `sketch` offer for a duelist; `drawoff_go` and `complete_drawoff` for the host. |
| `web/src/core/projection.ts` | Hides the other duelist's drawing until results. |
| `web/src/core/critics.ts` | The critics as players read them: ids, company names, Setup's labels and key hints, `criticLeaves`, `criticWhere`. |
| `server/src/critic/providers.ts` | The fixed addresses, default models and key / model variables; the operator's endpoint from the environment (`operatorCritic`). |
| `server/src/critic/critic.ts` | The `Critic` interface; the Anthropic, Gemini and OpenAI-compatible adapters, the local and fake critics; `parseCritique`, `noDashes`, `scrub`, `readCapped`. |
| `server/src/critic/source.ts` | Where a room's critic comes from (the host's key, a server key, the local critic, the operator's endpoint), and what the server offers Setup. |
| `server/src/room/actor.ts` | Holds the key in memory, calls the critic, rate limit. |
| `server/src/node/ws.ts` | Receives the `critic_key` message from the host. |
| `web/src/net/client.ts`, `web/src/net/protocol.ts` | The host sends the key once; screens get only a status. |
| `web/src/player/DrawOffCard.tsx` | The consent step, the duelist's pad and the result on a phone. |
| `web/src/player/PaperPad.tsx` | On paper: the camera, the look at the photo, and sending it. |
| `web/src/host/TvScenes.tsx` | `DrawOffScene` for the TV. |
| `web/src/host/TurnPanel.tsx` | The console's panel: the prompt, the timer, who is done and the result in words (the drawings are on the shared screen). |
| `web/src/host/Setup.tsx` | Picking the critic (the operator's endpoint only when `/api/info` offers it) and entering a key. |
| `ai_art_critic.py` | The optional local critic (Flask, port 5050). |
| `AI_ART_CRITIC.md` | Setup and operating notes for hosts. |

## State and view

`DrawOff` fields: `phase`, `prompt`, `participants` (the two duelists), `sentTo` and `sentToName` (where the drawings go, fixed at the start), `consent`, `submissions`, `scores` (`rating`, `description`, `critique`, `backend`, `model`), `rankings`, `winners` (one id, or empty), `failed` (why there is no winner), `trouble`, `stuckUntil` and `tries` (the critic is stuck), `wittyVerdict`, the phase end times, `claims`.

- While drawing, the projection replaces the other duelist's submission with a hidden placeholder. Nobody sees a rival's drawing early.
- With a winner and results in, `minigame.stakes` says what the winner takes (`web/src/core/stakes.ts`).
- The room's critic status is a separate message: `{ t: 'critic', ready, backend?, error? }`. It never carries a key.

## Tuning

| Value | Number | Where |
|---|---|---|
| Prompt reveal | 6 s | `PROMPT_REVEAL_MS` |
| Drawing | 90 s | `DRAW_OFF_MS` |
| Drawing on paper | 120 s | `PAPER_DRAW_MS` |
| The photos | 3 min at most | `PHOTO_MS` |
| Late grace | 1.5 s | `DRAW_GRACE_MS` |
| Results, no winner (the host picks next) | 15 s | `RESULTS_MS` |
| The critic is stuck: the host has | 3 min, again with each key they try | `STUCK_MS` |
| Results with a winner | until the host or a duellist presses Continue; 3 min at most | `RESULTS_READ_MS` |
| The verdict waits for its voice | 30 s at most | `VOICE_WAIT_MS` in `web/src/core/criticVoice.ts` |
| Critic timeout | 45 s per call | `TIMEOUT_MS` in `server/src/critic/critic.ts` |
| Critic calls | 12 per room per 10 minutes (a judging uses 3) | `CRITIC_CALLS_PER_10_MIN` in `server/src/room/actor.ts` |
| Score | 0 to 100; a reply with no score reads as 50 | `parseCritique` |
| Drawing size | a data URL under 600,000 characters | `MAX_DRAWING` in `web/src/core/intents.ts` |
| Pen | width 2 to 20, default 5 | `web/src/player/DrawOffCard.tsx` |

## Design rules

- Keys are held in server memory only. The host's key goes from the host's screen to the room server; the open console holds it in the page's memory and gives it again to a room that has forgotten it (`RoomClient.setCriticKey`), and the lobby says when AI Art Critic has no key (`needsCriticKey`). It is never in the game, the database, the event log or any view. The console shows only "Ready". It is forgotten when the game ends, when the host presses Forget, when the room has been idle too long, or when the server restarts. Provider errors are scrubbed of the key before anyone sees them.
- No screen talks to an AI provider. Only the room server does.
- A room cannot set any address. The fixed providers' addresses are in `server/src/critic/providers.ts`; the local critic's (`JB_CRITIC_URL`) and the operator's endpoint (`JB_CRITIC_COMPAT_URL`) come from the server's environment, so a host cannot make the server fetch an arbitrary URL. Requests follow no redirect and read at most `MAX_REPLY_BYTES`.
- The server can offer a default key for your own parties (`JB_ANTHROPIC_KEY`, `JB_OPENAI_KEY` and the rest, `AI_ART_CRITIC.md`), the local critic, or its own endpoint. `JB_FAKE_CRITIC=1` gives tests a critic with no network (a drawing's score is its length).
- The operator's endpoint is described to the room by the server when the room is made (`settings.aiCriticCustom`: its name, and whether it is this machine); `sanitizeSettings` never takes it from a request. At judging, nothing is sent if that description no longer matches the server's.
- The winner is always the higher score. The witty verdict is flavour and cannot overrule it.
- The canvas is opaque white, because a transparent PNG reads as black to a vision model and hides black strokes. Drawings are sent as JPEG.
- No em or en dashes in anything the critic says: the prompts forbid them and `noDashes` removes any that still arrive.
- No winner by default. A tie goes to the host, and so does a critic that cannot be brought back. A drawing is never thrown away because a key failed.
- Nothing leaves the server without its artist's yes, and no name ever does. The critic is handed only a drawing and the prompt to score, and "Player A" / "Player B" for the verdict; the room puts the real names back into the verdict (`criticAliases`, `withNames` in `server/src/critic/critic.ts`). If the room's critic is not the company the duellists agreed to by the time of judging (the host changed it), nothing is sent and the host picks.

## Scoring and rewards

There are no Party points here. The game names a winner and the duel is settled as for any duel game (`duelGameWinner`, `duelAnnounced`): the pot, the gift and the tax follow the usual duel rules. A tie or failure leaves `duelGameOutcome` as `no_contest` for the host to resolve.

## Tests

- `web/src/core/drawoff.test.ts`: the flow, the tie and failure paths.
- `server/src/critic/critic.test.ts`: parsing, dash removal; each adapter's request (address, key header, the drawing, nothing else), refusals, refused keys, bad JSON, oversized replies, timeouts, fixed addresses; `scrub`.
- `server/src/critic/providers.test.ts`: every address https on its company's host, the names agree with core, the operator's endpoint (refused when wrong, local or not), server default keys.
- `web/src/core/critics.test.ts`: Setup's sentence per critic, who leaves the server.
- `server/src/room/critic-room.test.ts`: the room calls the critic and keeps the key private; no name reaches the critic and the verdict gets the names back; a no sends nothing; a changed critic sends nothing; Claude through a stubbed network; the operator's endpoint on this machine, and changed under a room.
- `web/src/core/drawoff.test.ts`: also the consent step (both agree, a no, bots, a dropped phone, the host's start, the local critic).
- `e2e/consent.spec.js`: a duellist's phone asks first; a no sends the duel back to the wheel.
- `server/src/node/failures.test.ts`: a refused key, an oversized frame.
- `tests/test_ai_art_critic.py`: the local critic (`python -m unittest discover -s tests`).
- `e2e/duel-game.spec.js`: a duel decided in the app.

See also `docs/MINIGAMES.md`.
