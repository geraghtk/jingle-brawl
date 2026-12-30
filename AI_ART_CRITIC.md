# AI Art Critic

AI Art Critic is an in-app **duel game**: the two duellists get the same prompt and draw it on their
phones, or on paper which they photograph from their phones (Setup: "AI Art Critic: how they draw"), the room watches on the TV, and an AI art critic scores both drawings. The higher score
wins the duel; a short witty verdict names the winner (flavour only: it can't overrule the
scores). The room server calls the critic (`server/src/critic/`); no screen ever talks to an AI
provider.

## Turning it on

At setup, in the **Games** group, tick **🎨 AI Art Critic** (under On your phones, Just the two duellists) and choose **Who judges AI Art Critic**:

| Critic | What you need |
|---|---|
| **Claude (Anthropic)** | your own API key (console.anthropic.com, API keys) |
| **OpenAI** | your own API key (platform.openai.com/api-keys) |
| **Google Gemini** | your own API key (aistudio.google.com/apikey) |
| More services: **OpenRouter**, **Groq**, **Together AI**, **Mistral AI** | your own API key from that service |
| **Local critic on this PC** | `ollama pull llava` and `python ai_art_critic.py` on the PC running the game (free) |
| **This server's own AI** | shown only when the server's operator has set one up (below); no key |

Setup's sentence under the choice names the company the drawings go to. OpenRouter is a router: it passes the
picture on to the maker of the model it uses, and Setup and the duellists' phones say so.

## Providers

One list (`web/src/core/critics.ts`: ids and the names players are told; `server/src/critic/providers.ts`:
addresses and models). A room picks an id; the server never fetches an address a room gave it. Every fixed
address is https on the company's own host (`server/src/critic/providers.test.ts`).

| id | Company (as players are told) | API | Base URL | Default model | Key variable | Model variable |
|---|---|---|---|---|---|---|
| `anthropic` | Anthropic | Messages API | `https://api.anthropic.com/v1` | `claude-opus-5-5` | `JB_ANTHROPIC_KEY` | `JB_ANTHROPIC_MODEL` |
| `openai` | OpenAI | chat completions | `https://api.openai.com/v1` | `gpt-5.2` | `JB_OPENAI_KEY` | `OPENAI_VISION_MODEL` |
| `gemini` | Google | generateContent | `https://generativelanguage.googleapis.com/v1beta` | `gemini-3.8-flash` | `JB_GEMINI_KEY` | `GEMINI_MODEL` |
| `openrouter` | OpenRouter | chat completions | `https://openrouter.ai/api/v1` | `google/gemini-3-flash-preview` | `JB_OPENROUTER_KEY` | `JB_OPENROUTER_MODEL` |
| `groq` | Groq | chat completions | `https://api.groq.com/openai/v1` | `qwen/qwen3.8-27b` | `JB_GROQ_KEY` | `JB_GROQ_MODEL` |
| `together` | Together AI | chat completions | `https://api.together.ai/v1` | `moonshotai/Kimi-K3` | `JB_TOGETHER_KEY` | `JB_TOGETHER_MODEL` |
| `mistral` | Mistral AI | chat completions | `https://api.mistral.ai/v1` | `mistral-small-latest` | `JB_MISTRAL_KEY` | `JB_MISTRAL_MODEL` |
| `local` | this computer | the local critic | `JB_CRITIC_URL` | `llava` (Ollama) | none | `OLLAMA_VISION_MODEL` (in the Python critic) |
| `custom` | `JB_CRITIC_COMPAT_NAME` | chat completions | `JB_CRITIC_COMPAT_URL` | `JB_CRITIC_COMPAT_MODEL` | `JB_CRITIC_COMPAT_KEY` (optional) | `JB_CRITIC_COMPAT_MODEL` |

What differs between the chat-completions services is in their entry, not in the code: the name of the length
cap (`max_tokens` or `max_completion_tokens`), the image's shape (Mistral takes `image_url` as a string, the
others as `{ url }`), the path that checks a key (OpenRouter's model list is public, so it checks `/key`), and
extra fields (Groq: `reasoning_format: hidden`, as its vision model thinks first). A `<think>` block left in a
reply is dropped. Claude is asked with a base64 image block, `output_config.effort: low` and server-side
fallbacks (`fallbacks: default`) for the models that take them. Model ids churn: the model variables override them.

Every critic is sent the same instructions (`critiquePrompt`, `verdictPrompt`), written for the ear: `SPOKEN` asks for
short sentences and punctuation that times the pauses, and `spoken` cleans what comes back (trailing dots, formatting,
emoji, a missing full stop, a cut in mid-sentence). The local critic's file holds the same words, and a test keeps them
the same. The same parsing cleans every reply (`parseCritique`, `noDashes`, the length caps, a score clamped to 0 to 100). Every request has a
45 s timeout, follows no redirect, and reads at most 512 KB of reply.

## A voice for the review

A player reads the review out, unless you tick "Have an ElevenLabs key?" in Setup or on the console's AI critic card: then
give the key and pick a voice (a paid plan: ElevenLabs closes its library voices to free accounts over the API). "Hear it"
plays a recorded line, with no key. "Test the AI critic" in the Game Lab tries the judge, the camera and the voice first. The key is treated as the critic's key is, below. Each review and
each check of a key uses your credits.

## Your key (BYO)

- Setup checks it where you type it (on leaving the field, with **Check key**, or when you press Create): the room
  server asks the provider once (`POST /api/critic-check`, limited per address) and keeps nothing. The line under the
  field says accepted or refused. A refused key does not go into a game: fix it, or clear the field and judge the
  drawings yourself. If the check cannot be made (the provider is down), the game can still be created.
- For the game it goes from the host's screen to the room server over the host's own connection. The console holds it in that page's memory (never in storage) and gives it again when the room says it has none: after a restart, or after an idle room was put away. A console that was closed or reloaded has nothing to give: the lobby then says AI Art Critic has no key.
- The server keeps it **in memory only**, for that room: never in the game, the database
  (`rooms.db`), the event log, or any screen's view. The host console shows only "Ready".
- The room checks it again with the provider; a refused key is reported without the key in the message
  (`scrub` in `server/src/critic/critic.ts` also hides anything shaped like a key: `sk-`, `AIza`, `gsk_`,
  `tgp_`, any long unbroken token).
- It is **forgotten** when the game ends, when the room has been idle for 2 hours, when the host
  presses **Forget**, or when the server restarts (the host console then asks for it again).
- Calls are billed to your account. A duel makes 3 calls (one per drawing, one for the verdict), and each room is limited to 12 critic calls per 10 minutes.
- Hosted online, the site must be HTTPS so the key is encrypted on the way to the server.

## Server defaults (for your own parties)

Environment variables on the room server:

| Variable | Meaning |
|---|---|
| `JB_ANTHROPIC_KEY`, `JB_OPENAI_KEY`, `JB_GEMINI_KEY`, `JB_OPENROUTER_KEY`, `JB_GROQ_KEY`, `JB_TOGETHER_KEY`, `JB_MISTRAL_KEY` | a default key for rooms that pick that provider and don't bring one |
| `JB_CRITIC_URL` | the local critic's address (default `http://127.0.0.1:5050`); rooms can't set a URL |
| the model variables above | model ids (they churn; defaults in `server/src/critic/providers.ts`) |
| `JB_CRITIC_COMPAT_URL`, `JB_CRITIC_COMPAT_MODEL`, `JB_CRITIC_COMPAT_KEY`, `JB_CRITIC_COMPAT_NAME` | the operator's own endpoint (below) |
| `JB_FAKE_CRITIC=1` | tests: a fake critic, no network |

## The operator's own endpoint (self-hosting)

Anyone running their own server can add one OpenAI-compatible address, and only from the server's environment:
the public site has no address box, and a room can never give one.

- `JB_CRITIC_COMPAT_URL`: the base address, `http://` or `https://`, the part before `/chat/completions`
  (Ollama: `http://127.0.0.1:11434/v1`; LM Studio: `http://127.0.0.1:1234/v1`). No user name, password, `?` or `#`.
- `JB_CRITIC_COMPAT_MODEL`: a vision model it serves (for Ollama, `llava` or another vision model you pulled).
- `JB_CRITIC_COMPAT_KEY` (optional): sent as `Authorization: Bearer`.
- `JB_CRITIC_COMPAT_NAME` (optional): what players are told, default "this server's AI".

The server checks the address when it starts and refuses to start with a clear message if it is wrong. Setup
offers "This server's own AI" only when it is set (`/api/info` says so, by name only). This is how Ollama or LM
Studio can judge without the Python critic; the Python critic stays as it is.

Consent: an address on this machine (`localhost`, `127.0.0.1`, `::1`) is treated like the local critic: nothing
leaves the server and nobody is asked. Any other address leaves the server: each duellist is asked first, by the
endpoint's name. The server writes what it is told into the room's settings when the room is made
(`aiCriticCustom`; a request cannot set it), and sends nothing at judging if the endpoint has changed since.

## When the critic can't decide

No key, a provider error, or a tie: nobody wins by default. The TV shows the drawings and the
reason; back in the duel, the host's winner buttons unlock ("you pick the winner") and the event
log marks the result as a host decision.

## The local critic

Setup offers the local critic only where the server says it runs on somebody's own machine: `/api/info` adds `critics.local` unless the server is behind a proxy (`JB_TRUST_PROXY=1`, as the public site is), and such a server drops `local` from a room that asks for it, so that room has no critic and the host judges.

`ai_art_critic.py` (Flask on :5050, Ollama `llava`): `/critique` scores one drawing,
`/witty-verdict` writes the verdict, `/health`. It listens on `127.0.0.1:5050` only (`PORT` and `CRITIC_HOST=0.0.0.0` change that, for a room server on another PC; anyone who can reach it can then use the `OPENAI_API_KEY` it falls back to). `OLLAMA_VISION_MODEL` (default `llava`) and `OLLAMA_HOST` choose the model and the Ollama address. Only the room server calls it, never a browser. Unit tests: `python -m unittest discover -s tests`.
