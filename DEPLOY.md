# Deploying YuleDuel

One Node process serves the app and runs every room (WebSockets, SQLite). It needs one machine, one
disk for `rooms.db`, and HTTPS in front of it (phones' browsers want `wss://` on a public site).

## What to set

| Setting | Why |
|---|---|
| a volume at `/data` (`JB_DB=/data/rooms.db`, the image's default) | rooms survive restarts and deploys |
| `JB_TRUST_PROXY=1` (or `--trust-proxy`) | behind a reverse proxy: the per-address limits use the client's address from `X-Forwarded-For` (the proxy's last hop). Leave it off when nothing is in front, or anyone could pick their own address. |
| `JB_TOKEN_SECRET` (optional) | signs the host's and players' session tokens. Without it the server makes one and keeps it in `rooms.db`; set it to rotate (everyone rejoins). |
| `JB_METRICS_TOKEN` (optional) | `/metrics` answers this machine only; with this set, also `Authorization: Bearer <token>` (behind a proxy, only the token). |
| `JB_ANTHROPIC_KEY`, `JB_OPENAI_KEY`, `JB_GEMINI_KEY`, `JB_OPENROUTER_KEY`, `JB_GROQ_KEY`, `JB_TOGETHER_KEY`, `JB_MISTRAL_KEY` (optional) | a default AI Art Critic critic for your own parties. Hosts can bring their own key per game instead (memory only). Models: `JB_ANTHROPIC_MODEL`, `OPENAI_VISION_MODEL`, `GEMINI_MODEL`, `JB_OPENROUTER_MODEL`, `JB_GROQ_MODEL`, `JB_TOGETHER_MODEL`, `JB_MISTRAL_MODEL` (`AI_ART_CRITIC.md`). `JB_CRITIC_URL` (default `http://127.0.0.1:5050`) is where the local critic (`ai_art_critic.py`) is reached. |
| `JB_CRITIC_COMPAT_URL` + `JB_CRITIC_COMPAT_MODEL` (optional; `JB_CRITIC_COMPAT_KEY`, `JB_CRITIC_COMPAT_NAME`) | your own OpenAI-compatible critic (Ollama, LM Studio, a gateway), offered in Setup as the server's own AI. The server refuses to start if the address is not `http(s)://` or the model is missing. On `localhost` / `127.0.0.1` / `::1` nothing leaves the server; anywhere else, duellists are asked first. |
| `JB_FEEDBACK_TOKEN` (optional) | lets you read the contact page's messages: `curl -H "Authorization: Bearer <token>" https://yourdomain.example/api/feedback` (newest first, `?limit=` up to 1000). Without it the messages are still kept in `rooms.db` (table `feedback`), but nothing reads them over HTTP. Messages are deleted after six months. |
| `JB_CANONICAL_HOST` (optional, e.g. `yuleduel.com`) | the site's one address: a page asked for at `www.` that host is redirected there for good, so search engines see one site. The pages' own canonical links, the sitemap (`web/public/sitemap.xml`) and `robots.txt` name the same address. |
| `JB_FULL_BOTS=1` (optional) | bots stay for the whole night in rooms made on this server (they bid, say what they unwrapped, call duels and duel): for the operator trying a full game alone. Without it bots are for the Game Lab and leave when a night starts. |
| `JB_PREVIEW_GAMES=1` (optional) | the Game Lab of rooms made on this server also lists the prototype games, marked "Prototype" (`docs/MINIGAMES.md`, "Prototypes: the switch"). No game is a prototype today, so it changes nothing yet. Without it no room can list or start one, and they are never a duel's game either way. Leave it off on a public server. |
| `PORT` (or `--port`) | default 8080 in the image, 8787 otherwise |
| `JB_DB` (or `--db`) | where rooms are kept: a file, or `:memory:` (default `rooms.db`) |

Never run production with `--debug-api` (it also switches off the abuse limits). The server refuses to
start with it when `--trust-proxy` / `JB_TRUST_PROXY=1` or `NODE_ENV=production` is set, and `/debug`
answers only this machine asking by a localhost name.

## Docker

```bash
docker build -t yuleduel .
docker run -d --name yuleduel -p 8080:8080 -v yuleduel-data:/data -e JB_TRUST_PROXY=1 yuleduel
```

Put a TLS proxy in front (Caddy is the least work: `yourdomain.example { reverse_proxy 127.0.0.1:8080 }`).
WebSockets pass through on `/ws`; nothing else to configure.

## Fly.io (example)

```bash
fly launch --no-deploy          # pick a name and a region near your parties; keep the Dockerfile
fly volumes create data --size 1
```

Then in `fly.toml`:

```toml
[env]
  JB_TRUST_PROXY = "1"

[mounts]
  source = "data"
  destination = "/data"

[http_service]
  internal_port = 8080
  force_https = true
  auto_stop_machines = "off"     # rooms live in memory between moves: don't stop mid-party
  min_machines_running = 1

[[http_service.checks]]
  path = "/healthz"
  interval = "30s"
  timeout = "3s"
```

`fly deploy`. Run exactly one machine: rooms are in that process's memory (a second machine would
split a party across two servers).

## What it looks after by itself

- **Abuse limits** per client address: making rooms, joining, looking up room codes, opening sockets, sending feedback; eight wrong room codes, then one a minute, and while an address waits it gets no answer about any room
  (generous: a household shares one address), at most 150 open sockets per address, 2000 live rooms,
  50 players a game, a per-socket message rate and a 1 MB frame cap. Over a limit: `429` with
  `Retry-After`. Full: `503`.
- **A game made ahead** (`settings.playOn`, held by the room to today through 30 days on: `web/src/core/ahead.ts`) is not deleted for being idle while it waits in its lobby: it is kept through its day and three days past it. Once started it is a room like any other.
- **Room lifetime**: rooms leave memory after 2 h idle (forgetting any AI key) and are deleted from
  `rooms.db` 2 h after the game ends or 24 h after anyone last touched them (checked every 10 min).
- **Headers** on everything: a Content-Security-Policy (our own scripts, styles and fonts only; nothing loads from another site),
  `Referrer-Policy: no-referrer` (room codes ride in URLs), `X-Content-Type-Options: nosniff`, framing only by the app's own pages (the host's phone shows its console in a same-origin frame).

## What the server serves

- `/` is `index.html` (the landing page) if the build has one, else the player page. `/join` (any query
  string) is the player page: join links and QR codes keep working at `/player.html?room=...` too, and
  the installed icon opens `/join`.
- The app pages: `/host.html` (console), `/tv.html` (big screen), `/player.html`, `/duel.html` (Try a Duel: a practice
  room for one phone and one screen, against bots; `noindex`). Static pages beside
  them: `/rules.html`, `/quick-reference.html`, `/privacy.html`, and `robots.txt` (the host, TV, API,
  debug and metrics paths are disallowed; the host and TV pages are also `noindex`).
- An unknown path asked for by a browser (it accepts `text/html`, and is not under `/api`, `/ws`,
  `/debug`, `/assets`) gets `404.html` with status 404; anything else gets the JSON 404.
- Four guides for people arriving from a search (`/white-elephant.html`, `/yankee-swap.html`, `/dirty-santa.html`, `/virtual-gift-exchange.html`): the classic rules of each. A guide is not a second front door: it names the game once, in one band that is the same on all four and leads to the landing page (the video-call guide also says how the game handles the gifts). They are written by `python tools/site/guides.py` from the text in that file; change the text there, not in the pages.
- `llms.txt` describes the game and lists the public pages for AI assistants. A 32-character `.txt` file at the root is the IndexNow key; after a deploy, `node tools/indexnow.mjs` tells Bing and the engines that share its list that the pages in the sitemap changed.
- `/watch.html` plays the walkthrough film (`web/public/site/walkthrough.mp4`, made by `tools/video/walkthrough.mjs`).
  A file can be asked for in parts (`Range: bytes=`, answered `206`): a phone will not play a film otherwise.
- Text files (html, css, js, json, svg, webmanifest, txt) are sent gzip or brotli when the client asks,
  compressed once per file version and kept in memory; images and fonts are sent as they are.
- Cache: `/assets/*` (hashed) and `/fonts/v1/*` a year, immutable (a changed font goes in `v2/`);
  `/icons/*` a day; everything else is revalidated each time.
- Fonts are self-hosted (`web/public/fonts/`, OFL, see `LICENSES.md`): no request goes to Google.
- `manifest.webmanifest` makes the phone page installable ("Add to Home Screen"). There is no service
  worker, so nothing is cached for offline use: the game needs the room server anyway.
  Icons are made by `tools/art/icons.py`.

## Watching it

- Logs: one JSON object per line on stdout (`room.created`, `rooms.purged`, `client.error`,
  `intent.crash`, `rooms.full`, `seat.reissued`, `server.start`, `http.error`, `crash`, `unhandled`). No names, drawings, keys or addresses.
- `/metrics` (Prometheus text): `jb_rooms_live`, `jb_sockets_open`, `jb_rooms_created_total`,
  `jb_joins_total`, `jb_intents_total{ok}`, `jb_intent_crashes_total`, `jb_rate_limited_total{kind}`,
  `jb_client_errors_total{page}`, `jb_rooms_refused_total`, `jb_seats_reissued_total`, `jb_sockets_refused_total{why}`.
- `/healthz` for the load balancer.
- After a deploy: `node tools/shots/live-smoke.mjs https://yourdomain.example <outDir>` makes a room, joins three phones and starts a game on the live site, and photographs every screen.
- Browsers report their uncaught errors to `/api/client-error` (page, message, stack; no URL).

## Backups

`rooms.db` holds only games in progress (nothing older than a day), so a lost disk loses tonight's
parties, not history. If that matters, Litestream can stream it to object storage (not set up).

## Gifts read from a shop's link

On a video-call night a player can paste a shop's link and have their gift filled in. The room server fetches that
page itself (`server/src/link/`), so the machine it runs on needs outbound https. It only ever calls a named public
site: an address on a private network, this machine, or a cloud provider's metadata address is refused before
anything is sent. Nothing needs setting up. `JB_FAKE_LINKS=1` replaces the reader with one that contacts nobody
(the browser tests use it). The reader uses the `metascraper` packages, which the server loads at run time.
