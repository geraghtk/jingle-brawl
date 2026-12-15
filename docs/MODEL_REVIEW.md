# Reviewing game models

Run commands from the repository root. Read `docs/DESIGN.md`, `tools/art/README.md` and the game's page in `docs/games/`. Identify the Blender source, the GLB URL the game loads, its node and material checks, the renderer and the camera the audience sees. A render in an art folder can show a different export. Check the file hash or render the candidate directly.

## Work together

- When switching agents, read the game's page and check the working tree for local changes. Keep shared instructions in the repo and mirror skill entry points in both agent directories. Distinguish local changes, committed changes and live deployments in the handoff.
- Before editing, check `git status --short`. Agree who owns the generator, renderer, tests and final asset. Use separate output folders per agent and candidate outside the repository. Keep test builds and Playwright runs sequential in the shared checkout.
- Record the command, style, reference or ComfyUI prompt and seed when applicable, GLB hash, byte size and triangle count with each handoff. Share the review sheet and the candidate path. Only the person integrating the chosen model replaces the public GLB. Recheck the diff and loaded model afterward.
- The Codex and Claude entry points are `.agents/skills/review-game-model/SKILL.md` and `.claude/skills/review-game-model/SKILL.md`. Keep the procedure here so either agent can use it directly.

## Compare candidates

Start with the actual viewing angle. In ComfyUI request the gameplay view alongside the turnaround, with matching scale, pose and lighting. Keep the seed and other variables fixed for controlled comparisons. Retain the existing design when only the rig or motion needs work.

Build in Blender with explicit output paths. Preserve the coordinate conversion, rig names, material roles and gameplay contacts. Check the real GLB with the game's loader. Watch for fallback geometry, stale assets, lost team colours, increased draw calls or a missing pivot.

For Mecha Santa, choose a fresh review folder. Replace the example paths and use the installed Blender executable. The styles are `clockwork`, `alpine` and `express`.

```sh
blender --background --factory-startup --python-exit-code 1 --python tools/art/mecha/santa.py -- --style clockwork --out REVIEW/clockwork.glb --shots REVIEW/clockwork
node tools/shots/mecha-review.mjs REVIEW/play REVIEW/clockwork.glb REVIEW/alpine.glb REVIEW/express.glb
```

Repeat the Blender command for each desired style. Use distinct GLB filenames. For the illustrated lineup, save each model's Blender shots in a sibling folder matching its filename without the extension. The comparison writes `lineup.png`, individual gameplay frames and `manifest.json` with model hashes, sizes and triangle counts. Pass only files you built to the comparison command. Start `npm run dev` first, or reuse an existing local dev server. The command creates a practice room with four phones and substitutes the GLB in each spectator tab. It stages poses through the local debug API. Its motion samples use a slowed stride and jump to reveal contact problems. Check normal speed with `tools/shots/burst.mjs`.

### Workshop Loader

Mecha Santa uses `web/public/art/mecha/workshop-loader.glb` first and Clockwork V3 at `web/public/art/mecha/mecha_santa.glb` as a fallback. Check the actual selection in `web/src/ui/mecha/nodes.ts` before switching assets. A preview override in a spectator tab does not change the default. After integration run a race without any override, check the model request and inspect the pictures.

The open cab uses `tools/art/mecha/loader.py` with the same export and preview helpers. Its rear fan spins on the key pivot, and the pompom follows the aerial pivot. The legs and grabbers each move as a unit. The springs, pistons and parcels are fixed details. Inspect the driver behind the raised claw and the rear rack near obstacles.

```sh
blender --background --factory-startup --python-exit-code 1 --python tools/art/mecha/loader.py -- --out REVIEW/loader.glb --shots REVIEW/loader
node tools/shots/mecha-review.mjs REVIEW/play REVIEW/loader.glb
```

The comparison includes boost, split-screen, chimney, rope and ice captures. Read the wall impact sequence alongside the intact wall. Pass a second candidate to compare the two on the same course.

## Read the result

Put a game-size frame beside a close-up for each variant. Compare both colours against the same background. Read a burst through anticipation, contact and recovery. Check the smallest relevant screen and split view. Look for faces hidden by hands, sliding soles, detached scenery, intersections and details that disappear across a room.

- Mecha Santa faces +X and the audience looks from +Z. Check the face, rotating key, reaching arms, stance at the wall, rope grip, vault and landing. Follow the node contract in `web/src/ui/mecha/nodes.ts`.
- Snowcross is seen mostly from behind. Check rider identity, bib visibility, board contact, scarf and hat fit through tuck, skid and air. Use `tools/art/snowcross/v2/wardrobe_check.py` and inspect the dressed renders.
- Knockout needs readable silhouettes, moving pivots and independently detachable parts. Try a guard, a hit and a part flying free.

Run the affected unit tests and Playwright spec, plus the shared-screen audit for stage changes. Report observed defects, skipped poses and the tradeoffs between variants. Distinguish model previews from the version loaded by the app.
