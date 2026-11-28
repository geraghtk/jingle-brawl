---
name: test-game
description: "Run the Playwright E2E tests and the unit tests and report results. Use after making game logic changes to verify nothing is broken."
allowed-tools: Bash Read
disable-model-invocation: true
---

Run the unit tests and the Playwright E2E tests and analyze the results. (`npm run test:e2e` builds the
app and serves it from the room server with `--db :memory: --debug-api`; the full suite takes a while,
so for a narrow change run one spec: `npx playwright test e2e/<spec>.spec.js`, or `-g "<test name>"`.)

```!
cd "$CLAUDE_SKILL_DIR/../../.." && npm run test:unit 2>&1 | tail -30 && npm run test:e2e 2>&1 | tail -50
```

## After running

1. Report which tests passed and which failed
2. For any failures, read the relevant test file and the error output to identify the root cause
   (`TESTING.md` lists what each spec covers)
3. Suggest specific fixes if the failures are related to recent changes
