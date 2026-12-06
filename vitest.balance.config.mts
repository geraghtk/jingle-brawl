// The balance suites (`npm run test:balance`): thousands of simulated games, minutes long, so they are kept out of
// the unit suite. Each `*.balance.ts` file runs in its own worker, side by side.
import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: { root: '.', include: ['web/src/sim/**/*.balance.ts'], globals: true, testTimeout: 30 * 60_000, hookTimeout: 30 * 60_000 },
});
