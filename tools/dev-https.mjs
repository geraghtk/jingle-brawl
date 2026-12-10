// npm run dev:https: `npm run dev`, with the app also served over https on :5174 (tools/dev.mjs).
process.env.JB_DEV_HTTPS = '1';
await import('./dev.mjs');
