// The apps: web/host.html (the host's console), web/tv.html (the shared screen) and
// web/player.html (phones), built to dist/ with web/public
// (art, rule pages).
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

const target = process.env.ROOM_SERVER || 'http://127.0.0.1:8787';
// (not /debug: through the proxy every request looks local; the test helpers call :8787 directly)
const ROOM_SERVER = { '/api': target, '/healthz': target, '/ws': { target, ws: true } };

// `npm run dev:https`: a second copy of the app on :5174 over https with a certificate of its own making, so a phone
// on this Wi-Fi can use what a browser gives only to a secure page (tilt, the wake lock). The phone warns once
// that it does not know the certificate.
const HTTPS = process.env.JB_DEV_HTTPS === '1';

export default defineConfig(async () => ({
  root: 'web',
  plugins: [react(), ...(HTTPS ? [(await import('@vitejs/plugin-basic-ssl')).default()] : [])],
  build: {
    outDir: '../dist',
    emptyOutDir: true,
    rollupOptions: {
      input: {
        duel: resolve(__dirname, 'web/duel.html'),
        host: resolve(__dirname, 'web/host.html'),
        player: resolve(__dirname, 'web/player.html'),
        tv: resolve(__dirname, 'web/tv.html'),
        // the public landing page: built when it exists, so the build works with or without it
        ...(existsSync(resolve(__dirname, 'web/index.html')) ? { index: resolve(__dirname, 'web/index.html') } : {}),
        // the 404 page: the server sends it (dist/404.html) for an unknown address; its heading is picked in the browser (src/site/notfound.ts)
        // the contact page: its form's script is src/site/contact.ts
        ...(existsSync(resolve(__dirname, 'web/contact.html')) ? { contact: resolve(__dirname, 'web/contact.html') } : {}),
        ...(existsSync(resolve(__dirname, 'web/404.html')) ? { notfound: resolve(__dirname, 'web/404.html') } : {}),
      },
      output: {
        // Libraries change rarely: their own chunks stay cached across app deploys
        manualChunks(id: string) {
          if (/node_modules[\/](react|react-dom|scheduler)[\/]/.test(id)) return 'react';
        },
      },
    },
  },
  // Polling: on Windows the native watcher missed edits and kept serving stale modules (the host
  // and phones then ran different versions of the same rules). The room server (npm run server,
  // :8787) sits behind the dev and preview servers, so the pages talk to it on their own origin.
  server: { port: HTTPS ? 5174 : 5173, strictPort: true, watch: { usePolling: true, interval: 300 }, proxy: ROOM_SERVER },
  preview: { port: 4173, strictPort: true, proxy: ROOM_SERVER },
  test: {
    root: '.',
    include: ['web/src/**/*.test.ts', 'web/src/**/*.test.tsx', 'server/src/**/*.test.ts'],
    globals: true,
  },
}));
