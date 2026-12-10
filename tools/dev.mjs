// npm run dev: the room server (:8787, rooms in rooms.db; its debug API answers this PC only, for
// the agents and the live simulator) and the app with hot reload (:5173, reachable from phones on
// this Wi-Fi), together. Ctrl+C stops both. `npm run dev:https` (JB_DEV_HTTPS=1) adds the app over https on :5174,
// for what a phone gives only to a secure page (tilt steering, the wake lock).
import { spawn } from 'node:child_process';

const kids = [
  spawn('npx', ['vite-node', 'server/src/node/main.ts', '--', '--port', '8787', '--static', 'none', '--debug-api', ...process.argv.slice(2)], { stdio: 'inherit', shell: true }),
  spawn('npx', ['vite', '--config', 'vite.config.mts', '--host'], { stdio: 'inherit', shell: true, env: { ...process.env, JB_DEV_HTTPS: '' } }),
  ...(process.env.JB_DEV_HTTPS === '1' ? [spawn('npx', ['vite', '--config', 'vite.config.mts', '--host'], { stdio: 'inherit', shell: true })] : []),
];
const stop = () => { for (const k of kids) k.kill(); process.exit(0); };
process.on('SIGINT', stop);
process.on('SIGTERM', stop);
for (const k of kids) k.on('exit', (code) => { if (code) stop(); });
