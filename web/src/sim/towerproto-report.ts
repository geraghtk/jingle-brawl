// npm run analyze:towerproto [-- --games 200]: the two Elf Tower Wars prototypes, simulated (towerproto-sim.ts).
import { report } from './towerproto-sim';

const arg = (k: string, d: number) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? Number(process.argv[i + 1]) : d; };
console.log(report(arg('games', 200)));
