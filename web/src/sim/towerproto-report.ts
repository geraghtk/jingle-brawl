// npm run analyze:towerproto [-- --games 200]: the two Elf Tower Wars prototypes, simulated (towerproto-sim.ts).
// npm run analyze:towerproto -- --matchups [--table 4]: what stops what, a toy past one tower (towerproto-matchups.ts).
import { matchupTable } from './towerproto-matchups';
import { report } from './towerproto-sim';

const arg = (k: string, d: number) => { const i = process.argv.indexOf(`--${k}`); return i > 0 ? Number(process.argv[i + 1]) : d; };
console.log(process.argv.includes('--matchups') ? matchupTable(arg('table', 2)) : report(arg('games', 200)));
