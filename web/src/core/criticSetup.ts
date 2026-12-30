// AI Art Critic's judge and voice, changed from the console once the game is made. The keys are never here: the room
// server holds them in memory (server/src/room/actor.ts), and forgets a key when the company it was for is changed.
import { criticInfo, isCriticId } from './critics';
import type { CriticId } from './critics';
import { isCriticVoice } from './criticVoice';
import type { CriticVoice } from './criticVoice';
import { isDrawOff } from './drawoff';
import { refuse, Tx } from './tx';
import type { Game, Plan } from './types';

export interface CriticSetup { judge?: CriticId; voice?: 'text' | CriticVoice }

/** May this judge be picked from the console? One that takes the host's own key: the local critic and the operator's
 *  endpoint are the server's to offer, in Setup. */
export const pickableJudge = (id: unknown): id is CriticId => isCriticId(id) && criticInfo(id).takesKey;

export function setCritic(game: Game, { judge, voice }: CriticSetup): Plan {
  if (game.phase === 'ended') return refuse('The game is over');
  const tx = new Tx(game);
  if (judge !== undefined && judge !== game.settings?.aiCriticBackend) {
    if (!pickableJudge(judge)) return refuse('No such critic');
    // (the duellists have agreed to one company: it stays theirs until they are done)
    if (isDrawOff(game.minigame) && game.minigame.phase !== 'results') return refuse('Wait until this drawing is judged');
    tx.set('settings/aiCriticBackend', judge).set('settings/aiCriticCustom', null).set('criticGiven', null);
  }
  if (voice !== undefined) {
    if (voice !== 'text' && !isCriticVoice(voice)) return refuse('No such voice');
    tx.set('settings/criticVoice', voice);
  }
  return tx.plan();
}
