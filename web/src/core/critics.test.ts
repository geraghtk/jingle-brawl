// The critics as hosts and players read them: Setup's sentence names the right company for each (and says plainly when
// a service passes the drawing on), and whether a drawing leaves the server.
import { describe, expect, it } from 'vitest';
import { CRITIC_IDS, CRITICS, criticIdOf, criticLeaves, criticWhere, needsCriticKey } from './critics';

describe('the critics list', () => {
  it('every company critic takes a key with a placeholder and a plain sentence on where to get one (no address)', () => {
    for (const id of CRITIC_IDS) {
      const c = CRITICS[id];
      if (!c.takesKey) continue;
      expect(c.keyPlaceholder, id).toBeTruthy();
      expect(c.keyWhere, id).toMatch(/^Make a key in .+\.$/);
      expect(c.keyWhere, id).not.toMatch(/https?:|www\.|\.(com|ai|dev|io)\b/);
    }
    expect(CRITICS.local.takesKey).toBe(false);
    expect(CRITICS.custom.takesKey).toBe(false);
  });

  it('reads old and unknown settings', () => {
    expect(criticIdOf('ollama')).toBe('local');
    expect(criticIdOf('anthropic')).toBe('anthropic');
    expect(criticIdOf('constructor')).toBeNull();
    expect(criticIdOf(undefined)).toBeNull();
  });

  it('a drawing leaves the server for every company, never for the local critic, and for the operator endpoint unless it is this machine', () => {
    for (const id of CRITIC_IDS) if (id !== 'local' && id !== 'custom') expect(criticLeaves(id), id).toBe(true);
    expect(criticLeaves('local')).toBe(false);
    expect(criticLeaves('custom')).toBe(true);
    expect(criticLeaves('custom', { name: 'x', local: false })).toBe(true);
    expect(criticLeaves('custom', { name: 'x', local: true })).toBe(false);
  });
});

describe("Setup's sentence on where the drawings go", () => {
  it.each([
    ['anthropic', 'sent to Anthropic to be judged, and handled under Anthropic\'s own terms'],
    ['openai', "sent to OpenAI to be judged, and handled under OpenAI's own terms"],
    ['gemini', "sent to Google to be judged, and handled under Google's own terms"],
    ['groq', "sent to Groq to be judged, and handled under Groq's own terms"],
    ['together', "sent to Together AI to be judged, and handled under Together AI's own terms"],
    ['mistral', "sent to Mistral AI to be judged, and handled under Mistral AI's own terms"],
  ] as const)('%s', (id, says) => {
    expect(criticWhere(id)).toContain(says);
    expect(criticWhere(id)).toContain('each duellist is asked on their phone first');
  });
  it('OpenRouter says it passes them on to the model maker', () => {
    expect(criticWhere('openrouter')).toContain("sent to OpenRouter, which passes them to the model's maker, to be judged");
  });
  it('the local critic and an operator endpoint on this machine: nothing leaves', () => {
    expect(criticWhere('local')).toMatch(/nothing leaves this computer/);
    expect(criticWhere('custom', { name: 'Ollama', local: true })).toMatch(/With Ollama, nothing leaves this server/);
    expect(criticWhere('custom', { name: 'Our gateway', local: false })).toMatch(/sent to Our gateway, a service this server's operator set up/);
  });
});

describe('the console says when AI Art Critic has no key', () => {
  it('only when the game is in, its judge takes a key, and the room has no working critic', () => {
    expect(needsCriticKey(['draw_off', 'whack_elf'], 'anthropic', undefined)).toBe(true);
    expect(needsCriticKey(['draw_off'], 'openai', false)).toBe(true);        // (a key that is not working)
    expect(needsCriticKey(['draw_off'], 'openai', true)).toBe(false);
    expect(needsCriticKey(['whack_elf'], 'openai', undefined)).toBe(false);  // the game is not in
    expect(needsCriticKey(['draw_off'], 'local', undefined)).toBe(false);    // a judge that takes no key
    expect(needsCriticKey(['draw_off'], undefined, undefined)).toBe(false);  // no judge chosen: the host judges
  });
});
