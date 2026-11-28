import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import { arenaPress, teamOutcome, UsThem } from './arenaPhone';

describe('the phone cards\' shared mechanics', () => {
  it('teamOutcome says how a team game went for my team', () => {
    expect(teamOutcome('A', 'A')).toEqual({ kind: 'win', text: 'Your team won!', cls: 'game-over win' });
    expect(teamOutcome('B', 'A')).toMatchObject({ kind: 'lose', text: 'The other team won.', cls: 'game-over lose' });
    expect(teamOutcome(null, 'A')).toMatchObject({ kind: 'level', text: 'Dead level: the host decides.', cls: 'game-over level' });
    expect(teamOutcome(null, 'A', 'Level: the host decides.').text).toBe('Level: the host decides.');
  });
  it('UsThem draws my number first, in my colour', () => {
    const html = renderToStaticMarkup(<UsThem className="x" label="l" testid="t" ours={3} theirs={2} oursColor="#111" theirsColor="#222" oursTestId="o">{' '}<small>of 8</small></UsThem>);
    expect(html).toBe('<span class="ap-mid x" aria-label="l" data-testid="t">Us <b data-testid="o" style="color:#111">3</b> : <b style="color:#222">2</b> <small>of 8</small></span>');
  });
  it('arenaPress is quiet by default and tells the card when the room said no', async () => {
    const send = vi.fn().mockResolvedValue(false);
    const refused = vi.fn();
    expect(await arenaPress(send, { kind: 'x' }, { onRefused: refused })).toBe(false);
    expect(send).toHaveBeenCalledWith({ type: 'arena', action: { kind: 'x' } }, { quiet: true });
    expect(refused).toHaveBeenCalledOnce();
    await arenaPress(send, { kind: 'y' }, { quiet: false });
    expect(send).toHaveBeenLastCalledWith({ type: 'arena', action: { kind: 'y' } }, undefined);
  });
});
