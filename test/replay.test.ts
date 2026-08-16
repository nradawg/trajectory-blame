import { describe, expect, it } from 'vitest';
import { BlameError, HALT, recordCassette, replay, replayBaseline } from '../src/index.js';
import type { Cassette, ReplayRequest } from '../src/index.js';
import { readCurrentPolicy, refundExecutor, refundTrajectory } from './fixture.js';

async function codeOf(run: () => Promise<unknown>): Promise<string> {
  try {
    await run();
  } catch (error) {
    return (error as BlameError).code;
  }
  return 'no error thrown';
}

describe('replaying the recording', () => {
  it('is a total cache hit and never diverges', async () => {
    const trajectory = refundTrajectory();
    const result = await replay(trajectory, { cassette: recordCassette(trajectory) });
    expect(result.cassetteHits).toBe(6);
    expect(result.liveResponses).toBe(0);
    expect(result.executorCalls).toBe(0);
    expect(result.divergedAt).toBeNull();
    expect(result.halted).toBe(false);
    expect(result.steps).toHaveLength(3);
  });

  it('reproduces the recorded actions and observations exactly', async () => {
    const trajectory = refundTrajectory();
    const result = await replay(trajectory, { cassette: recordCassette(trajectory) });
    expect(result.steps.map((step) => step.action)).toEqual(
      trajectory.steps.map((step) => step.action),
    );
    expect(result.steps.map((step) => step.observationSource)).toEqual([
      'cassette',
      'cassette',
      'cassette',
    ]);
  });

  it('needs no executor when nothing was patched', async () => {
    const trajectory = refundTrajectory();
    await expect(replayBaseline(trajectory, recordCassette(trajectory))).resolves.toBeDefined();
  });
});

describe('refusing to reuse a response that presupposes the unpatched prefix', () => {
  it('throws rather than serving the recorded observation for a different action', async () => {
    const trajectory = refundTrajectory();
    const code = await codeOf(() =>
      replay(trajectory, {
        cassette: recordCassette(trajectory),
        patches: [{ stepIndex: 1, action: readCurrentPolicy }],
      }),
    );
    expect(code).toBe('CACHE_MISS');
  });

  it('names the step, the channel, and why the recorded answer does not apply', async () => {
    const trajectory = refundTrajectory();
    try {
      await replay(trajectory, {
        cassette: recordCassette(trajectory),
        patches: [{ stepIndex: 1, action: readCurrentPolicy }],
      });
      expect.unreachable('the patched action has no recorded observation');
    } catch (error) {
      const message = (error as BlameError).message;
      expect(message).toContain('on the env channel at step 1');
      expect(message).toContain('read-policy');
      expect(message).toContain('never makes');
    }
  });

  it('refuses at the last step too, where there is no downstream left to invalidate', async () => {
    const trajectory = refundTrajectory();
    const code = await codeOf(() =>
      replay(trajectory, {
        cassette: recordCassette(trajectory),
        patches: [{ stepIndex: 2, action: { tool: 'reply', text: 'different' } }],
      }),
    );
    expect(code).toBe('CACHE_MISS');
  });

  it('invalidates the model channel of every later step, not just the patched one', async () => {
    const trajectory = refundTrajectory();
    const seen: ReplayRequest[] = [];
    await replay(trajectory, {
      cassette: recordCassette(trajectory),
      patches: [{ stepIndex: 0, action: { tool: 'search', q: 'refund policy 2026' } }],
      executor: (request) => {
        seen.push(request);
        return refundExecutor(request);
      },
    });
    const missed = seen.map((request) => `${request.stepIndex}:${request.channel}`);
    expect(missed).toEqual(['0:env', '1:model', '1:env', '2:model', '2:env']);
  });

  it('leaves every key before the patch alone', async () => {
    const trajectory = refundTrajectory();
    const baseline = await replayBaseline(trajectory, recordCassette(trajectory));
    const branch = await replay(trajectory, {
      cassette: recordCassette(trajectory),
      patches: [{ stepIndex: 1, action: readCurrentPolicy }],
      executor: refundExecutor,
    });
    expect(branch.steps[0]?.context).toBe(baseline.steps[0]?.context);
    expect(branch.steps[1]?.context).not.toBe(baseline.steps[1]?.context);
    expect(branch.steps[2]?.context).not.toBe(baseline.steps[2]?.context);
    expect(branch.divergedAt).toBe(1);
  });

  it('labels each response by where it came from', async () => {
    const trajectory = refundTrajectory();
    const branch = await replay(trajectory, {
      cassette: recordCassette(trajectory),
      patches: [{ stepIndex: 1, action: readCurrentPolicy }],
      executor: refundExecutor,
    });
    expect(branch.steps.map((step) => step.actionSource)).toEqual(['cassette', 'patch', 'live']);
    expect(branch.steps.map((step) => step.observationSource)).toEqual([
      'cassette',
      'live',
      'live',
    ]);
    expect(branch.cassetteHits).toBe(2);
    expect(branch.liveResponses).toBe(3);
  });

  it('actually changes the outcome once the patched branch is replayed honestly', async () => {
    const trajectory = refundTrajectory();
    const branch = await replay(trajectory, {
      cassette: recordCassette(trajectory),
      patches: [{ stepIndex: 1, action: readCurrentPolicy }],
      executor: refundExecutor,
    });
    expect(branch.steps[2]?.action).toEqual({ tool: 'refund', order: 4471 });
    expect(branch.steps[2]?.observation).toEqual({ refunded: true, order: 4471 });
  });
});

describe('pairing a cassette with the wrong trajectory', () => {
  it('refuses a cassette recorded against a different root', async () => {
    const trajectory = refundTrajectory();
    const other = recordCassette({ root: { task: 'something else' }, steps: trajectory.steps });
    expect(await codeOf(() => replay(trajectory, { cassette: other }))).toBe('CASSETTE_MISMATCH');
  });

  it('refuses a cassette that records a different number of steps', async () => {
    const trajectory = refundTrajectory();
    const shorter = recordCassette({ root: trajectory.root, steps: trajectory.steps.slice(0, 2) });
    expect(await codeOf(() => replay(trajectory, { cassette: shorter }))).toBe('CASSETTE_MISMATCH');
  });

  it('turns a baseline miss into a mismatch rather than a silent live call', async () => {
    const trajectory = refundTrajectory();
    const cassette = recordCassette(trajectory);
    const thinned = new Map(cassette.entries);
    thinned.delete([...thinned.keys()][3] as string);
    const damaged: Cassette = { ...cassette, entries: thinned };
    expect(await codeOf(() => replayBaseline(trajectory, damaged))).toBe('CASSETTE_MISMATCH');
  });
});

describe('the executor contract', () => {
  it('wraps a throwing executor and keeps the cause', async () => {
    const trajectory = refundTrajectory();
    const boom = new Error('the model API is down');
    try {
      await replay(trajectory, {
        cassette: recordCassette(trajectory),
        patches: [{ stepIndex: 1, action: readCurrentPolicy }],
        executor: () => {
          throw boom;
        },
      });
      expect.unreachable('the executor threw');
    } catch (error) {
      expect((error as BlameError).code).toBe('EXECUTOR_FAILED');
      expect((error as { cause?: unknown }).cause).toBe(boom);
    }
  });

  it('refuses an executor that returns undefined', async () => {
    const trajectory = refundTrajectory();
    expect(
      await codeOf(() =>
        replay(trajectory, {
          cassette: recordCassette(trajectory),
          patches: [{ stepIndex: 1, action: readCurrentPolicy }],
          executor: () => undefined,
        }),
      ),
    ).toBe('EXECUTOR_FAILED');
  });

  it('refuses an executor response that cannot be keyed', async () => {
    const trajectory = refundTrajectory();
    expect(
      await codeOf(() =>
        replay(trajectory, {
          cassette: recordCassette(trajectory),
          patches: [{ stepIndex: 1, action: readCurrentPolicy }],
          executor: () => ({ when: new Date(0) }),
        }),
      ),
    ).toBe('UNENCODABLE_VALUE');
  });

  it('accepts an async executor', async () => {
    const trajectory = refundTrajectory();
    const branch = await replay(trajectory, {
      cassette: recordCassette(trajectory),
      patches: [{ stepIndex: 1, action: readCurrentPolicy }],
      executor: async (request) => Promise.resolve(refundExecutor(request)),
    });
    expect(branch.steps).toHaveLength(3);
  });

  it('ends the branch early on HALT from the model channel', async () => {
    const trajectory = refundTrajectory();
    const branch = await replay(trajectory, {
      cassette: recordCassette(trajectory),
      patches: [{ stepIndex: 1, action: readCurrentPolicy }],
      executor: (request) => (request.channel === 'model' ? HALT : refundExecutor(request)),
    });
    expect(branch.halted).toBe(true);
    expect(branch.steps).toHaveLength(2);
  });

  it('refuses HALT on the environment channel, where the call already happened', async () => {
    const trajectory = refundTrajectory();
    expect(
      await codeOf(() =>
        replay(trajectory, {
          cassette: recordCassette(trajectory),
          patches: [{ stepIndex: 1, action: readCurrentPolicy }],
          executor: () => HALT,
        }),
      ),
    ).toBe('EXECUTOR_FAILED');
  });

  it('hands the executor the branch history, not the recorded one', async () => {
    const trajectory = refundTrajectory();
    let observed: unknown;
    await replay(trajectory, {
      cassette: recordCassette(trajectory),
      patches: [{ stepIndex: 1, action: readCurrentPolicy }],
      executor: (request) => {
        if (request.channel === 'model' && request.stepIndex === 2) {
          observed = request.history[1]?.observation;
        }
        return refundExecutor(request);
      },
    });
    expect(observed).toEqual({ text: 'refunds within 90 days are permitted' });
  });

  it('serves a shared live cache instead of calling the executor twice for one key', async () => {
    const trajectory = refundTrajectory();
    const cassette = recordCassette(trajectory);
    const liveCache = new Map<string, unknown>();
    let calls = 0;
    const counting = (request: ReplayRequest): unknown => {
      calls += 1;
      return refundExecutor(request);
    };
    const first = await replay(trajectory, {
      cassette,
      patches: [{ stepIndex: 1, action: readCurrentPolicy }],
      executor: counting,
      liveCache,
    });
    const after = calls;
    const second = await replay(trajectory, {
      cassette,
      patches: [{ stepIndex: 1, action: readCurrentPolicy }],
      executor: counting,
      liveCache,
    });
    expect(calls).toBe(after);
    expect(second.executorCalls).toBe(0);
    expect(second.liveResponses).toBe(first.liveResponses);
    expect(second.steps.map((step) => step.context)).toEqual(
      first.steps.map((step) => step.context),
    );
  });
});

describe('patch validation', () => {
  it('refuses a fractional step index', async () => {
    const trajectory = refundTrajectory();
    expect(
      await codeOf(() =>
        replay(trajectory, {
          cassette: recordCassette(trajectory),
          patches: [{ stepIndex: 1.5, action: 'x' }],
        }),
      ),
    ).toBe('BAD_PATCH');
  });

  it('refuses a step index past the end, which would replay as the original run', async () => {
    const trajectory = refundTrajectory();
    expect(
      await codeOf(() =>
        replay(trajectory, {
          cassette: recordCassette(trajectory),
          patches: [{ stepIndex: 9, action: 'x' }],
        }),
      ),
    ).toBe('BAD_PATCH');
  });

  it('refuses two patches at the same step', async () => {
    const trajectory = refundTrajectory();
    expect(
      await codeOf(() =>
        replay(trajectory, {
          cassette: recordCassette(trajectory),
          patches: [
            { stepIndex: 1, action: 'x' },
            { stepIndex: 1, action: 'y' },
          ],
        }),
      ),
    ).toBe('DUPLICATE_PATCH');
  });

  it('refuses a patch whose action cannot be keyed', async () => {
    const trajectory = refundTrajectory();
    expect(
      await codeOf(() =>
        replay(trajectory, {
          cassette: recordCassette(trajectory),
          patches: [{ stepIndex: 1, action: { retryAt: new Date(0) } }],
        }),
      ),
    ).toBe('UNENCODABLE_VALUE');
  });

  it('accepts two patches at different steps', async () => {
    const trajectory = refundTrajectory();
    const branch = await replay(trajectory, {
      cassette: recordCassette(trajectory),
      patches: [
        { stepIndex: 0, action: { tool: 'search', q: 'refund policy 2026' } },
        { stepIndex: 2, action: { tool: 'refund', order: 4471 } },
      ],
      executor: refundExecutor,
    });
    expect(branch.steps[2]?.actionSource).toBe('patch');
    expect(branch.steps[2]?.observation).toEqual({ refunded: true, order: 4471 });
  });
});
