import { describe, expect, it } from 'vitest';
import { BlameError, blame, invalidationBoundary, recordCassette, replayBaseline } from '../src/index.js';
import type { Judge, ReplayedStep, Verdict } from '../src/index.js';
import {
  politerReply,
  readCurrentPolicy,
  refundExecutor,
  refundJudge,
  refundTrajectory,
  searchCurrentPolicy,
} from './fixture.js';

async function codeOf(run: () => Promise<unknown>): Promise<string> {
  try {
    await run();
  } catch (error) {
    return (error as BlameError).code;
  }
  return 'no error thrown';
}

function base() {
  const trajectory = refundTrajectory();
  return { trajectory, cassette: recordCassette(trajectory) };
}

describe('finding the decisive step', () => {
  it('names the step whose repair saves the run', async () => {
    const { trajectory, cassette } = base();
    const report = await blame(trajectory, {
      cassette,
      candidates: [{ stepIndex: 1, action: readCurrentPolicy }],
      judge: refundJudge,
      executor: refundExecutor,
    });
    expect(report.verdict).toBe('decisive');
    expect(report.blamed?.stepIndex).toBe(1);
    expect(report.blamed?.stepId).toBe('read-policy');
  });

  it('blames the earliest decisive step and calls the later one a recovery', async () => {
    const { trajectory, cassette } = base();
    const report = await blame(trajectory, {
      cassette,
      candidates: [
        { stepIndex: 1, action: readCurrentPolicy },
        { stepIndex: 0, action: searchCurrentPolicy },
      ],
      judge: refundJudge,
      executor: refundExecutor,
    });
    expect(report.blamed?.stepIndex).toBe(0);
    expect(report.alsoDecisive).toEqual([1]);
  });

  it('reports no single step cause rather than the least bad candidate', async () => {
    const { trajectory, cassette } = base();
    const report = await blame(trajectory, {
      cassette,
      candidates: [{ stepIndex: 2, action: politerReply }],
      judge: refundJudge,
      executor: refundExecutor,
    });
    expect(report.verdict).toBe('no-single-step-cause');
    expect(report.blamed).toBeNull();
    expect(report.alsoDecisive).toEqual([]);
    expect(report.candidates[0]?.flipped).toBe(false);
  });

  it('records the baseline verdict and its reason', async () => {
    const { trajectory, cassette } = base();
    const report = await blame(trajectory, {
      cassette,
      candidates: [{ stepIndex: 1, action: readCurrentPolicy }],
      judge: refundJudge,
      executor: refundExecutor,
    });
    expect(report.baseline).toEqual({ failed: true, reason: 'no refund was ever issued' });
  });

  it('keeps every candidate branch, including the ones that did not help', async () => {
    const { trajectory, cassette } = base();
    const report = await blame(trajectory, {
      cassette,
      candidates: [
        { stepIndex: 2, action: politerReply },
        { stepIndex: 1, action: readCurrentPolicy },
      ],
      judge: refundJudge,
      executor: refundExecutor,
    });
    expect(report.candidates).toHaveLength(2);
    expect(report.candidates.map((c) => c.flipped)).toEqual([false, true]);
    expect(report.candidates[1]?.steps[2]?.observation).toEqual({ refunded: true, order: 4471 });
  });

  it('every candidate branch obtains at least one response outside the cassette', async () => {
    const { trajectory, cassette } = base();
    const report = await blame(trajectory, {
      cassette,
      candidates: [
        { stepIndex: 0, action: searchCurrentPolicy },
        { stepIndex: 1, action: readCurrentPolicy },
        { stepIndex: 2, action: politerReply },
      ],
      judge: refundJudge,
      executor: refundExecutor,
    });
    for (const candidate of report.candidates) {
      expect(candidate.liveResponses).toBeGreaterThan(0);
    }
    expect(report.liveResponses).toBe(
      report.candidates.reduce((total, c) => total + c.liveResponses, 0),
    );
  });

  it('patching the last step invalidates exactly one response', async () => {
    const { trajectory, cassette } = base();
    const report = await blame(trajectory, {
      cassette,
      candidates: [{ stepIndex: 2, action: politerReply }],
      judge: refundJudge,
      executor: refundExecutor,
    });
    expect(report.candidates[0]?.liveResponses).toBe(1);
  });

  it('uses a default label and honours a supplied one', async () => {
    const { trajectory, cassette } = base();
    const report = await blame(trajectory, {
      cassette,
      candidates: [
        { stepIndex: 1, action: readCurrentPolicy, label: 'read the 2026 policy' },
        { stepIndex: 2, action: politerReply },
      ],
      judge: refundJudge,
      executor: refundExecutor,
    });
    expect(report.candidates[0]?.label).toBe('read the 2026 policy');
    expect(report.candidates[1]?.label).toContain('step 2');
  });

  it('explains itself in text that names the blamed step', async () => {
    const { trajectory, cassette } = base();
    const report = await blame(trajectory, {
      cassette,
      candidates: [
        { stepIndex: 1, action: readCurrentPolicy },
        { stepIndex: 2, action: politerReply },
      ],
      judge: refundJudge,
      executor: refundExecutor,
    });
    const text = report.explain();
    expect(text).toContain('decisive step: 1 ("read-policy")');
    expect(text).toContain('did not fix the run');
    expect(text).toContain('live responses obtained outside the cassette');
  });

  it('explains a no single step cause without naming anything', async () => {
    const { trajectory, cassette } = base();
    const report = await blame(trajectory, {
      cassette,
      candidates: [{ stepIndex: 2, action: politerReply }],
      judge: refundJudge,
      executor: refundExecutor,
    });
    expect(report.explain()).toContain('no single step cause');
  });

  it('reuses one live cache across every branch', async () => {
    const { trajectory, cassette } = base();
    let calls = 0;
    await blame(trajectory, {
      cassette,
      candidates: [
        { stepIndex: 1, action: readCurrentPolicy },
        { stepIndex: 1, action: { tool: 'read', path: 'policies/refunds-2026.md', quote: true } },
      ],
      judge: refundJudge,
      executor: (request) => {
        calls += 1;
        return refundExecutor(request);
      },
    });
    // The two repairs diverge at step 1 and reconverge nowhere, so nothing is
    // shared. What matters is that sharing is keyed and therefore safe: the
    // second branch never picks up an answer belonging to the first.
    expect(calls).toBe(6);
  });
});

describe('refusing to produce a report that cannot be trusted', () => {
  it('refuses when the recording already succeeded', async () => {
    const { trajectory, cassette } = base();
    expect(
      await codeOf(() =>
        blame(trajectory, {
          cassette,
          candidates: [{ stepIndex: 1, action: readCurrentPolicy }],
          judge: () => ({ failed: false }),
          executor: refundExecutor,
        }),
      ),
    ).toBe('NOTHING_TO_BLAME');
  });

  it('refuses a judge that changes its mind about the same steps', async () => {
    const { trajectory, cassette } = base();
    let calls = 0;
    const flaky: Judge = () => {
      calls += 1;
      return { failed: calls === 1 };
    };
    expect(
      await codeOf(() =>
        blame(trajectory, {
          cassette,
          candidates: [{ stepIndex: 1, action: readCurrentPolicy }],
          judge: flaky,
          executor: refundExecutor,
        }),
      ),
    ).toBe('JUDGE_NONDETERMINISTIC');
  });

  it('refuses a judge that returns a bare boolean', async () => {
    const { trajectory, cassette } = base();
    expect(
      await codeOf(() =>
        blame(trajectory, {
          cassette,
          candidates: [{ stepIndex: 1, action: readCurrentPolicy }],
          judge: (() => true) as unknown as Judge,
          executor: refundExecutor,
        }),
      ),
    ).toBe('BAD_JUDGE');
  });

  it('refuses a judge whose failed field is truthy rather than boolean', async () => {
    const { trajectory, cassette } = base();
    expect(
      await codeOf(() =>
        blame(trajectory, {
          cassette,
          candidates: [{ stepIndex: 1, action: readCurrentPolicy }],
          judge: (() => ({ failed: 'yes' })) as unknown as Judge,
          executor: refundExecutor,
        }),
      ),
    ).toBe('BAD_JUDGE');
  });

  it('refuses a judge whose reason is not text', async () => {
    const { trajectory, cassette } = base();
    expect(
      await codeOf(() =>
        blame(trajectory, {
          cassette,
          candidates: [{ stepIndex: 1, action: readCurrentPolicy }],
          judge: (() => ({ failed: true, reason: 404 })) as unknown as Judge,
          executor: refundExecutor,
        }),
      ),
    ).toBe('BAD_JUDGE');
  });

  it('wraps a judge that throws', async () => {
    const { trajectory, cassette } = base();
    expect(
      await codeOf(() =>
        blame(trajectory, {
          cassette,
          candidates: [{ stepIndex: 1, action: readCurrentPolicy }],
          judge: () => {
            throw new Error('scorer crashed');
          },
          executor: refundExecutor,
        }),
      ),
    ).toBe('BAD_JUDGE');
  });

  it('refuses a missing judge', async () => {
    const { trajectory, cassette } = base();
    expect(
      await codeOf(() =>
        blame(trajectory, {
          cassette,
          candidates: [{ stepIndex: 1, action: readCurrentPolicy }],
          judge: undefined as unknown as Judge,
        }),
      ),
    ).toBe('BAD_JUDGE');
  });

  it('refuses an empty candidate list', async () => {
    const { trajectory, cassette } = base();
    expect(
      await codeOf(() => blame(trajectory, { cassette, candidates: [], judge: refundJudge })),
    ).toBe('NO_CANDIDATES');
  });

  it('refuses a repair that is the action the step already took', async () => {
    const { trajectory, cassette } = base();
    expect(
      await codeOf(() =>
        blame(trajectory, {
          cassette,
          candidates: [{ stepIndex: 1, action: { tool: 'read', path: 'policies/refunds-2019.md' } }],
          judge: refundJudge,
          executor: refundExecutor,
        }),
      ),
    ).toBe('NOOP_PATCH');
  });

  it('sees through a repair that differs only in key order', async () => {
    const { trajectory, cassette } = base();
    expect(
      await codeOf(() =>
        blame(trajectory, {
          cassette,
          candidates: [{ stepIndex: 1, action: { path: 'policies/refunds-2019.md', tool: 'read' } }],
          judge: refundJudge,
          executor: refundExecutor,
        }),
      ),
    ).toBe('NOOP_PATCH');
  });

  it('refuses the same repair listed twice', async () => {
    const { trajectory, cassette } = base();
    expect(
      await codeOf(() =>
        blame(trajectory, {
          cassette,
          candidates: [
            { stepIndex: 1, action: readCurrentPolicy },
            { stepIndex: 1, action: { path: 'policies/refunds-2026.md', tool: 'read' } },
          ],
          judge: refundJudge,
          executor: refundExecutor,
        }),
      ),
    ).toBe('DUPLICATE_PATCH');
  });

  it('allows two different repairs at one step', async () => {
    const { trajectory, cassette } = base();
    const report = await blame(trajectory, {
      cassette,
      candidates: [
        { stepIndex: 1, action: readCurrentPolicy },
        { stepIndex: 1, action: { tool: 'read', path: 'policies/refunds-1999.md' } },
      ],
      judge: refundJudge,
      executor: refundExecutor,
    });
    expect(report.candidates.map((c) => c.flipped)).toEqual([true, false]);
    expect(report.alsoDecisive).toEqual([]);
  });

  it('refuses a candidate pointing outside the trajectory', async () => {
    const { trajectory, cassette } = base();
    expect(
      await codeOf(() =>
        blame(trajectory, {
          cassette,
          candidates: [{ stepIndex: 7, action: readCurrentPolicy }],
          judge: refundJudge,
          executor: refundExecutor,
        }),
      ),
    ).toBe('BAD_PATCH');
  });

  it('refuses a candidate with an empty label', async () => {
    const { trajectory, cassette } = base();
    expect(
      await codeOf(() =>
        blame(trajectory, {
          cassette,
          candidates: [{ stepIndex: 1, action: readCurrentPolicy, label: '   ' }],
          judge: refundJudge,
          executor: refundExecutor,
        }),
      ),
    ).toBe('BAD_PATCH');
  });

  it('refuses to guess when no executor can answer the invalidated keys', async () => {
    const { trajectory, cassette } = base();
    expect(
      await codeOf(() =>
        blame(trajectory, {
          cassette,
          candidates: [{ stepIndex: 1, action: readCurrentPolicy }],
          judge: refundJudge,
        }),
      ),
    ).toBe('CACHE_MISS');
  });

  it('refuses a cassette recorded against another task', async () => {
    const trajectory = refundTrajectory();
    const foreign = recordCassette({ root: { task: 'book a flight' }, steps: trajectory.steps });
    expect(
      await codeOf(() =>
        blame(trajectory, {
          cassette: foreign,
          candidates: [{ stepIndex: 1, action: readCurrentPolicy }],
          judge: refundJudge,
          executor: refundExecutor,
        }),
      ),
    ).toBe('CASSETTE_MISMATCH');
  });
});

describe('the judge sees the branch and only the branch', () => {
  it('is handed the counterfactual steps, not the recorded ones', async () => {
    const { trajectory, cassette } = base();
    const seen: unknown[][] = [];
    const spy: Judge = (steps: readonly ReplayedStep[]): Verdict => {
      seen.push(steps.map((step) => step.action));
      return refundJudge(steps);
    };
    await blame(trajectory, {
      cassette,
      candidates: [{ stepIndex: 1, action: readCurrentPolicy }],
      judge: spy,
      executor: refundExecutor,
    });
    // Two baseline calls for the determinism check, then one per branch.
    expect(seen).toHaveLength(3);
    expect(seen[2]?.[1]).toEqual(readCurrentPolicy);
    expect(seen[0]?.[1]).toEqual({ tool: 'read', path: 'policies/refunds-2019.md' });
  });
});

describe('invalidationBoundary', () => {
  it('splits the baseline contexts at the repaired step', async () => {
    const { trajectory, cassette } = base();
    const baseline = await replayBaseline(trajectory, cassette);
    const boundary = invalidationBoundary(baseline.steps, 1);
    expect(boundary.preserved).toHaveLength(1);
    expect(boundary.invalidated).toHaveLength(2);
    expect(boundary.preserved[0]).toBe(baseline.steps[0]?.context);
  });

  it('invalidates everything when the first step is repaired', async () => {
    const { trajectory, cassette } = base();
    const baseline = await replayBaseline(trajectory, cassette);
    expect(invalidationBoundary(baseline.steps, 0).preserved).toHaveLength(0);
  });

  it('refuses a step that is not in the baseline', async () => {
    const { trajectory, cassette } = base();
    const baseline = await replayBaseline(trajectory, cassette);
    expect(() => invalidationBoundary(baseline.steps, 5)).toThrowError(BlameError);
  });
});
