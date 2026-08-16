/**
 * The naive implementation, written out, then shown to be wrong.
 *
 * `naiveReplay` below is what almost everybody writes first: a cassette keyed
 * by step index and channel. It has no bugs in the ordinary sense. It never
 * throws, it always returns a complete branch, and every response it serves was
 * genuinely recorded. It is also incapable of producing a correct blame report
 * for any intervention, and nothing about its output says so.
 */
import { describe, expect, it } from 'vitest';
import { ancestryChain, blame, recordCassette, replay } from '../src/index.js';
import type { Trajectory } from '../src/index.js';
import {
  readCurrentPolicy,
  refundExecutor,
  refundJudge,
  refundTrajectory,
  searchCurrentPolicy,
} from './fixture.js';

interface NaiveStep {
  readonly action: unknown;
  readonly observation: unknown;
}

function naiveRecord(trajectory: Trajectory): Map<string, unknown> {
  const entries = new Map<string, unknown>();
  trajectory.steps.forEach((step, index) => {
    entries.set(`model:${index}`, step.action);
    entries.set(`env:${index}`, step.observation);
  });
  return entries;
}

/** Index keyed replay. Never misses, therefore never notices an intervention. */
function naiveReplay(
  trajectory: Trajectory,
  cassette: Map<string, unknown>,
  patch: { stepIndex: number; action: unknown } | null,
): { steps: NaiveStep[]; liveCalls: number } {
  const steps: NaiveStep[] = [];
  let liveCalls = 0;
  for (let i = 0; i < trajectory.steps.length; i += 1) {
    let action: unknown;
    if (patch !== null && patch.stepIndex === i) {
      action = patch.action;
    } else if (cassette.has(`model:${i}`)) {
      action = cassette.get(`model:${i}`);
    } else {
      liveCalls += 1;
      action = null;
    }
    let observation: unknown;
    if (cassette.has(`env:${i}`)) {
      observation = cassette.get(`env:${i}`);
    } else {
      liveCalls += 1;
      observation = null;
    }
    steps.push({ action, observation });
  }
  return { steps, liveCalls };
}

describe('what index keying does to a counterfactual', () => {
  it('serves the observation of a call the patched branch never made', () => {
    const trajectory = refundTrajectory();
    const naive = naiveReplay(trajectory, naiveRecord(trajectory), {
      stepIndex: 1,
      action: readCurrentPolicy,
    });
    // The branch reads the 2026 policy and is told what the 2019 policy says.
    expect(naive.steps[1]?.action).toEqual(readCurrentPolicy);
    expect(naive.steps[1]?.observation).toEqual({ text: 'refunds are not permitted' });
  });

  it('lets the agent reply to a conversation it is not having', () => {
    const trajectory = refundTrajectory();
    const naive = naiveReplay(trajectory, naiveRecord(trajectory), {
      stepIndex: 0,
      action: searchCurrentPolicy,
    });
    expect(naive.steps[1]?.action).toEqual({ tool: 'read', path: 'policies/refunds-2019.md' });
  });

  it('never once reaches for a live answer, so the intervention is invisible', () => {
    const trajectory = refundTrajectory();
    const naive = naiveReplay(trajectory, naiveRecord(trajectory), {
      stepIndex: 1,
      action: readCurrentPolicy,
    });
    expect(naive.liveCalls).toBe(0);
  });

  it('produces a branch the judge scores exactly like the baseline', () => {
    const trajectory = refundTrajectory();
    const cassette = naiveRecord(trajectory);
    const baseline = naiveReplay(trajectory, cassette, null);
    const patched = naiveReplay(trajectory, cassette, { stepIndex: 1, action: readCurrentPolicy });
    const asReplayed = (steps: NaiveStep[]) =>
      steps.map((step, index) => ({
        index,
        id: `s${index}`,
        action: step.action,
        observation: step.observation,
        actionSource: 'cassette' as const,
        observationSource: 'cassette' as const,
        prefix: '',
        context: '',
      }));
    expect(refundJudge(asReplayed(baseline.steps)).failed).toBe(true);
    expect(refundJudge(asReplayed(patched.steps)).failed).toBe(true);
  });

  it('therefore concludes that the decisive step was not decisive', () => {
    const trajectory = refundTrajectory();
    const cassette = naiveRecord(trajectory);
    const decisive = [0, 1, 2].filter((stepIndex) => {
      const patched = naiveReplay(trajectory, cassette, {
        stepIndex,
        action: stepIndex === 1 ? readCurrentPolicy : searchCurrentPolicy,
      });
      const steps = patched.steps.map((step, index) => ({
        index,
        id: `s${index}`,
        action: step.action,
        observation: step.observation,
        actionSource: 'cassette' as const,
        observationSource: 'cassette' as const,
        prefix: '',
        context: '',
      }));
      return !refundJudge(steps).failed;
    });
    // A confident, well formed, entirely wrong finding.
    expect(decisive).toEqual([]);
  });
});

describe('what ancestry keying does with the same inputs', () => {
  it('finds the repair that the naive replay could not see', async () => {
    const trajectory = refundTrajectory();
    const report = await blame(trajectory, {
      cassette: recordCassette(trajectory),
      candidates: [
        { stepIndex: 1, action: readCurrentPolicy },
        { stepIndex: 0, action: searchCurrentPolicy },
      ],
      judge: refundJudge,
      executor: refundExecutor,
    });
    expect(report.verdict).toBe('decisive');
    expect(report.blamed?.stepIndex).toBe(0);
    expect(report.alsoDecisive).toEqual([1]);
  });

  it('refuses outright when the same run has no executor, instead of guessing', async () => {
    const trajectory = refundTrajectory();
    await expect(
      replay(trajectory, {
        cassette: recordCassette(trajectory),
        patches: [{ stepIndex: 1, action: readCurrentPolicy }],
      }),
    ).rejects.toThrowError(/does not hold it/);
  });

  it('keeps the naive key stable across a patch and the real key not', () => {
    const trajectory = refundTrajectory();
    const before = ancestryChain(trajectory).links;
    const steps = [...trajectory.steps];
    steps[1] = { ...(steps[1] as (typeof steps)[number]), action: readCurrentPolicy };
    const after = ancestryChain({ root: trajectory.root, steps }).links;

    // Index keying: the address of step 1's observation is "env:1" either way.
    expect('env:1').toBe('env:1');
    // Ancestry keying: the address moved, so the recorded entry is unreachable.
    expect(after[1]?.envKey).not.toBe(before[1]?.envKey);
    expect(recordCassette(trajectory).entries.has(after[1]?.envKey ?? '')).toBe(false);
  });
});
