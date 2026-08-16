import { describe, expect, it } from 'vitest';
import {
  BlameError,
  ancestryChain,
  mergeCassettes,
  parseCassette,
  recordBranch,
  recordCassette,
  replay,
  replayBaseline,
  serializeCassette,
  validateTrajectory,
} from '../src/index.js';
import type { Trajectory } from '../src/index.js';
import { readCurrentPolicy, refundExecutor, refundTrajectory } from './fixture.js';

function codeOf(run: () => unknown): string {
  try {
    run();
  } catch (error) {
    return (error as BlameError).code;
  }
  return 'no error thrown';
}

describe('trajectory validation', () => {
  it('refuses a non object', () => {
    expect(codeOf(() => validateTrajectory('nope'))).toBe('BAD_TRAJECTORY');
  });

  it('refuses a trajectory with no root, because every replay would start alike', () => {
    expect(codeOf(() => validateTrajectory({ steps: [] }))).toBe('BAD_TRAJECTORY');
  });

  it('refuses a trajectory with no steps', () => {
    expect(codeOf(() => validateTrajectory({ root: 'r', steps: [] }))).toBe('BAD_TRAJECTORY');
  });

  it('accepts an explicitly null root', () => {
    expect(() =>
      validateTrajectory({ root: null, steps: [{ id: 'a', action: 1, observation: 2 }] }),
    ).not.toThrow();
  });

  it('refuses a step with no id', () => {
    expect(codeOf(() => validateTrajectory({ root: 'r', steps: [{ action: 1, observation: 2 }] }))).toBe(
      'BAD_STEP',
    );
  });

  it('refuses a padded id, because it would not compare equal to the trimmed one', () => {
    expect(
      codeOf(() => validateTrajectory({ root: 'r', steps: [{ id: ' a ', action: 1, observation: 2 }] })),
    ).toBe('BAD_STEP');
  });

  it('refuses an id holding a control character', () => {
    expect(
      codeOf(() =>
        validateTrajectory({ root: 'r', steps: [{ id: 'a\u0007b', action: 1, observation: 2 }] }),
      ),
    ).toBe('BAD_STEP');
  });

  it('refuses duplicate step ids', () => {
    expect(
      codeOf(() =>
        validateTrajectory({
          root: 'r',
          steps: [
            { id: 'a', action: 1, observation: 2 },
            { id: 'a', action: 3, observation: 4 },
          ],
        }),
      ),
    ).toBe('DUPLICATE_STEP_ID');
  });

  it('refuses a step with no action and a step with no observation', () => {
    expect(codeOf(() => validateTrajectory({ root: 'r', steps: [{ id: 'a', observation: 2 }] }))).toBe(
      'BAD_STEP',
    );
    expect(codeOf(() => validateTrajectory({ root: 'r', steps: [{ id: 'a', action: 1 }] }))).toBe(
      'BAD_STEP',
    );
  });

  it('accepts an action or an observation that is explicitly null', () => {
    expect(() =>
      validateTrajectory({ root: 'r', steps: [{ id: 'a', action: null, observation: null }] }),
    ).not.toThrow();
  });

  it('reports an unencodable payload against the step that holds it', () => {
    try {
      validateTrajectory({ root: 'r', steps: [{ id: 'a', action: { when: new Date(0) }, observation: 1 }] });
      expect.unreachable('a Date has no canonical form');
    } catch (error) {
      expect((error as BlameError).message).toContain('steps[0].action.when');
    }
  });
});

describe('recording', () => {
  it('writes two entries per step', () => {
    const cassette = recordCassette(refundTrajectory());
    expect(cassette.entries.size).toBe(6);
    expect(cassette.stepCount).toBe(3);
  });

  it('records under exactly the keys the chain predicts', () => {
    const trajectory = refundTrajectory();
    const cassette = recordCassette(trajectory);
    for (const link of ancestryChain(trajectory).links) {
      expect(cassette.entries.get(link.modelKey)?.channel).toBe('model');
      expect(cassette.entries.get(link.envKey)?.channel).toBe('env');
    }
  });

  it('accepts a run that revisits an identical context with the same response', () => {
    const looping: Trajectory = {
      root: 'r',
      steps: [
        { id: 'a', action: { poll: 1 }, observation: { ready: false } },
        { id: 'b', action: { poll: 1 }, observation: { ready: false } },
      ],
    };
    // The contexts differ because step b's prefix includes step a, so this is
    // two distinct keys rather than one key written twice.
    expect(recordCassette(looping).entries.size).toBe(4);
  });

  it('refuses a merge where one context produced two different actions', () => {
    const a = recordCassette({ root: 'r', steps: [{ id: 'a', action: { go: 1 }, observation: 'x' }] });
    const b = recordCassette({ root: 'r', steps: [{ id: 'a', action: { go: 2 }, observation: 'x' }] });
    expect(codeOf(() => mergeCassettes(a, b))).toBe('CASSETTE_CONFLICT');
  });

  it('refuses a merge where one action produced two different observations', () => {
    const a = recordCassette({ root: 'r', steps: [{ id: 'a', action: { go: 1 }, observation: 'x' }] });
    const b = recordCassette({ root: 'r', steps: [{ id: 'a', action: { go: 1 }, observation: 'y' }] });
    expect(codeOf(() => mergeCassettes(a, b))).toBe('CASSETTE_CONFLICT');
  });

  it('accepts a branch recorded from a counterfactual and folded back in', async () => {
    const trajectory = refundTrajectory();
    const cassette = recordCassette(trajectory);
    const branch = await replay(trajectory, {
      cassette,
      patches: [{ stepIndex: 1, action: readCurrentPolicy }],
      executor: refundExecutor,
    });
    const merged = mergeCassettes(cassette, recordBranch(trajectory, branch));
    // Step 0 is shared. The repaired step contributes only its observation,
    // because the patched action was chosen by a person and not by the model.
    expect(merged.entries.size).toBe(6 + 3);
  });

  it('replays that merged branch with no executor at all', async () => {
    const trajectory = refundTrajectory();
    const cassette = recordCassette(trajectory);
    const first = await replay(trajectory, {
      cassette,
      patches: [{ stepIndex: 1, action: readCurrentPolicy }],
      executor: refundExecutor,
    });
    const merged = mergeCassettes(cassette, recordBranch(trajectory, first));
    const second = await replay(trajectory, {
      cassette: merged,
      patches: [{ stepIndex: 1, action: readCurrentPolicy }],
    });
    expect(second.liveResponses).toBe(0);
    expect(second.steps.map((step) => step.context)).toEqual(
      first.steps.map((step) => step.context),
    );
  });

  it('keeps the baseline intact after the merge, so the intervention is not adopted', async () => {
    const trajectory = refundTrajectory();
    const cassette = recordCassette(trajectory);
    const branch = await replay(trajectory, {
      cassette,
      patches: [{ stepIndex: 1, action: readCurrentPolicy }],
      executor: refundExecutor,
    });
    const merged = mergeCassettes(cassette, recordBranch(trajectory, branch));
    const baseline = await replayBaseline(trajectory, merged);
    expect(baseline.steps[1]?.action).toEqual({ tool: 'read', path: 'policies/refunds-2019.md' });
  });

  it('refuses a merge across two different roots', () => {
    const a = recordCassette({ root: 'r', steps: [{ id: 'a', action: 1, observation: 2 }] });
    const b = recordCassette({ root: 'other', steps: [{ id: 'a', action: 1, observation: 2 }] });
    expect(codeOf(() => mergeCassettes(a, b))).toBe('CASSETTE_MISMATCH');
  });

  it('refuses a merge across runs of different lengths', () => {
    const a = recordCassette({ root: 'r', steps: [{ id: 'a', action: 1, observation: 2 }] });
    const b = recordCassette({
      root: 'r',
      steps: [
        { id: 'a', action: 1, observation: 2 },
        { id: 'b', action: 3, observation: 4 },
      ],
    });
    expect(codeOf(() => mergeCassettes(a, b))).toBe('CASSETTE_MISMATCH');
  });
});

describe('serialization', () => {
  it('round trips', () => {
    const cassette = recordCassette(refundTrajectory());
    const parsed = parseCassette(serializeCassette(cassette));
    expect(parsed.root).toBe(cassette.root);
    expect(parsed.stepCount).toBe(cassette.stepCount);
    expect(parsed.entries.size).toBe(cassette.entries.size);
    for (const [key, entry] of cassette.entries) {
      expect(parsed.entries.get(key)).toEqual(entry);
    }
  });

  it('produces identical bytes for two recordings of one run', () => {
    expect(serializeCassette(recordCassette(refundTrajectory()))).toBe(
      serializeCassette(recordCassette(refundTrajectory())),
    );
  });

  it('refuses text that is not JSON', () => {
    expect(codeOf(() => parseCassette('{'))).toBe('CORRUPT_CASSETTE');
  });

  it('refuses a JSON array', () => {
    expect(codeOf(() => parseCassette('[]'))).toBe('CORRUPT_CASSETTE');
  });

  it('refuses a future format version rather than computing today keys against it', () => {
    const body = JSON.parse(serializeCassette(recordCassette(refundTrajectory())));
    body.version = 2;
    expect(codeOf(() => parseCassette(JSON.stringify(body)))).toBe('CASSETTE_VERSION');
  });

  it('refuses a root that is not a digest', () => {
    const body = JSON.parse(serializeCassette(recordCassette(refundTrajectory())));
    body.root = 'main';
    expect(codeOf(() => parseCassette(JSON.stringify(body)))).toBe('CORRUPT_CASSETTE');
  });

  it('refuses a hand written key', () => {
    const body = JSON.parse(serializeCassette(recordCassette(refundTrajectory())));
    body.entries[0].k = 'step-0-model';
    expect(codeOf(() => parseCassette(JSON.stringify(body)))).toBe('CORRUPT_CASSETTE');
  });

  it('refuses an unknown channel', () => {
    const body = JSON.parse(serializeCassette(recordCassette(refundTrajectory())));
    body.entries[0].c = 'tool';
    expect(codeOf(() => parseCassette(JSON.stringify(body)))).toBe('CORRUPT_CASSETTE');
  });

  it('refuses a duplicate key, because which one survives would depend on parse order', () => {
    const body = JSON.parse(serializeCassette(recordCassette(refundTrajectory())));
    body.entries.push({ ...body.entries[0], v: { different: true } });
    expect(codeOf(() => parseCassette(JSON.stringify(body)))).toBe('CORRUPT_CASSETTE');
  });

  it('refuses an entry with no recorded value', () => {
    const body = JSON.parse(serializeCassette(recordCassette(refundTrajectory())));
    delete body.entries[0].v;
    expect(codeOf(() => parseCassette(JSON.stringify(body)))).toBe('CORRUPT_CASSETTE');
  });

  it('refuses a negative step index', () => {
    const body = JSON.parse(serializeCassette(recordCassette(refundTrajectory())));
    body.entries[0].i = -1;
    expect(codeOf(() => parseCassette(JSON.stringify(body)))).toBe('CORRUPT_CASSETTE');
  });

  it('refuses a stepCount that is not a positive integer', () => {
    const body = JSON.parse(serializeCassette(recordCassette(refundTrajectory())));
    body.stepCount = 0;
    expect(codeOf(() => parseCassette(JSON.stringify(body)))).toBe('CORRUPT_CASSETTE');
  });
});
