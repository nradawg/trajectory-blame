/**
 * Replaying a trajectory, with or without an intervention.
 *
 * The replay is driven by the cassette, not by the recorded steps. That is a
 * deliberate inversion. If the replay read actions out of `trajectory.steps`
 * and only used the cassette for observations, then patching an action would
 * still leave the recorded action sitting in the array for every later step to
 * be compared against, and it would be far too easy to write a loop that
 * "helpfully" resynchronizes with the recording. Reading everything through
 * the key chain means a diverged branch has no path back to the original run.
 *
 * There are exactly two ways a request can be answered:
 *
 *   CASSETTE  the ancestry key is present, which means this precise context
 *             occurred during the recording and the recorded response is the
 *             right one.
 *   LIVE      the ancestry key is absent, which means this context never
 *             occurred. There is no recorded answer, and there is no
 *             approximation of one that is worth having, so either an executor
 *             produces a real answer or the replay refuses.
 *
 * The refusal is the whole point. A replay that falls back to the nearest
 * recorded response returns a complete, coherent, entirely fictional branch,
 * and every downstream consumer including the blame report will treat it as
 * evidence.
 */
import {
  canonical,
  envKey,
  linkContext,
  modelKey,
  rootContext,
  shortKey,
  describe,
} from './ancestry.js';
import { BlameError } from './errors.js';
import { cassetteFrom, lookup, validateTrajectory } from './cassette.js';
import type { Cassette, CassetteEntry, Channel, Step, Trajectory } from './cassette.js';

/**
 * Returned by an executor on the model channel to end the branch here.
 *
 * Without it, a counterfactual could only ever be exactly as long as the run
 * it came from, so a patch that lets the agent finish three steps early would
 * still be judged on three steps of invented continuation.
 */
export const HALT: unique symbol = Symbol('trajectory-blame/HALT');

export interface Patch {
  readonly stepIndex: number;
  readonly action: unknown;
  /** Shown in the report. Defaults to a description of the step it targets. */
  readonly label?: string;
}

export type ResponseSource = 'cassette' | 'live' | 'patch';

export interface ReplayedStep {
  readonly index: number;
  /**
   * The id from the recording at this position. On a branch that has already
   * diverged this is positional only: the recorded step with this id is not
   * the step that just ran, and the report says so rather than pretending.
   */
  readonly id: string;
  readonly action: unknown;
  readonly observation: unknown;
  readonly actionSource: ResponseSource;
  readonly observationSource: Exclude<ResponseSource, 'patch'>;
  /** Context digest before this step. */
  readonly prefix: string;
  /** Context digest after this step. */
  readonly context: string;
}

export interface ReplayRequest {
  readonly channel: Channel;
  readonly stepIndex: number;
  readonly stepId: string;
  /** The ancestry key that missed. Also the memo key, if a live cache is in use. */
  readonly key: string;
  /** Context digest of everything before this request. */
  readonly prefix: string;
  /** What has actually happened on this branch so far. */
  readonly history: readonly ReplayedStep[];
  /** The action being taken. Present on the env channel only. */
  readonly action?: unknown;
}

export type Executor = (request: ReplayRequest) => unknown | Promise<unknown>;

export interface ReplayOptions {
  readonly cassette: Cassette;
  readonly patches?: readonly Patch[];
  readonly executor?: Executor;
  /**
   * Memo for live responses, safe to share across branches. Sharing is only
   * sound because keys are ancestry complete: two branches that arrive at the
   * same key arrived at the same complete context, so they are entitled to the
   * same answer. Under index keying this same sharing would be a catastrophe.
   */
  readonly liveCache?: Map<string, unknown>;
}

export interface ReplayResult {
  readonly steps: readonly ReplayedStep[];
  /** Requests answered from the cassette. */
  readonly cassetteHits: number;
  /** Requests answered from outside the cassette, whether by the executor or the memo. */
  readonly liveResponses: number;
  /** Requests that reached the executor. Lower than liveResponses when the memo hit. */
  readonly executorCalls: number;
  /** First step whose keys stopped matching the recording, or null if none did. */
  readonly divergedAt: number | null;
  /** True when the branch ended early because the executor returned HALT. */
  readonly halted: boolean;
}

export async function replay(
  trajectory: Trajectory,
  options: ReplayOptions,
): Promise<ReplayResult> {
  const validated = validateTrajectory(trajectory);
  const patches = normalizePatches(options.patches ?? [], validated);
  assertCassetteMatches(options.cassette, validated);

  const liveCache = options.liveCache;
  const steps: ReplayedStep[] = [];
  let context = rootContext(validated.root);
  let cassetteHits = 0;
  let liveResponses = 0;
  let executorCalls = 0;
  let divergedAt: number | null = null;
  let halted = false;

  for (let i = 0; i < validated.steps.length; i += 1) {
    const recorded = validated.steps[i] as Step;
    const prefix = context;
    const patch = patches.get(i);

    let action: unknown;
    let actionSource: ResponseSource;

    if (patch !== undefined) {
      action = patch.action;
      actionSource = 'patch';
      if (divergedAt === null) divergedAt = i;
    } else {
      const key = modelKey(prefix);
      const hit = lookup(options.cassette, key);
      if (hit !== undefined) {
        action = hit.value;
        actionSource = 'cassette';
        cassetteHits += 1;
      } else {
        if (divergedAt === null) divergedAt = i;
        const resolved = await resolve(
          {
            channel: 'model',
            stepIndex: i,
            stepId: recorded.id,
            key,
            prefix,
            history: steps,
          },
          options,
          liveCache,
        );
        liveResponses += 1;
        if (resolved.calledExecutor) executorCalls += 1;
        if (resolved.value === HALT) {
          halted = true;
          break;
        }
        action = resolved.value;
        actionSource = 'live';
      }
    }

    let observation: unknown;
    let observationSource: Exclude<ResponseSource, 'patch'>;
    const ek = envKey(prefix, action, `step ${i} action`);
    const envHit = lookup(options.cassette, ek);
    if (envHit !== undefined) {
      observation = envHit.value;
      observationSource = 'cassette';
      cassetteHits += 1;
    } else {
      if (divergedAt === null) divergedAt = i;
      const resolved = await resolve(
        {
          channel: 'env',
          stepIndex: i,
          stepId: recorded.id,
          key: ek,
          prefix,
          history: steps,
          action,
        },
        options,
        liveCache,
      );
      liveResponses += 1;
      if (resolved.calledExecutor) executorCalls += 1;
      if (resolved.value === HALT) {
        throw new BlameError(
          'EXECUTOR_FAILED',
          `The executor returned HALT for the environment channel at step ${i} ("${recorded.id}"). HALT means "the agent stopped here", which is a statement about the model's turn, not about a tool that was already invoked. The action at this step has already been taken, so it has some result, and inventing an empty one would make the branch read as a tool that returned nothing. Return the real observation, or move the HALT to the model request that produced this action.`,
        );
      }
      observation = resolved.value;
      observationSource = 'live';
    }

    context = linkContext(prefix, action, observation, `step ${i}`);
    steps.push({
      index: i,
      id: recorded.id,
      action,
      observation,
      actionSource,
      observationSource,
      prefix,
      context,
    });
  }

  return { steps, cassetteHits, liveResponses, executorCalls, divergedAt, halted };
}

interface Resolved {
  readonly value: unknown;
  readonly calledExecutor: boolean;
}

async function resolve(
  request: ReplayRequest,
  options: ReplayOptions,
  liveCache: Map<string, unknown> | undefined,
): Promise<Resolved> {
  if (liveCache !== undefined && liveCache.has(request.key)) {
    return { value: liveCache.get(request.key), calledExecutor: false };
  }

  if (options.executor === undefined) {
    throw new BlameError(
      'CACHE_MISS',
      `The replay needs a response on the ${request.channel} channel at step ${request.stepIndex} ("${request.stepId}") for ancestry key ${shortKey(request.key)}, and the cassette does not hold it, because this exact context never occurred during the recording. ${explainMiss(request)} There is no recorded answer to reuse here: the nearest recorded response presupposes the prefix that the intervention replaced, so serving it would produce a branch that reads as real and describes a run that never happened. Supply an executor that can answer live, or drop this intervention.`,
    );
  }

  let value: unknown;
  try {
    value = await options.executor(request);
  } catch (cause) {
    throw new BlameError(
      'EXECUTOR_FAILED',
      `The executor threw while answering the ${request.channel} request at step ${request.stepIndex} ("${request.stepId}"). A counterfactual branch cannot be completed without that answer, and finishing it from the recording would silently reintroduce the prefix the intervention removed, so the analysis stops here rather than reporting a partial branch as a result.`,
      { cause },
    );
  }

  if (value === undefined) {
    throw new BlameError(
      'EXECUTOR_FAILED',
      `The executor returned undefined for the ${request.channel} request at step ${request.stepIndex} ("${request.stepId}"). Undefined has no canonical form, so it cannot be hashed into the context digest and the rest of the branch would have no keys. If the intent was "the agent stopped here", return HALT on the model channel. If the intent was "the tool returned nothing", return null and say so in the payload.`,
    );
  }

  liveCache?.set(request.key, value);
  return { value, calledExecutor: true };
}

function explainMiss(request: ReplayRequest): string {
  if (request.channel === 'env') {
    return `The action at this step differs from the recorded one, so the recorded observation belongs to a call that this branch never makes.`;
  }
  return `Something earlier on this branch differs from the recording, so the recorded next action was chosen in a conversation this branch is not having.`;
}

function normalizePatches(
  patches: readonly Patch[],
  trajectory: Trajectory,
): Map<number, Patch> {
  const byIndex = new Map<number, Patch>();
  for (let i = 0; i < patches.length; i += 1) {
    const patch = patches[i] as Patch | undefined;
    if (typeof patch !== 'object' || patch === null) {
      throw new BlameError(
        'BAD_PATCH',
        `Patch ${i} is ${describe(patch)} rather than an object with a stepIndex and an action.`,
      );
    }
    if (
      typeof patch.stepIndex !== 'number' ||
      !Number.isInteger(patch.stepIndex) ||
      patch.stepIndex < 0
    ) {
      throw new BlameError(
        'BAD_PATCH',
        `Patch ${i} targets step index ${describe(patch.stepIndex)}, and a step index must be a non negative integer. A fractional or negative index would silently match no step, and the replay would then report the unmodified run as a counterfactual.`,
      );
    }
    if (patch.stepIndex >= trajectory.steps.length) {
      throw new BlameError(
        'BAD_PATCH',
        `Patch ${i} targets step ${patch.stepIndex} but the trajectory has ${trajectory.steps.length} steps, numbered 0 to ${trajectory.steps.length - 1}. An out of range patch changes nothing, so the branch would be identical to the baseline and would be scored as a counterfactual that failed to help.`,
      );
    }
    if (!('action' in patch)) {
      throw new BlameError(
        'BAD_PATCH',
        `Patch ${i} has no action. A patch with nothing to substitute is not an intervention.`,
      );
    }
    canonical(patch.action, `patches[${i}].action`);
    const existing = byIndex.get(patch.stepIndex);
    if (existing !== undefined) {
      throw new BlameError(
        'DUPLICATE_PATCH',
        `Two patches in this replay both target step ${patch.stepIndex}. Only one action can be taken at a step, so which of the two applied would depend on iteration order rather than on anything the caller asked for. Run them as two separate counterfactuals.`,
      );
    }
    byIndex.set(patch.stepIndex, patch);
  }
  return byIndex;
}

function assertCassetteMatches(cassette: Cassette, trajectory: Trajectory): void {
  const expected = rootContext(trajectory.root);
  if (cassette.root !== expected) {
    throw new BlameError(
      'CASSETTE_MISMATCH',
      `This cassette was recorded against a different root (its root context is ${shortKey(cassette.root)} and this trajectory's is ${shortKey(expected)}). Replaying it anyway would miss on the very first key, which is indistinguishable from a patched prefix, so a blame run would treat a task mismatch as a counterfactual and report it as evidence. Record a cassette from this trajectory, or replay the trajectory this cassette came from.`,
    );
  }
  if (cassette.stepCount !== trajectory.steps.length) {
    throw new BlameError(
      'CASSETTE_MISMATCH',
      `This cassette records ${cassette.stepCount} steps and the trajectory has ${trajectory.steps.length}. The two describe runs of different lengths, so at least one step's response is either missing or unreachable, and the resulting branch would be a splice of two runs rather than a replay of either.`,
    );
  }
}

/**
 * Replay the recording exactly as it happened and insist on a total cache hit.
 *
 * This is the check that keeps everything else honest. If the baseline misses
 * anywhere, the cassette and the trajectory disagree about what happened, and
 * every counterfactual measured against that baseline is measuring the
 * disagreement rather than the intervention.
 */
export async function replayBaseline(
  trajectory: Trajectory,
  cassette: Cassette,
): Promise<ReplayResult> {
  let result: ReplayResult;
  try {
    result = await replay(trajectory, { cassette });
  } catch (error) {
    if (error instanceof BlameError && error.code === 'CACHE_MISS') {
      throw new BlameError(
        'CASSETTE_MISMATCH',
        `Replaying the unmodified trajectory against this cassette missed, which cannot happen when the two describe the same run: one of them has been edited since the recording. Every counterfactual is scored against this baseline, so continuing would attribute that edit to whichever step happens to be patched. The underlying miss is attached as the cause of this error.`,
        { cause: error },
      );
    }
    throw error;
  }
  if (result.liveResponses !== 0 || result.divergedAt !== null) {
    throw new BlameError(
      'CASSETTE_MISMATCH',
      `Replaying the unmodified trajectory against this cassette diverged at step ${String(result.divergedAt)} without missing a key, which this module has no way to produce and should be reported as a bug in trajectory-blame. Every counterfactual is scored against this baseline, so it is not safe to continue.`,
    );
  }
  return result;
}

/**
 * Turn a completed branch into a cassette, so the live answers it cost can be
 * replayed next time instead of bought again.
 *
 * The patched action itself is deliberately not written to the model channel.
 * The model never proposed that action, a human did, and recording it under
 * the model key for that context would put words in the model's mouth. Worse,
 * once merged, the next baseline replay would find the intervention sitting
 * where the recording should be and treat it as what actually happened.
 */
export function recordBranch(trajectory: Trajectory, result: ReplayResult): Cassette {
  const validated = validateTrajectory(trajectory);
  const records: Array<readonly [string, CassetteEntry]> = [];
  for (const step of result.steps) {
    if (step.actionSource !== 'patch') {
      records.push([
        modelKey(step.prefix),
        { channel: 'model', stepIndex: step.index, value: step.action },
      ]);
    }
    records.push([
      envKey(step.prefix, step.action, `step ${step.index} action`),
      { channel: 'env', stepIndex: step.index, value: step.observation },
    ]);
  }
  return cassetteFrom(rootContext(validated.root), validated.steps.length, records);
}
