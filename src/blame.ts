/**
 * Attributing a failed run to a step.
 *
 * The method is counterfactual, not correlational. A step is decisive when
 * replacing its action, and only its action, turns a failing run into a
 * passing one. Nothing here scores how wrong a step looks, because how wrong a
 * step looks is exactly the signal that makes people blame the loudest error
 * rather than the one that mattered.
 *
 * Three results are worth separating, and only the first two are verdicts:
 *
 *   decisive              at least one single step repair fixed the run. The
 *                         earliest such step is named, because a later one is
 *                         a missed recovery rather than a cause.
 *   no-single-step-cause  every repair that was tried replayed cleanly and
 *                         none of them fixed the run. This is a real finding
 *                         and it is reported as one, rather than as the least
 *                         bad candidate. It usually means the failure needed
 *                         more than one thing to go right.
 *
 * The third case is not a verdict at all: a branch that could not be completed
 * because the cassette had no answer and no executor was supplied. That throws.
 * A report that quietly omits the candidates it could not evaluate is the same
 * failure mode as a report built on stale cache entries, one layer up.
 */
import { canonical, shortKey } from './ancestry.js';
import { BlameError } from './errors.js';
import { validateTrajectory } from './cassette.js';
import type { Cassette, Trajectory } from './cassette.js';
import { replay, replayBaseline } from './replay.js';
import type { Executor, Patch, ReplayedStep } from './replay.js';

export interface Verdict {
  readonly failed: boolean;
  /** Free text shown in the report. */
  readonly reason?: string;
}

export type Judge = (steps: readonly ReplayedStep[]) => Verdict;

export interface BlameOptions {
  readonly cassette: Cassette;
  /** Repairs to try. One per branch: this module tests single step interventions only. */
  readonly candidates: readonly Patch[];
  readonly judge: Judge;
  readonly executor?: Executor;
  /** Shared across every branch. See the note on ReplayOptions.liveCache. */
  readonly liveCache?: Map<string, unknown>;
}

export interface CandidateOutcome {
  readonly stepIndex: number;
  readonly stepId: string;
  readonly label: string;
  readonly action: unknown;
  readonly verdict: Verdict;
  /** True when this repair alone turned the failing run into a passing one. */
  readonly flipped: boolean;
  /** Responses this branch had to obtain outside the cassette. Never zero. */
  readonly liveResponses: number;
  readonly steps: readonly ReplayedStep[];
  readonly halted: boolean;
}

export interface BlameReport {
  readonly verdict: 'decisive' | 'no-single-step-cause';
  readonly baseline: Verdict;
  /** The earliest step a single repair fixed, or null when none did. */
  readonly blamed: { readonly stepIndex: number; readonly stepId: string; readonly label: string } | null;
  /** Later steps where a single repair also fixed the run. Recoveries, not causes. */
  readonly alsoDecisive: readonly number[];
  readonly candidates: readonly CandidateOutcome[];
  /** Total responses obtained outside the cassette across every branch. */
  readonly liveResponses: number;
  explain(): string;
}

export async function blame(
  trajectory: Trajectory,
  options: BlameOptions,
): Promise<BlameReport> {
  const validated = validateTrajectory(trajectory);

  if (typeof options.judge !== 'function') {
    throw new BlameError(
      'BAD_JUDGE',
      'A judge function is required. Whether a branch succeeded is a fact about the caller\'s task, not about the replay, and guessing at it (looking for the word "error", checking whether the last step threw) is how a blame report ends up measuring something nobody asked about.',
    );
  }
  if (options.candidates.length === 0) {
    throw new BlameError(
      'NO_CANDIDATES',
      'No candidate repairs were supplied, so no counterfactual could be run. This module answers "which step, if done differently, would have saved the run", and it needs at least one concrete alternative action to answer it with. Supply the repair you believe should have happened at each suspect step.',
    );
  }

  const baselineRun = await replayBaseline(validated, options.cassette);
  const baseline = checkedVerdict(options.judge, baselineRun.steps, 'the recorded trajectory');
  const second = checkedVerdict(options.judge, baselineRun.steps, 'the recorded trajectory');
  if (baseline.failed !== second.failed) {
    throw new BlameError(
      'JUDGE_NONDETERMINISTIC',
      `The judge returned failed=${String(baseline.failed)} and then failed=${String(second.failed)} for the same recorded steps. Every conclusion here is a comparison of two judge calls on two branches, so a judge that changes its mind makes each comparison a coin flip that is then reported as a cause. Remove whatever the judge is reading that the steps do not contain, usually the clock, a counter, or a file on disk.`,
    );
  }
  if (!baseline.failed) {
    throw new BlameError(
      'NOTHING_TO_BLAME',
      `The judge says the recorded trajectory succeeded${baseline.reason === undefined ? '' : ` (${baseline.reason})`}, so there is no failure to attribute to a step. Running counterfactuals against a passing run would find steps whose repair also passes and report one of them as decisive, which reads as a cause and is nothing of the kind.`,
    );
  }

  const outcomes: CandidateOutcome[] = [];
  const seen = new Set<string>();
  const liveCache = options.liveCache ?? new Map<string, unknown>();
  let liveResponses = 0;

  for (let i = 0; i < options.candidates.length; i += 1) {
    const patch = options.candidates[i] as Patch;
    const normalized = normalizeCandidate(patch, i, validated, baselineRun.steps, seen);

    const branch = await replay(validated, {
      cassette: options.cassette,
      patches: [{ stepIndex: normalized.stepIndex, action: normalized.action }],
      executor: options.executor,
      liveCache,
    });

    // The guard that makes this whole analysis meaningful. A patched action is
    // hashed into the environment key for its own step, so at minimum that one
    // request must fall outside the cassette. If it did not, the key does not
    // depend on the action, every downstream response is the recorded one, and
    // the verdict below would describe the original run wearing a patch as a
    // costume. That failure is invisible in the output, so it is checked here.
    if (branch.liveResponses === 0) {
      throw new BlameError(
        'INVALIDATION_FAILED',
        `Patching step ${normalized.stepIndex} ("${normalized.stepId}") changed its action, yet the replay answered every request from the cassette. That is only possible if the cache key does not cover the patched action, which means the branch just replayed is the original run and any verdict drawn from it would name a step that was never decisive. This is an internal consistency failure in trajectory-blame rather than a problem with the input, and it should be reported as a bug.`,
      );
    }

    liveResponses += branch.liveResponses;
    const verdict = checkedVerdict(
      options.judge,
      branch.steps,
      `the branch that patches step ${normalized.stepIndex}`,
    );
    outcomes.push({
      stepIndex: normalized.stepIndex,
      stepId: normalized.stepId,
      label: normalized.label,
      action: normalized.action,
      verdict,
      flipped: !verdict.failed,
      liveResponses: branch.liveResponses,
      steps: branch.steps,
      halted: branch.halted,
    });
  }

  const flipped = outcomes.filter((outcome) => outcome.flipped);
  const decisiveSteps = [...new Set(flipped.map((outcome) => outcome.stepIndex))].sort(
    (a, b) => a - b,
  );
  const earliest = decisiveSteps[0];
  const primary =
    earliest === undefined
      ? null
      : (flipped.find((outcome) => outcome.stepIndex === earliest) as CandidateOutcome);

  const report: BlameReport = {
    verdict: primary === null ? 'no-single-step-cause' : 'decisive',
    baseline,
    blamed:
      primary === null
        ? null
        : { stepIndex: primary.stepIndex, stepId: primary.stepId, label: primary.label },
    alsoDecisive: decisiveSteps.slice(1),
    candidates: outcomes,
    liveResponses,
    explain: () => explainReport(report),
  };
  return report;
}

interface NormalizedCandidate {
  readonly stepIndex: number;
  readonly stepId: string;
  readonly label: string;
  readonly action: unknown;
}

function normalizeCandidate(
  patch: Patch,
  position: number,
  trajectory: Trajectory,
  baselineSteps: readonly ReplayedStep[],
  seen: Set<string>,
): NormalizedCandidate {
  if (typeof patch !== 'object' || patch === null) {
    throw new BlameError(
      'BAD_PATCH',
      `Candidate ${position} is not an object with a stepIndex and an action.`,
    );
  }
  if (
    typeof patch.stepIndex !== 'number' ||
    !Number.isInteger(patch.stepIndex) ||
    patch.stepIndex < 0 ||
    patch.stepIndex >= trajectory.steps.length
  ) {
    throw new BlameError(
      'BAD_PATCH',
      `Candidate ${position} targets step index ${String(patch.stepIndex)} and this trajectory has steps 0 to ${trajectory.steps.length - 1}. A candidate that matches no step would replay as the unmodified run and be scored as a repair that did not help, which is the opposite of what happened.`,
    );
  }
  if (patch.label !== undefined && (typeof patch.label !== 'string' || patch.label.trim() === '')) {
    throw new BlameError(
      'BAD_PATCH',
      `Candidate ${position} has a label that is not a non empty string. The label is what the report calls this repair, so an empty one produces a report that names the fix as nothing at all. Omit it to get a default, or give it text.`,
    );
  }

  const recorded = baselineSteps[patch.stepIndex] as ReplayedStep;
  const encoded = canonical(patch.action, `candidates[${position}].action`);
  if (encoded === canonical(recorded.action, `steps[${patch.stepIndex}].action`)) {
    throw new BlameError(
      'NOOP_PATCH',
      `Candidate ${position} replaces the action at step ${patch.stepIndex} ("${recorded.id}") with the action that step already had. Its ancestry keys are unchanged, so the branch is the recorded run and the verdict would simply be the baseline verdict reported as a counterfactual. A repair has to differ from what happened, even if only in one argument.`,
    );
  }

  const fingerprint = `${patch.stepIndex}|${encoded}`;
  if (seen.has(fingerprint)) {
    throw new BlameError(
      'DUPLICATE_PATCH',
      `Candidate ${position} is the same repair at step ${patch.stepIndex} as an earlier candidate. Replaying it twice adds a second identical row to the report and, if that step turns out to be decisive, makes the step look independently confirmed by two experiments when there was only one.`,
    );
  }
  seen.add(fingerprint);

  return {
    stepIndex: patch.stepIndex,
    stepId: recorded.id,
    label: patch.label ?? `repair at step ${patch.stepIndex} ("${recorded.id}")`,
    action: patch.action,
  };
}

function checkedVerdict(
  judge: Judge,
  steps: readonly ReplayedStep[],
  what: string,
): Verdict {
  let verdict: unknown;
  try {
    verdict = judge(steps);
  } catch (cause) {
    throw new BlameError(
      'BAD_JUDGE',
      `The judge threw while scoring ${what}. A branch that cannot be scored cannot be compared against the baseline, and treating an exception as a failure would make every branch the judge dislikes look like a step that was not decisive.`,
      { cause },
    );
  }
  if (typeof verdict !== 'object' || verdict === null || Array.isArray(verdict)) {
    throw new BlameError(
      'BAD_JUDGE',
      `The judge returned something other than a verdict object while scoring ${what}. Return { failed: true } or { failed: false }, optionally with a reason. A bare boolean is deliberately not accepted, because true reads as success to about half of readers and as failure to the other half.`,
    );
  }
  const failed = (verdict as { failed?: unknown }).failed;
  if (typeof failed !== 'boolean') {
    throw new BlameError(
      'BAD_JUDGE',
      `The judge returned a verdict whose failed field is not a boolean while scoring ${what}. Anything truthy would work by accident here, and the day it returns an empty string or the number zero the branch flips silently to success and a step gets blamed for it.`,
    );
  }
  const reason = (verdict as { reason?: unknown }).reason;
  if (reason !== undefined && typeof reason !== 'string') {
    throw new BlameError(
      'BAD_JUDGE',
      `The judge returned a verdict whose reason is not a string while scoring ${what}. The reason is printed verbatim in the report, so it has to be text.`,
    );
  }
  return reason === undefined ? { failed } : { failed, reason };
}

function explainReport(report: BlameReport): string {
  const lines: string[] = [];
  lines.push(
    `baseline: failed${report.baseline.reason === undefined ? '' : ` (${report.baseline.reason})`}`,
  );
  if (report.verdict === 'decisive' && report.blamed !== null) {
    lines.push(
      `decisive step: ${report.blamed.stepIndex} ("${report.blamed.stepId}") via ${report.blamed.label}`,
    );
    if (report.alsoDecisive.length > 0) {
      lines.push(
        `also recoverable at step${report.alsoDecisive.length === 1 ? '' : 's'} ${report.alsoDecisive.join(
          ', ',
        )}, which is a later chance to recover rather than a second cause`,
      );
    }
  } else {
    lines.push(
      `no single step cause: none of the ${report.candidates.length} repairs tried turned the run around on its own, so the failure needed more than one of them`,
    );
  }
  lines.push(`live responses obtained outside the cassette: ${report.liveResponses}`);
  for (const outcome of report.candidates) {
    const result = outcome.flipped ? 'fixed the run' : 'did not fix the run';
    const reason = outcome.verdict.reason === undefined ? '' : ` (${outcome.verdict.reason})`;
    const halted = outcome.halted ? ', branch halted early' : '';
    lines.push(
      `  step ${outcome.stepIndex} ${outcome.label}: ${result}${reason}, ${outcome.liveResponses} live${halted}`,
    );
  }
  return lines.join('\n');
}

/** Diagnostics: the keys a repair at this step invalidates, and the ones it leaves alone. */
export function invalidationBoundary(
  baselineSteps: readonly ReplayedStep[],
  stepIndex: number,
): { readonly preserved: readonly string[]; readonly invalidated: readonly string[] } {
  if (
    typeof stepIndex !== 'number' ||
    !Number.isInteger(stepIndex) ||
    stepIndex < 0 ||
    stepIndex >= baselineSteps.length
  ) {
    throw new BlameError(
      'BAD_PATCH',
      `There is no step ${String(stepIndex)} in this baseline, which has steps 0 to ${baselineSteps.length - 1}.`,
    );
  }
  const preserved: string[] = [];
  const invalidated: string[] = [];
  for (const step of baselineSteps) {
    if (step.index < stepIndex) preserved.push(step.context);
    else invalidated.push(step.context);
  }
  return { preserved, invalidated };
}

/** Render a context digest the way the errors in this module do. */
export const short = shortKey;
