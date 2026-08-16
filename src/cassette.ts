/**
 * Recording a trajectory into a cassette, and getting it back off disk.
 *
 * A cassette is a flat map from an ancestry key to the response that was
 * recorded under it. Flatness matters: there is no per step structure to walk,
 * so there is no way to "find the entry for step 4" without knowing the exact
 * ancestry that produced step 4. That is the property the replay leans on. A
 * patched branch cannot reach a stale entry by index, by position, or by
 * proximity, because none of those are addresses in this map.
 *
 * Recording uses the same chain the replay uses, which is what makes an
 * unpatched replay a total cache hit. If a baseline replay ever misses, the
 * cassette does not describe the trajectory it is paired with, and every
 * conclusion drawn from it would be about some other run.
 */
import {
  canonical,
  envKey,
  isKey,
  linkContext,
  modelKey,
  rootContext,
  assertLabel,
  describe,
  shortKey,
} from './ancestry.js';
import { BlameError } from './errors.js';

export const CASSETTE_VERSION = 1;

/** One recorded step: what the agent did, and what came back. */
export interface Step {
  /** Stable label used in the report. Not part of any key. */
  readonly id: string;
  /** What the model produced at this point. */
  readonly action: unknown;
  /** What the environment returned in response to that action. */
  readonly observation: unknown;
}

export interface Trajectory {
  /** The task, system prompt, and anything else fixed before step zero. */
  readonly root: unknown;
  readonly steps: readonly Step[];
}

export type Channel = 'model' | 'env';

export interface CassetteEntry {
  readonly channel: Channel;
  /** Where this response was recorded. Diagnostics only, never part of the key. */
  readonly stepIndex: number;
  readonly value: unknown;
}

export interface Cassette {
  readonly version: typeof CASSETTE_VERSION;
  /** The root context digest, so a cassette cannot be paired with a different task. */
  readonly root: string;
  /** How many steps were recorded. Used to catch a truncated or extended pairing. */
  readonly stepCount: number;
  readonly entries: ReadonlyMap<string, CassetteEntry>;
}

/** The full key chain for a trajectory. Exported because it makes replay bugs visible. */
export interface ChainLink {
  readonly stepIndex: number;
  readonly stepId: string;
  /** Context digest before this step ran. */
  readonly prefix: string;
  readonly modelKey: string;
  readonly envKey: string;
  /** Context digest after this step ran. */
  readonly context: string;
}

export interface Chain {
  readonly root: string;
  readonly links: readonly ChainLink[];
}

export function validateTrajectory(trajectory: unknown): Trajectory {
  if (typeof trajectory !== 'object' || trajectory === null || Array.isArray(trajectory)) {
    throw new BlameError(
      'BAD_TRAJECTORY',
      `A trajectory must be an object with a root and a steps array, and this was ${describe(trajectory)}. Without a root there is nothing to anchor the key chain to, and every replay would start from the same context regardless of the task.`,
    );
  }
  const candidate = trajectory as { root?: unknown; steps?: unknown };
  if (!('root' in candidate)) {
    throw new BlameError(
      'BAD_TRAJECTORY',
      'The trajectory has no root. The root is everything that was fixed before step zero: the task, the system prompt, the tool list. It is hashed into the first context digest, so omitting it would let a cassette recorded for one task be replayed against another without any mismatch being detectable.',
    );
  }
  if (!Array.isArray(candidate.steps)) {
    throw new BlameError(
      'BAD_TRAJECTORY',
      `The trajectory's steps must be an array, and it was ${describe(candidate.steps)}. Supply the recorded steps in the order they happened.`,
    );
  }
  if (candidate.steps.length === 0) {
    throw new BlameError(
      'BAD_TRAJECTORY',
      'The trajectory has no steps, so there is nothing that could have been decisive. A run that failed before taking any action failed in its setup, and that failure is not attributable to a step.',
    );
  }

  const seenIds = new Set<string>();
  const steps: Step[] = [];
  for (let i = 0; i < candidate.steps.length; i += 1) {
    const raw: unknown = candidate.steps[i];
    if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
      throw new BlameError(
        'BAD_STEP',
        `Step ${i} is ${describe(raw)} rather than an object with an id, an action, and an observation. Every step needs all three: the id to name it in the report, the action to key the environment lookup, and the observation to carry the branch forward.`,
      );
    }
    const step = raw as { id?: unknown; action?: unknown; observation?: unknown };
    const id = assertLabel(step.id, `The id of step ${i}`);
    if (seenIds.has(id)) {
      throw new BlameError(
        'DUPLICATE_STEP_ID',
        `Two steps in this trajectory both carry the id "${id}". Ids are how a reader maps a blamed step index back to their own logs, and a report that names a duplicate id points at two places at once. Make them unique, for example by appending the step index.`,
      );
    }
    seenIds.add(id);
    if (!('action' in step)) {
      throw new BlameError(
        'BAD_STEP',
        `Step ${i} ("${id}") has no action. The action is what a counterfactual replaces, and it is hashed into the environment key, so a step without one cannot be patched and cannot be keyed.`,
      );
    }
    if (!('observation' in step)) {
      throw new BlameError(
        'BAD_STEP',
        `Step ${i} ("${id}") has no observation. The observation is what the environment returned, and it is hashed into the context digest, so leaving it out would make two steps that took the same action but saw different results share every downstream key.`,
      );
    }
    // Encoding now, at admission, means a bad payload is reported against the
    // step that holds it rather than surfacing later from inside a replay.
    canonical(step.action, `steps[${i}].action`);
    canonical(step.observation, `steps[${i}].observation`);
    steps.push({ id, action: step.action, observation: step.observation });
  }

  canonical(candidate.root, 'root');
  return { root: candidate.root, steps };
}

/** Every key the recorded trajectory occupies, in order. */
export function ancestryChain(trajectory: Trajectory): Chain {
  const validated = validateTrajectory(trajectory);
  let context = rootContext(validated.root);
  const links: ChainLink[] = [];
  for (let i = 0; i < validated.steps.length; i += 1) {
    const step = validated.steps[i] as Step;
    const prefix = context;
    const mk = modelKey(prefix);
    const ek = envKey(prefix, step.action, `steps[${i}].action`);
    context = linkContext(prefix, step.action, step.observation, `steps[${i}]`);
    links.push({ stepIndex: i, stepId: step.id, prefix, modelKey: mk, envKey: ek, context });
  }
  return { root: rootContext(validated.root), links };
}

export function recordCassette(trajectory: Trajectory): Cassette {
  const validated = validateTrajectory(trajectory);
  const entries = new Map<string, CassetteEntry>();
  const chain = ancestryChain(validated);

  for (const link of chain.links) {
    const step = validated.steps[link.stepIndex] as Step;
    put(entries, link.modelKey, { channel: 'model', stepIndex: link.stepIndex, value: step.action });
    put(entries, link.envKey, {
      channel: 'env',
      stepIndex: link.stepIndex,
      value: step.observation,
    });
  }

  return {
    version: CASSETTE_VERSION,
    root: chain.root,
    stepCount: validated.steps.length,
    entries,
  };
}

/**
 * Writing the same key twice with the same value is fine and expected: an
 * agent that loops back to a genuinely identical context asked the same
 * question again, and reusing the answer is correct rather than a collision.
 *
 * Writing it twice with two different values is not fine. It means the same
 * complete context produced two different responses, so the recording is
 * nondeterministic and a replay of it cannot be a counterfactual: whatever the
 * patched branch does, the reader cannot tell the difference between the
 * patch's effect and the noise already present in the recording.
 */
function put(entries: Map<string, CassetteEntry>, key: string, entry: CassetteEntry): void {
  const existing = entries.get(key);
  if (existing === undefined) {
    entries.set(key, entry);
    return;
  }
  const before = canonical(existing.value, `entry(${shortKey(key)})`);
  const after = canonical(entry.value, `entry(${shortKey(key)})`);
  if (before === after) return;
  throw new BlameError(
    'CASSETTE_CONFLICT',
    `Steps ${existing.stepIndex} and ${entry.stepIndex} reach an identical ${entry.channel} context (key ${shortKey(key)}) and recorded two different responses under it. The recording is therefore nondeterministic at that point, and a counterfactual replay of it cannot separate the effect of a patch from that existing variation. Fold whatever actually differed (a timestamp, a request id, a random seed) into the step so the two contexts are genuinely distinct, or re record the run with it pinned.`,
  );
}

/**
 * Assemble a cassette from key and entry pairs, refusing any pair that
 * contradicts one already written. Used by recordBranch, which turns a
 * completed counterfactual into something replayable.
 */
export function cassetteFrom(
  root: string,
  stepCount: number,
  records: Iterable<readonly [string, CassetteEntry]>,
): Cassette {
  const entries = new Map<string, CassetteEntry>();
  for (const [key, entry] of records) put(entries, key, entry);
  return { version: CASSETTE_VERSION, root, stepCount, entries };
}

export function lookup(cassette: Cassette, key: string): CassetteEntry | undefined {
  return cassette.entries.get(key);
}

/**
 * Fold two recordings of the same task into one cassette.
 *
 * This is how a branch that had to be answered live becomes reusable: record
 * the branch, merge it, and the next analysis replays it from cache. Merging
 * is only sound because the keys are ancestry complete. Two entries that share
 * a key came from the same complete context, so they are answers to the same
 * question and must agree. Where they disagree, the underlying system was
 * nondeterministic at that point, and a counterfactual replay through it would
 * report that nondeterminism as the effect of an intervention.
 */
export function mergeCassettes(base: Cassette, addition: Cassette): Cassette {
  if (base.root !== addition.root) {
    throw new BlameError(
      'CASSETTE_MISMATCH',
      `These two cassettes were recorded against different roots (${shortKey(base.root)} and ${shortKey(addition.root)}), so they describe different tasks. Merging them would produce a map in which no key from one is ever reachable from the other, which reads as a cassette that simply misses a lot.`,
    );
  }
  if (base.stepCount !== addition.stepCount) {
    throw new BlameError(
      'CASSETTE_MISMATCH',
      `These two cassettes record runs of different lengths (${base.stepCount} steps and ${addition.stepCount} steps). A merged cassette carries one step count, and whichever one it kept would then disagree with one of the two trajectories it is replayed against.`,
    );
  }
  const entries = new Map<string, CassetteEntry>(base.entries);
  for (const [key, entry] of addition.entries) {
    put(entries, key, entry);
  }
  return { version: CASSETTE_VERSION, root: base.root, stepCount: base.stepCount, entries };
}

interface SerializedEntry {
  readonly k: string;
  readonly c: Channel;
  readonly i: number;
  readonly v: unknown;
}

/** Stable bytes: entries are emitted in key order so two recordings of one run match. */
export function serializeCassette(cassette: Cassette): string {
  const entries: SerializedEntry[] = [...cassette.entries.entries()]
    .sort((a, b) => (a[0] < b[0] ? -1 : 1))
    .map(([k, entry]) => ({ k, c: entry.channel, i: entry.stepIndex, v: entry.value }));
  return JSON.stringify({
    version: cassette.version,
    root: cassette.root,
    stepCount: cassette.stepCount,
    entries,
  });
}

export function parseCassette(text: string): Cassette {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch (cause) {
    throw new BlameError(
      'CORRUPT_CASSETTE',
      'The cassette text is not valid JSON. A cassette is the record of what actually happened, so a replay must not proceed against a partially readable one: the missing part is exactly where a lookup would silently fall through to something else.',
      { cause },
    );
  }

  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    throw new BlameError(
      'CORRUPT_CASSETTE',
      `A serialized cassette must be a JSON object, and this parsed to ${describe(parsed)}.`,
    );
  }
  const body = parsed as {
    version?: unknown;
    root?: unknown;
    stepCount?: unknown;
    entries?: unknown;
  };

  if (body.version !== CASSETTE_VERSION) {
    throw new BlameError(
      'CASSETTE_VERSION',
      `This cassette declares format version ${String(body.version)} and this build reads version ${CASSETTE_VERSION}. The version covers the key derivation itself, so reading it anyway would compute today's keys and look them up in yesterday's map, which misses everywhere and looks exactly like a patched branch. Re record the trajectory with this build.`,
    );
  }
  if (!isKey(body.root)) {
    throw new BlameError(
      'CORRUPT_CASSETTE',
      `The cassette's root is not a 64 character hex digest, it is ${describe(body.root)}. Without a trustworthy root there is no way to check that this cassette belongs to the trajectory it is being replayed against.`,
    );
  }
  if (typeof body.stepCount !== 'number' || !Number.isInteger(body.stepCount) || body.stepCount < 1) {
    throw new BlameError(
      'CORRUPT_CASSETTE',
      `The cassette's stepCount must be a positive integer, and it was ${describe(body.stepCount)}.`,
    );
  }
  if (!Array.isArray(body.entries)) {
    throw new BlameError(
      'CORRUPT_CASSETTE',
      `The cassette's entries must be an array, and it was ${describe(body.entries)}.`,
    );
  }

  const entries = new Map<string, CassetteEntry>();
  for (let i = 0; i < body.entries.length; i += 1) {
    const raw: unknown = body.entries[i];
    if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
      throw new BlameError(
        'CORRUPT_CASSETTE',
        `Cassette entry ${i} is ${describe(raw)} rather than an object.`,
      );
    }
    const entry = raw as { k?: unknown; c?: unknown; i?: unknown; v?: unknown };
    if (!isKey(entry.k)) {
      throw new BlameError(
        'CORRUPT_CASSETTE',
        `Cassette entry ${i} has key ${describe(entry.k)}, which is not a 64 character hex digest. Keys are derived, never chosen, so an entry with a hand written key would never be found and its absence would be read as a patched branch.`,
      );
    }
    if (entry.c !== 'model' && entry.c !== 'env') {
      throw new BlameError(
        'CORRUPT_CASSETTE',
        `Cassette entry ${i} declares channel ${describe(entry.c)}, and the only channels are "model" and "env". The channel decides whether a response is treated as an action taken or an observation received, and getting it wrong feeds the agent's own output back as a tool result.`,
      );
    }
    if (typeof entry.i !== 'number' || !Number.isInteger(entry.i) || entry.i < 0) {
      throw new BlameError(
        'CORRUPT_CASSETTE',
        `Cassette entry ${i} has step index ${describe(entry.i)}, and step indexes must be non negative integers.`,
      );
    }
    if (entries.has(entry.k)) {
      throw new BlameError(
        'CORRUPT_CASSETTE',
        `Cassette entry ${i} repeats key ${shortKey(entry.k)}, which already appeared earlier in the file. A duplicate key means one of the two responses is unreachable, and which one survives would depend on parse order rather than on anything about the run.`,
      );
    }
    if (!('v' in entry)) {
      throw new BlameError(
        'CORRUPT_CASSETTE',
        `Cassette entry ${i} has no recorded value. An entry with no value is indistinguishable from a missing entry once it is loaded, except that it hides the miss.`,
      );
    }
    canonical(entry.v, `entries[${i}].v`);
    entries.set(entry.k, { channel: entry.c, stepIndex: entry.i, value: entry.v });
  }

  return { version: CASSETTE_VERSION, root: body.root, stepCount: body.stepCount, entries };
}
