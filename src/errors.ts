/**
 * One error type with a machine readable code.
 *
 * Every refusal in this module exists because the alternative is a blame
 * report that is well formed and wrong. A replay that quietly falls back to a
 * recorded response, a cassette that quietly matches a different task, a judge
 * that quietly changes its mind: none of those produce a visible failure. They
 * produce a report naming a step that was never decisive, and a reader has no
 * way to tell that report apart from a correct one. So the codes below all
 * describe a place where this library could have guessed and refused instead.
 */
export type BlameErrorCode =
  /** A value handed in has no faithful canonical form, so it cannot be keyed. */
  | 'UNENCODABLE_VALUE'
  /** A value referenced itself, so it has no finite encoding. */
  | 'CYCLE'
  /** A value nested deeper than the encoder will walk. */
  | 'DEPTH_LIMIT'
  /** The trajectory was not a usable shape: missing root, missing steps, empty. */
  | 'BAD_TRAJECTORY'
  /** An API transcript could not be mapped onto steps without dropping or inventing something. */
  | 'BAD_TRANSCRIPT'
  /** A step was missing an id, or the id was empty, padded, or held a control character. */
  | 'BAD_STEP'
  /** Two steps in one trajectory carried the same id. */
  | 'DUPLICATE_STEP_ID'
  /** The same ancestry key was recorded twice with two different responses. */
  | 'CASSETTE_CONFLICT'
  /** The cassette was recorded against a different root, or against different steps. */
  | 'CASSETTE_MISMATCH'
  /** A serialized cassette declared a format version this build does not read. */
  | 'CASSETTE_VERSION'
  /** A serialized cassette did not parse, or parsed into something malformed. */
  | 'CORRUPT_CASSETTE'
  /** A replay needed a response for a key the cassette does not hold and no executor was supplied. */
  | 'CACHE_MISS'
  /** The executor threw, or returned something the replay cannot use. */
  | 'EXECUTOR_FAILED'
  /** A patch pointed outside the trajectory, or carried an unusable action. */
  | 'BAD_PATCH'
  /** A patch replaced a step with the action that step already had. */
  | 'NOOP_PATCH'
  /** Two patches targeted the same step with the same action. */
  | 'DUPLICATE_PATCH'
  /** The judge returned something other than a verdict. */
  | 'BAD_JUDGE'
  /** The judge returned two different verdicts for the same steps. */
  | 'JUDGE_NONDETERMINISTIC'
  /** The judge says the recorded trajectory succeeded, so there is no failure to attribute. */
  | 'NOTHING_TO_BLAME'
  /** No candidate patches were supplied, so nothing could be tested. */
  | 'NO_CANDIDATES'
  /** A patched replay resolved entirely from the cassette, which means keying is broken. */
  | 'INVALIDATION_FAILED';

export class BlameError extends Error {
  readonly code: BlameErrorCode;

  constructor(code: BlameErrorCode, message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'BlameError';
    this.code = code;
  }
}
