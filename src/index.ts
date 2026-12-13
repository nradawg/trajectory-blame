/**
 * trajectory-blame: find the step that actually caused a failed agent run, by
 * replaying the run with one action replaced and seeing whether the failure
 * goes away.
 *
 * The interesting part is not the search. The search is a loop. The interesting
 * part is that a replay under intervention is extremely easy to get wrong in a
 * way that produces a confident, well formed, completely fabricated answer.
 *
 * A replay reads recorded responses out of a cassette. Key that cassette by
 * step index, or by a hash of the step's own prompt, and then patch step 3:
 *
 *   Step 3's environment lookup still finds the observation recorded for the
 *   original action, so a tool returns the result of a call this branch never
 *   made. Patch a shell command from `rm -rf build` to `rm -rf build/tmp` and
 *   the replay hands back the output of the destructive one.
 *
 *   Step 4's model lookup still finds the action recorded under the original
 *   prefix, so the agent replies to a conversation it is not having.
 *
 * Every one of those responses is real. Every one of them was genuinely
 * recorded. None of them belongs to this branch. The replay finishes, the judge
 * reads a coherent transcript, and the report names a decisive step with no
 * hedging anywhere, because nothing in the pipeline is in a position to notice.
 *
 * So keys here are ancestry hashed. A step's key covers the root, and every
 * action and every observation before it, length prefixed and domain separated.
 * Patch step 3 and step 3's environment key changes, therefore step 3's context
 * digest changes, therefore every key after it changes. Stale entries are not
 * invalidated by a pass that someone has to remember to run; they become
 * unreachable, because the lookup no longer knows their names.
 *
 * When a key is absent there is no recorded answer, and this module has no
 * approximation of one worth serving. Either an executor answers live or the
 * replay refuses and says which step, which channel, and why.
 *
 * @example
 * ```ts
 * import { recordCassette, blame } from 'trajectory-blame';
 *
 * const cassette = recordCassette(trajectory);
 *
 * const report = await blame(trajectory, {
 *   cassette,
 *   candidates: [
 *     { stepIndex: 1, action: { tool: 'search', q: 'refund policy 2026' } },
 *     { stepIndex: 3, action: { tool: 'read', path: 'policies/refunds.md' } },
 *   ],
 *   judge: (steps) => ({
 *     failed: !steps.some((s) => s.observation === 'refund issued'),
 *     reason: 'no refund was issued',
 *   }),
 *   executor: async (request) => callModelOrTool(request),
 * });
 *
 * console.log(report.explain());
 * ```
 */
export { BlameError } from './errors.js';
export type { BlameErrorCode } from './errors.js';

export { canonical, sha256Hex, isKey, shortKey } from './ancestry.js';

export {
  CASSETTE_VERSION,
  ancestryChain,
  cassetteFrom,
  lookup,
  mergeCassettes,
  parseCassette,
  recordCassette,
  serializeCassette,
  validateTrajectory,
} from './cassette.js';
export type {
  Cassette,
  CassetteEntry,
  Chain,
  ChainLink,
  Channel,
  Step,
  Trajectory,
} from './cassette.js';

export { HALT, recordBranch, replay, replayBaseline } from './replay.js';
export type {
  Executor,
  Patch,
  ReplayOptions,
  ReplayRequest,
  ReplayResult,
  ReplayedStep,
  ResponseSource,
} from './replay.js';

export {
  anthropicAction,
  fromAnthropicMessages,
  fromOpenAIMessages,
  toAnthropicMessages,
  toolCallAction,
} from './adapters.js';
export type {
  AnthropicContext,
  AnthropicRequest,
  OpenAIContext,
  ToolCall,
  ToolResult,
  TranscriptAction,
  TranscriptMessage,
  TranscriptObservation,
} from './adapters.js';

export { blame, invalidationBoundary } from './blame.js';
export type { BlameOptions, BlameReport, CandidateOutcome, Judge, Verdict } from './blame.js';
