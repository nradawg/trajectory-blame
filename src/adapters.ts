/**
 * Adapters from the transcripts people actually have to the Trajectory this
 * library replays.
 *
 * A run recorded through the Anthropic Messages API or the OpenAI Chat
 * Completions API is a flat list of messages, and the step structure a replay
 * needs is implicit in it: one assistant message is one model decision, and
 * whatever arrives before the next assistant message is what that decision
 * got back. Each adapter makes that structure explicit and nothing else.
 *
 * Two things are deliberately left out of the result.
 *
 *   Tool call ids. `toolu_01...` and `call_...` are nonces minted per request.
 *   Hash one into an action and the same tool call made on a second pass keys
 *   differently, so a live cache never hits and two recordings of one run can
 *   never merge. Ids are used here to pair each result with its call, and then
 *   the pairing is carried by position.
 *
 *   Thinking blocks. They carry signatures that are opaque and unrepeatable,
 *   and a patched action has no way to supply one.
 *
 * Everything else that cannot be mapped is refused with BAD_TRANSCRIPT rather
 * than dropped, because a step silently missing its observation replays as a
 * tool that returned nothing.
 */
import { describe } from './ancestry.js';
import { validateTrajectory } from './cassette.js';
import type { Step, Trajectory } from './cassette.js';
import { BlameError } from './errors.js';

/** One tool invocation, without the id the API attached to it. */
export interface ToolCall {
  readonly name: string;
  /** The arguments. For OpenAI these are parsed, so key order stops mattering. */
  readonly input?: unknown;
  /**
   * OpenAI arguments that were not valid JSON, kept verbatim. A model emitting
   * malformed arguments is a real action and often the decisive one, so it is
   * preserved under its own field rather than refused or coerced.
   */
  readonly rawArguments?: string;
}

/** The action of an adapted step: everything one assistant message decided. */
export interface TranscriptAction {
  /** The assistant's text, or null when it only called tools. */
  readonly text: string | null;
  /** Tool calls in the order the model made them. Empty for a plain reply. */
  readonly calls: readonly ToolCall[];
}

export interface ToolResult {
  readonly content: unknown;
  readonly isError: boolean;
}

export interface TranscriptMessage {
  readonly role: string;
  readonly content: unknown;
}

/** The observation of an adapted step: everything that came back before the next model turn. */
export interface TranscriptObservation {
  /** One result per call, in call order, whatever order the transcript listed them in. */
  readonly results: readonly ToolResult[];
  /** Anything else that arrived before the next assistant message, such as a user follow up. */
  readonly messages: readonly TranscriptMessage[];
}

export interface AnthropicContext {
  /** The `system` parameter of the request. Hashed into the root. */
  readonly system?: unknown;
  /** The `tools` parameter of the request. Hashed into the root. */
  readonly tools?: unknown;
}

export interface OpenAIContext {
  /** The `tools` parameter of the request. Hashed into the root. */
  readonly tools?: unknown;
}

/**
 * Build an action in the adapted shape, for use as a patch.
 *
 * @example
 * ```ts
 * { stepIndex: 1, action: toolCallAction('read', { path: 'policies/refunds-2026.md' }) }
 * ```
 */
export function toolCallAction(name: string, input: unknown, text: string | null = null): TranscriptAction {
  return { text, calls: [{ name, input }] };
}

interface PendingCall {
  readonly id: string;
  readonly call: ToolCall;
}

interface PendingResult {
  readonly id: string;
  readonly result: ToolResult;
}

type Turn =
  | { readonly kind: 'assistant'; readonly at: number; readonly text: string | null; readonly calls: readonly PendingCall[] }
  | {
      readonly kind: 'input';
      readonly at: number;
      readonly results: readonly PendingResult[];
      readonly messages: readonly TranscriptMessage[];
    };

function refuse(message: string): never {
  throw new BlameError('BAD_TRANSCRIPT', message);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function assertMessages(messages: unknown, api: string): readonly unknown[] {
  if (!Array.isArray(messages)) {
    refuse(
      `An ${api} transcript must be the array of messages that was sent and received, and this was ${describe(messages)}. Pass the messages array itself, not the request or response object that wraps it.`,
    );
  }
  return messages;
}

function messageAt(messages: readonly unknown[], at: number): Record<string, unknown> {
  const message = messages[at];
  if (!isRecord(message) || typeof message['role'] !== 'string') {
    refuse(
      `Message ${at} is ${describe(message)} rather than an object with a role. The role decides whether a message is a model decision or something the model was shown, so a message without one cannot be placed on either side of a step.`,
    );
  }
  return message;
}

function callId(value: unknown, where: string, what: string): string {
  if (typeof value !== 'string' || value.length === 0) {
    refuse(
      `${where} holds a ${what} whose id is ${describe(value)}. The id is the only thing that says which result answers which call, and without it the pairing would have to be guessed from order.`,
    );
  }
  return value;
}

function toolName(value: unknown, where: string): string {
  if (typeof value !== 'string' || value.length === 0) {
    refuse(`${where} holds a tool call whose name is ${describe(value)}, and a call to no particular tool cannot be executed or patched.`);
  }
  return value;
}

function anthropicAssistant(
  content: unknown,
  where: string,
): { text: string | null; calls: PendingCall[] } {
  const texts: string[] = [];
  const calls: PendingCall[] = [];
  if (typeof content === 'string') {
    texts.push(content);
  } else if (Array.isArray(content)) {
    for (const block of content as unknown[]) {
      const type = isRecord(block) ? block['type'] : undefined;
      if (!isRecord(block) || typeof type !== 'string') {
        refuse(`${where} holds a content block that is ${describe(block)} rather than an object with a type.`);
      }
      if (type === 'text') {
        if (typeof block['text'] !== 'string') {
          refuse(`${where} holds a text block whose text is ${describe(block['text'])}.`);
        }
        texts.push(block['text']);
      } else if (type === 'tool_use') {
        calls.push({
          id: callId(block['id'], where, 'tool_use block'),
          call: { name: toolName(block['name'], where), input: block['input'] ?? {} },
        });
      } else if (type !== 'thinking' && type !== 'redacted_thinking') {
        refuse(
          `${where} holds a "${type}" block, and this adapter maps text, tool_use, and thinking blocks only. Dropping a block it does not understand would produce an action that is not the one the model took, and every key downstream would describe that other action.`,
        );
      }
    }
  } else {
    refuse(`${where} has content ${describe(content)}, and content must be a string or an array of blocks.`);
  }
  return { text: texts.length === 0 ? null : texts.join(''), calls };
}

/**
 * Convert an Anthropic Messages API transcript into a trajectory.
 *
 * Each assistant message becomes one step. Its text and `tool_use` blocks are
 * the action, and the `tool_result` blocks that answer them, plus any other
 * user content sent before the next assistant message, are the observation.
 * The system prompt, the tool list, and every message before the first
 * assistant turn form the root.
 */
export function fromAnthropicMessages(messages: readonly unknown[], context: AnthropicContext = {}): Trajectory {
  const list = assertMessages(messages, 'Anthropic');
  const turns: Turn[] = [];

  for (let at = 0; at < list.length; at += 1) {
    const message = messageAt(list, at);
    const role = message['role'] as string;
    const content = message['content'];

    if (role === 'assistant') {
      const parsed = anthropicAssistant(content, `Assistant message ${at}`);
      turns.push({ kind: 'assistant', at, ...parsed });
    } else if (role === 'user') {
      const results: PendingResult[] = [];
      const kept: unknown[] = [];
      if (typeof content === 'string') {
        turns.push({ kind: 'input', at, results, messages: [{ role, content }] });
        continue;
      }
      if (!Array.isArray(content)) {
        refuse(`User message ${at} has content ${describe(content)}, and content must be a string or an array of blocks.`);
      }
      for (const block of content as unknown[]) {
        if (isRecord(block) && block['type'] === 'tool_result') {
          results.push({
            id: callId(block['tool_use_id'], `User message ${at}`, 'tool_result block'),
            result: { content: block['content'] ?? null, isError: block['is_error'] === true },
          });
        } else {
          kept.push(block);
        }
      }
      turns.push({ kind: 'input', at, results, messages: kept.length === 0 ? [] : [{ role, content: kept }] });
    } else {
      refuse(
        `Message ${at} has role "${role}", and an Anthropic transcript holds only "user" and "assistant" messages. The system prompt is a request parameter there: pass it as context.system so that it is hashed into the root.`,
      );
    }
  }

  return assemble(turns, { system: context.system ?? null, tools: context.tools ?? null });
}

/**
 * Convert an OpenAI Chat Completions transcript into a trajectory.
 *
 * Each assistant message becomes one step. Its content and `tool_calls` are
 * the action, and the `tool` messages that answer them, plus any other message
 * sent before the next assistant message, are the observation. Arguments are
 * parsed from their JSON string so that two calls differing only in key order
 * key alike, and kept verbatim under `rawArguments` when they do not parse.
 */
export function fromOpenAIMessages(messages: readonly unknown[], context: OpenAIContext = {}): Trajectory {
  const list = assertMessages(messages, 'OpenAI');
  const turns: Turn[] = [];

  for (let at = 0; at < list.length; at += 1) {
    const message = messageAt(list, at);
    const role = message['role'] as string;
    const content = message['content'] ?? null;

    if (role === 'assistant') {
      const calls: PendingCall[] = [];
      const rawCalls = message['tool_calls'] ?? [];
      if (!Array.isArray(rawCalls)) {
        refuse(`Assistant message ${at} has tool_calls ${describe(rawCalls)}, and tool_calls must be an array.`);
      }
      for (const raw of rawCalls as unknown[]) {
        const fn = isRecord(raw) ? raw['function'] : undefined;
        if (!isRecord(raw) || !isRecord(fn)) {
          refuse(
            `Assistant message ${at} holds a tool call that is not a function call: ${describe(raw)}. This adapter maps function tool calls only, and skipping another kind would leave its result with no call to answer.`,
          );
        }
        const name = toolName(fn['name'], `Assistant message ${at}`);
        const args = fn['arguments'];
        let call: ToolCall;
        if (typeof args !== 'string') {
          refuse(`Assistant message ${at} calls "${name}" with arguments ${describe(args)}, and the API delivers arguments as a JSON string.`);
        }
        try {
          call = { name, input: args.trim() === '' ? {} : (JSON.parse(args) as unknown) };
        } catch {
          call = { name, rawArguments: args };
        }
        calls.push({ id: callId(raw['id'], `Assistant message ${at}`, 'tool call'), call });
      }
      turns.push({ kind: 'assistant', at, text: openAIText(content, at), calls });
    } else if (role === 'tool') {
      turns.push({
        kind: 'input',
        at,
        results: [{ id: callId(message['tool_call_id'], `Message ${at}`, 'tool message'), result: { content, isError: false } }],
        messages: [],
      });
    } else if (role === 'user' || role === 'system' || role === 'developer') {
      turns.push({ kind: 'input', at, results: [], messages: [{ role, content }] });
    } else {
      refuse(
        `Message ${at} has role "${role}", and this adapter maps "system", "developer", "user", "assistant", and "tool" messages. A message it cannot place would have to be dropped, and the run replayed without it is a different run.`,
      );
    }
  }

  return assemble(turns, { system: null, tools: context.tools ?? null });
}

function openAIText(content: unknown, at: number): string | null {
  if (content === null) return null;
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    const texts: string[] = [];
    for (const part of content as unknown[]) {
      if (!isRecord(part) || part['type'] !== 'text' || typeof part['text'] !== 'string') {
        refuse(`Assistant message ${at} holds a content part that is not text: ${describe(part)}. This adapter maps text parts only.`);
      }
      texts.push(part['text']);
    }
    return texts.length === 0 ? null : texts.join('');
  }
  refuse(`Assistant message ${at} has content ${describe(content)}, and content must be a string, null, or an array of parts.`);
}

function assemble(turns: readonly Turn[], fixed: { system: unknown; tools: unknown }): Trajectory {
  const prompt: TranscriptMessage[] = [];
  const steps: Step[] = [];

  let open: Extract<Turn, { kind: 'assistant' }> | null = null;
  let answers = new Map<string, ToolResult>();
  let arrived: TranscriptMessage[] = [];

  const close = (): void => {
    if (open === null) return;
    const results: ToolResult[] = [];
    for (const pending of open.calls) {
      const answer = answers.get(pending.id);
      if (answer === undefined) {
        refuse(
          `The call to "${pending.call.name}" in assistant message ${open.at} (id ${pending.id}) has no result anywhere before the next assistant message. A step needs its observation to carry the branch forward, and inventing an empty one would replay as a tool that returned nothing. If the run was cut off mid call, drop that final message and blame the steps that completed.`,
        );
      }
      results.push(answer);
    }
    const names = open.calls.map((pending) => pending.call.name).join('+');
    const action: TranscriptAction = { text: open.text, calls: open.calls.map((pending) => pending.call) };
    const observation: TranscriptObservation = { results, messages: arrived };
    steps.push({ id: `${steps.length}-${names === '' ? 'reply' : names}`, action, observation });
  };

  for (const turn of turns) {
    if (turn.kind === 'assistant') {
      close();
      const ids = new Set<string>();
      for (const pending of turn.calls) {
        if (ids.has(pending.id)) {
          refuse(
            `Assistant message ${turn.at} makes two tool calls with the id ${pending.id}. A result naming that id would answer both, and which call it was really for cannot be recovered.`,
          );
        }
        ids.add(pending.id);
      }
      open = turn;
      answers = new Map();
      arrived = [];
      continue;
    }
    for (const { id, result } of turn.results) {
      const known = open?.calls.some((pending) => pending.id === id) ?? false;
      if (!known) {
        refuse(
          `Message ${turn.at} carries a tool result for id ${id}, and the assistant message before it made no call with that id. A result with no call is an observation of an action that is not in the transcript, usually because the transcript was truncated from the front or two runs were interleaved.`,
        );
      }
      if (answers.has(id)) {
        refuse(
          `Message ${turn.at} carries a second tool result for id ${id}. Two results for one call are two answers to the same question, and choosing between them would be a guess.`,
        );
      }
      answers.set(id, result);
    }
    if (open === null) prompt.push(...turn.messages);
    else arrived.push(...turn.messages);
  }
  close();

  if (steps.length === 0) {
    refuse(
      'The transcript holds no assistant message, so the model never acted and there is no step that could have been decisive. Pass the full exchange including the assistant turns, not only the request that started it.',
    );
  }

  return validateTrajectory({ root: { ...fixed, prompt }, steps });
}

/**
 * Convert the content of one Anthropic response into an action in the adapted
 * shape. This is what an executor returns on the model channel after calling
 * the API for a step the cassette could not answer.
 */
export function anthropicAction(content: unknown): TranscriptAction {
  const parsed = anthropicAssistant(content, 'The response content');
  return { text: parsed.text, calls: parsed.calls.map((pending) => pending.call) };
}

/** The request an executor sends to continue a branch: the root plus everything that has happened on it. */
export interface AnthropicRequest {
  /** Null when the transcript was adapted without a system prompt. Omit it from the request in that case. */
  readonly system: unknown;
  readonly tools: unknown;
  readonly messages: readonly TranscriptMessage[];
}

/**
 * Rebuild the Anthropic messages array for a branch, from the root and the
 * steps taken so far. Pass `trajectory.root` and `request.history`, and the
 * result is what the model would have been sent at that point on this branch,
 * not what it was sent in the recording.
 *
 * Tool call ids are minted from the step and call position, because the
 * originals were never kept and the API only needs each result to name its call.
 */
export function toAnthropicMessages(
  root: unknown,
  steps: readonly { readonly action: unknown; readonly observation: unknown }[],
): AnthropicRequest {
  const fixed = adaptedRoot(root);
  const messages: TranscriptMessage[] = [...fixed.prompt];
  steps.forEach((step, index) => {
    const { action, observation } = adaptedStep(step, index);
    const content: unknown[] = action.text === null ? [] : [{ type: 'text', text: action.text }];
    action.calls.forEach((call, position) => {
      if (!('input' in call)) {
        refuse(
          `Step ${index} calls "${call.name}" with arguments that never parsed as JSON, and an Anthropic tool_use block holds parsed input only. Sending an empty input in its place would show the model a call it did not make.`,
        );
      }
      content.push({ type: 'tool_use', id: `toolu_step${index}_${position}`, name: call.name, input: call.input });
    });
    messages.push({ role: 'assistant', content });
    if (observation.results.length > 0) {
      messages.push({
        role: 'user',
        content: observation.results.map((result, position) => ({
          type: 'tool_result',
          tool_use_id: `toolu_step${index}_${position}`,
          content: result.content,
          is_error: result.isError,
        })),
      });
    }
    messages.push(...observation.messages);
  });
  return { system: fixed.system, tools: fixed.tools, messages };
}

function adaptedRoot(root: unknown): { system: unknown; tools: unknown; prompt: readonly TranscriptMessage[] } {
  if (!isRecord(root) || !Array.isArray(root['prompt'])) {
    refuse(
      `The root is ${describe(root)} rather than the root of an adapted transcript, which holds the system prompt, the tools, and the opening messages. Only a trajectory built by one of the adapters can be turned back into messages, because any other root has no opening messages to send.`,
    );
  }
  return { system: root['system'] ?? null, tools: root['tools'] ?? null, prompt: root['prompt'] as TranscriptMessage[] };
}

function adaptedStep(
  step: { readonly action: unknown; readonly observation: unknown },
  index: number,
): { action: TranscriptAction; observation: TranscriptObservation } {
  const { action, observation } = step;
  if (
    !isRecord(action) ||
    !Array.isArray(action['calls']) ||
    !(action['text'] === null || typeof action['text'] === 'string') ||
    !isRecord(observation) ||
    !Array.isArray(observation['results']) ||
    !Array.isArray(observation['messages'])
  ) {
    refuse(
      `Step ${index} is not in the adapted shape, which is an action of { text, calls } and an observation of { results, messages }. A patch or an executor response in some other shape cannot be rendered as messages without guessing which part of it the model was shown.`,
    );
  }
  if (action['calls'].length !== observation['results'].length) {
    refuse(
      `Step ${index} made ${action['calls'].length} tool calls and holds ${observation['results'].length} results. Results are paired with calls by position, so a missing or extra one would attach every later result to the wrong call.`,
    );
  }
  return { action: action as unknown as TranscriptAction, observation: observation as unknown as TranscriptObservation };
}
