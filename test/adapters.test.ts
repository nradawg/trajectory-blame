import { describe, expect, it } from 'vitest';
import {
  BlameError,
  HALT,
  anthropicAction,
  blame,
  fromAnthropicMessages,
  fromOpenAIMessages,
  recordCassette,
  replayBaseline,
  serializeCassette,
  toAnthropicMessages,
  toolCallAction,
} from '../src/index.js';
import type {
  ReplayRequest,
  ReplayedStep,
  ToolResult,
  TranscriptAction,
  TranscriptObservation,
  Verdict,
} from '../src/index.js';

function codeOf(run: () => unknown): string {
  try {
    run();
  } catch (error) {
    return (error as BlameError).code;
  }
  return 'no error thrown';
}

/** The refund run from the README, as the Anthropic Messages API would have recorded it. */
function anthropicRefund(ids: readonly [string, string] = ['toolu_01A', 'toolu_01B']): unknown[] {
  return [
    { role: 'user', content: 'issue a refund for order 4471' },
    {
      role: 'assistant',
      content: [
        { type: 'text', text: 'Let me find the policy.' },
        { type: 'tool_use', id: ids[0], name: 'search', input: { q: 'refund policy' } },
      ],
    },
    { role: 'user', content: [{ type: 'tool_result', tool_use_id: ids[0], content: 'policies/refunds-2019.md' }] },
    {
      role: 'assistant',
      content: [
        { type: 'thinking', thinking: 'the 2019 file is the only hit', signature: 'c2lnbmF0dXJl' },
        { type: 'tool_use', id: ids[1], name: 'read', input: { path: 'policies/refunds-2019.md' } },
      ],
    },
    { role: 'user', content: [{ type: 'tool_result', tool_use_id: ids[1], content: 'refunds are not permitted' }] },
    { role: 'assistant', content: 'We cannot refund this order.' },
  ];
}

/** The same run as the OpenAI Chat Completions API would have recorded it. */
function openAIRefund(readArguments = '{"path":"policies/refunds-2019.md"}'): unknown[] {
  return [
    { role: 'user', content: 'issue a refund for order 4471' },
    {
      role: 'assistant',
      content: 'Let me find the policy.',
      tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'search', arguments: '{"q":"refund policy"}' } }],
    },
    { role: 'tool', tool_call_id: 'call_1', content: 'policies/refunds-2019.md' },
    {
      role: 'assistant',
      content: null,
      tool_calls: [{ id: 'call_2', type: 'function', function: { name: 'read', arguments: readArguments } }],
    },
    { role: 'tool', tool_call_id: 'call_2', content: 'refunds are not permitted' },
    { role: 'assistant', content: 'We cannot refund this order.' },
  ];
}

function transcriptExecutor(request: ReplayRequest): unknown {
  if (request.channel === 'env') {
    const action = request.action as TranscriptAction;
    const results: ToolResult[] = action.calls.map((call) => {
      const input = call.input as Record<string, unknown>;
      if (call.name === 'read') {
        return {
          content: String(input['path']).includes('2026')
            ? 'refunds within 90 days are permitted'
            : 'refunds are not permitted',
          isError: false,
        };
      }
      if (call.name === 'refund') return { content: 'refunded order 4471', isError: false };
      return { content: 'policies/refunds-2019.md', isError: false };
    });
    return { results, messages: [] } satisfies TranscriptObservation;
  }
  const last = request.history[request.history.length - 1]?.observation as TranscriptObservation | undefined;
  const seen = last?.results[0]?.content;
  if (typeof seen !== 'string') return HALT;
  return seen.includes('are permitted')
    ? toolCallAction('refund', { order: 4471 })
    : { text: 'We cannot refund this order.', calls: [] };
}

function transcriptJudge(steps: readonly ReplayedStep[]): Verdict {
  const refunded = steps.some((step) => (step.action as TranscriptAction).calls.some((call) => call.name === 'refund'));
  return refunded ? { failed: false } : { failed: true, reason: 'the refund tool was never called' };
}

describe('adapting an Anthropic Messages transcript', () => {
  it('turns each assistant message into one step', () => {
    const trajectory = fromAnthropicMessages(anthropicRefund());
    expect(trajectory.steps.map((step) => step.id)).toEqual(['0-search', '1-read', '2-reply']);
    expect(trajectory.steps[0]?.action).toEqual({
      text: 'Let me find the policy.',
      calls: [{ name: 'search', input: { q: 'refund policy' } }],
    });
    expect(trajectory.steps[0]?.observation).toEqual({
      results: [{ content: 'policies/refunds-2019.md', isError: false }],
      messages: [],
    });
    expect(trajectory.steps[2]?.action).toEqual({ text: 'We cannot refund this order.', calls: [] });
    expect(trajectory.steps[2]?.observation).toEqual({ results: [], messages: [] });
  });

  it('puts the system prompt, the tools, and the opening messages in the root', () => {
    const tools = [{ name: 'search', input_schema: { type: 'object' } }];
    const trajectory = fromAnthropicMessages(anthropicRefund(), { system: 'You are a support agent.', tools });
    expect(trajectory.root).toEqual({
      system: 'You are a support agent.',
      tools,
      prompt: [{ role: 'user', content: 'issue a refund for order 4471' }],
    });
  });

  it('keys two tasks apart when only the system prompt differs', () => {
    const one = recordCassette(fromAnthropicMessages(anthropicRefund(), { system: 'Be brief.' }));
    const two = recordCassette(fromAnthropicMessages(anthropicRefund(), { system: 'Be thorough.' }));
    expect(one.root).not.toBe(two.root);
  });

  it('leaves tool call ids and thinking signatures out of every key', () => {
    const trajectory = fromAnthropicMessages(anthropicRefund());
    const text = JSON.stringify(trajectory);
    expect(text).not.toContain('toolu_');
    expect(text).not.toContain('c2lnbmF0dXJl');
    const again = fromAnthropicMessages(anthropicRefund(['toolu_02X', 'toolu_02Y']));
    expect(serializeCassette(recordCassette(again))).toBe(serializeCassette(recordCassette(trajectory)));
  });

  it('orders parallel results by the call they answer, not by where they were listed', () => {
    const trajectory = fromAnthropicMessages([
      { role: 'user', content: 'compare the two policies' },
      {
        role: 'assistant',
        content: [
          { type: 'tool_use', id: 'a', name: 'read', input: { path: '2019.md' } },
          { type: 'tool_use', id: 'b', name: 'read', input: { path: '2026.md' } },
        ],
      },
      {
        role: 'user',
        content: [
          { type: 'tool_result', tool_use_id: 'b', content: 'new' },
          { type: 'tool_result', tool_use_id: 'a', content: 'old', is_error: true },
          { type: 'text', text: 'and be quick' },
        ],
      },
    ]);
    expect(trajectory.steps[0]?.id).toBe('0-read+read');
    expect(trajectory.steps[0]?.observation).toEqual({
      results: [
        { content: 'old', isError: true },
        { content: 'new', isError: false },
      ],
      messages: [{ role: 'user', content: [{ type: 'text', text: 'and be quick' }] }],
    });
  });

  it('replays its own recording with a total cache hit', async () => {
    const trajectory = fromAnthropicMessages(anthropicRefund());
    const result = await replayBaseline(trajectory, recordCassette(trajectory));
    expect(result.liveResponses).toBe(0);
    expect(result.steps).toHaveLength(3);
  });

  it('finds the decisive step of a transcript end to end', async () => {
    const trajectory = fromAnthropicMessages(anthropicRefund());
    const report = await blame(trajectory, {
      cassette: recordCassette(trajectory),
      candidates: [
        { stepIndex: 2, action: { text: 'Sorry, we cannot refund this order.', calls: [] } },
        { stepIndex: 1, action: toolCallAction('read', { path: 'policies/refunds-2026.md' }) },
      ],
      judge: transcriptJudge,
      executor: transcriptExecutor,
    });
    expect(report.verdict).toBe('decisive');
    expect(report.blamed?.stepIndex).toBe(1);
    expect(report.blamed?.stepId).toBe('1-read');
    expect(report.alsoDecisive).toEqual([]);
  });
});

describe('adapting an OpenAI Chat Completions transcript', () => {
  it('produces the same trajectory as the same run recorded through Anthropic', () => {
    expect(fromOpenAIMessages(openAIRefund())).toEqual(fromAnthropicMessages(anthropicRefund()));
  });

  it('parses arguments so that key order and whitespace stop mattering', () => {
    const one = fromOpenAIMessages([
      { role: 'user', content: 'go' },
      { role: 'assistant', tool_calls: [{ id: 'c', type: 'function', function: { name: 'f', arguments: '{"a":1,"b":2}' } }] },
      { role: 'tool', tool_call_id: 'c', content: 'ok' },
    ]);
    const two = fromOpenAIMessages([
      { role: 'user', content: 'go' },
      { role: 'assistant', tool_calls: [{ id: 'd', type: 'function', function: { name: 'f', arguments: '{ "b": 2, "a": 1 }' } }] },
      { role: 'tool', tool_call_id: 'd', content: 'ok' },
    ]);
    expect([...recordCassette(two).entries.keys()]).toEqual([...recordCassette(one).entries.keys()]);
  });

  it('keeps malformed arguments verbatim instead of refusing or coercing them', () => {
    const trajectory = fromOpenAIMessages(openAIRefund('{"path": "policies/refunds-2019.md"'));
    expect((trajectory.steps[1]?.action as TranscriptAction).calls).toEqual([
      { name: 'read', rawArguments: '{"path": "policies/refunds-2019.md"' },
    ]);
  });

  it('keeps malformed arguments apart from a string argument with the same text', () => {
    const run = (args: string) =>
      recordCassette(
        fromOpenAIMessages([
          { role: 'user', content: 'go' },
          { role: 'assistant', tool_calls: [{ id: 'c', type: 'function', function: { name: 'f', arguments: args } }] },
          { role: 'tool', tool_call_id: 'c', content: 'ok' },
        ]),
      );
    expect(serializeCassette(run('oops'))).not.toBe(serializeCassette(run('"oops"')));
  });

  it('files system and developer messages before the first turn under the root', () => {
    const trajectory = fromOpenAIMessages(
      [{ role: 'system', content: 'You are a support agent.' }, ...openAIRefund()],
      { tools: [{ type: 'function', function: { name: 'search' } }] },
    );
    expect(trajectory.root).toEqual({
      system: null,
      tools: [{ type: 'function', function: { name: 'search' } }],
      prompt: [
        { role: 'system', content: 'You are a support agent.' },
        { role: 'user', content: 'issue a refund for order 4471' },
      ],
    });
  });

  it('carries a user follow up as part of the observation of the turn it answers', () => {
    const trajectory = fromOpenAIMessages([
      { role: 'user', content: 'refund order 4471' },
      { role: 'assistant', content: 'Which card?' },
      { role: 'user', content: 'the one ending 4242' },
      { role: 'assistant', content: 'Done.' },
    ]);
    expect(trajectory.steps.map((step) => step.id)).toEqual(['0-reply', '1-reply']);
    expect(trajectory.steps[0]?.observation).toEqual({
      results: [],
      messages: [{ role: 'user', content: 'the one ending 4242' }],
    });
  });
});

describe('refusing a transcript that cannot be mapped faithfully', () => {
  const opening = { role: 'user', content: 'go' };
  const call = { role: 'assistant', content: [{ type: 'tool_use', id: 'a', name: 'read', input: {} }] };
  const answer = { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'a', content: 'ok' }] };

  it('refuses something that is not a messages array', () => {
    expect(codeOf(() => fromAnthropicMessages({ messages: [] } as unknown as unknown[]))).toBe('BAD_TRANSCRIPT');
    expect(codeOf(() => fromOpenAIMessages('[]' as unknown as unknown[]))).toBe('BAD_TRANSCRIPT');
  });

  it('refuses a transcript in which the model never acted', () => {
    expect(codeOf(() => fromAnthropicMessages([opening]))).toBe('BAD_TRANSCRIPT');
    expect(codeOf(() => fromOpenAIMessages([]))).toBe('BAD_TRANSCRIPT');
  });

  it('refuses a tool call that was never answered', () => {
    expect(codeOf(() => fromAnthropicMessages([opening, call]))).toBe('BAD_TRANSCRIPT');
    expect(codeOf(() => fromAnthropicMessages([opening, call, { role: 'assistant', content: 'done' }]))).toBe(
      'BAD_TRANSCRIPT',
    );
  });

  it('refuses a result that answers no call in the preceding turn', () => {
    expect(codeOf(() => fromAnthropicMessages([answer, { role: 'assistant', content: 'done' }]))).toBe('BAD_TRANSCRIPT');
    expect(
      codeOf(() =>
        fromOpenAIMessages([opening, { role: 'assistant', content: 'hi' }, { role: 'tool', tool_call_id: 'x', content: 'ok' }]),
      ),
    ).toBe('BAD_TRANSCRIPT');
  });

  it('refuses two results for one call and two calls with one id', () => {
    expect(codeOf(() => fromAnthropicMessages([opening, call, answer, answer]))).toBe('BAD_TRANSCRIPT');
    const twice = { role: 'assistant', content: [...call.content, ...call.content] };
    expect(codeOf(() => fromAnthropicMessages([opening, twice, answer]))).toBe('BAD_TRANSCRIPT');
  });

  it('refuses a block type it would otherwise have to drop', () => {
    const server = { role: 'assistant', content: [{ type: 'server_tool_use', id: 's', name: 'web_search', input: {} }] };
    expect(codeOf(() => fromAnthropicMessages([opening, server]))).toBe('BAD_TRANSCRIPT');
  });

  it('refuses a role the API does not have', () => {
    expect(codeOf(() => fromAnthropicMessages([{ role: 'system', content: 'be brief' }, opening]))).toBe('BAD_TRANSCRIPT');
    expect(codeOf(() => fromOpenAIMessages([opening, { role: 'function', name: 'f', content: 'ok' }]))).toBe(
      'BAD_TRANSCRIPT',
    );
  });

  it('says which call is missing its result', () => {
    try {
      fromAnthropicMessages([opening, call]);
      expect.unreachable();
    } catch (error) {
      expect((error as BlameError).message).toContain('"read"');
      expect((error as BlameError).message).toContain('assistant message 1');
    }
  });

  it('reports an unencodable tool input against the step that holds it', () => {
    const bad = { role: 'assistant', content: [{ type: 'tool_use', id: 'a', name: 'read', input: { at: Number.NaN } }] };
    expect(codeOf(() => fromAnthropicMessages([opening, bad, answer]))).toBe('UNENCODABLE_VALUE');
  });
});

describe('turning a branch back into a request', () => {
  it('rebuilds messages that adapt to the trajectory they came from', () => {
    const trajectory = fromAnthropicMessages(anthropicRefund(), { system: 'Be brief.', tools: [{ name: 'search' }] });
    const request = toAnthropicMessages(trajectory.root, trajectory.steps);
    expect(request.system).toBe('Be brief.');
    expect(request.tools).toEqual([{ name: 'search' }]);
    expect(fromAnthropicMessages(request.messages, { system: request.system, tools: request.tools })).toEqual(trajectory);
  });

  it('round trips parallel calls, error results, and user follow ups', () => {
    const trajectory = fromAnthropicMessages([
      { role: 'user', content: 'compare the two policies' },
      {
        role: 'assistant',
        content: [
          { type: 'text', text: 'Reading both.' },
          { type: 'tool_use', id: 'a', name: 'read', input: { path: '2019.md' } },
          { type: 'tool_use', id: 'b', name: 'read', input: { path: '2026.md' } },
        ],
      },
      {
        role: 'user',
        content: [
          { type: 'tool_result', tool_use_id: 'b', content: 'new' },
          { type: 'tool_result', tool_use_id: 'a', content: 'old', is_error: true },
          { type: 'text', text: 'and be quick' },
        ],
      },
      { role: 'assistant', content: 'The 2026 policy permits refunds.' },
    ]);
    const request = toAnthropicMessages(trajectory.root, trajectory.steps);
    expect(fromAnthropicMessages(request.messages)).toEqual(trajectory);
  });

  it('ends on the last tool result when given the history of a branch in progress', () => {
    const trajectory = fromAnthropicMessages(anthropicRefund());
    const request = toAnthropicMessages(trajectory.root, trajectory.steps.slice(0, 1));
    expect(request.messages).toEqual([
      { role: 'user', content: 'issue a refund for order 4471' },
      {
        role: 'assistant',
        content: [
          { type: 'text', text: 'Let me find the policy.' },
          { type: 'tool_use', id: 'toolu_step0_0', name: 'search', input: { q: 'refund policy' } },
        ],
      },
      {
        role: 'user',
        content: [
          { type: 'tool_result', tool_use_id: 'toolu_step0_0', content: 'policies/refunds-2019.md', is_error: false },
        ],
      },
    ]);
  });

  it('renders what happened on the patched branch rather than what was recorded', async () => {
    const trajectory = fromAnthropicMessages(anthropicRefund());
    const sent: unknown[] = [];
    await blame(trajectory, {
      cassette: recordCassette(trajectory),
      candidates: [{ stepIndex: 1, action: toolCallAction('read', { path: 'policies/refunds-2026.md' }) }],
      judge: transcriptJudge,
      executor: (request) => {
        if (request.channel === 'model') sent.push(toAnthropicMessages(trajectory.root, request.history).messages);
        return transcriptExecutor(request);
      },
    });
    const text = JSON.stringify(sent[0]);
    expect(text).toContain('refunds within 90 days are permitted');
    expect(text).not.toContain('refunds are not permitted');
  });

  it('converts response content into an action without its ids', () => {
    expect(
      anthropicAction([
        { type: 'thinking', thinking: 'the policy allows it', signature: 'c2ln' },
        { type: 'text', text: 'Refunding now.' },
        { type: 'tool_use', id: 'toolu_09Z', name: 'refund', input: { order: 4471 } },
      ]),
    ).toEqual(toolCallAction('refund', { order: 4471 }, 'Refunding now.'));
    expect(anthropicAction('Done.')).toEqual({ text: 'Done.', calls: [] });
  });

  it('refuses a root or a step that no adapter produced', () => {
    const trajectory = fromAnthropicMessages(anthropicRefund());
    expect(codeOf(() => toAnthropicMessages({ task: 'refund' }, trajectory.steps))).toBe('BAD_TRANSCRIPT');
    expect(
      codeOf(() => toAnthropicMessages(trajectory.root, [{ action: { tool: 'read' }, observation: 'text' }])),
    ).toBe('BAD_TRANSCRIPT');
    expect(
      codeOf(() =>
        toAnthropicMessages(trajectory.root, [
          { action: toolCallAction('read', {}), observation: { results: [], messages: [] } },
        ]),
      ),
    ).toBe('BAD_TRANSCRIPT');
  });

  it('refuses to render malformed OpenAI arguments as parsed Anthropic input', () => {
    const trajectory = fromOpenAIMessages(openAIRefund('{"path": '));
    expect(codeOf(() => toAnthropicMessages(trajectory.root, trajectory.steps))).toBe('BAD_TRANSCRIPT');
  });
});
