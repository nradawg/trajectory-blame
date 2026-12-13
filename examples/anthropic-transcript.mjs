// Blame a failed run recorded through the Anthropic Messages API.
//
//   npm run build && node examples/anthropic-transcript.mjs
//
// The executor below is scripted so that the example runs offline. In real use
// it is the one place that calls your model (channel "model") and your tools
// (channel "env"), and it is only reached for requests the recording cannot
// answer, which is everything downstream of the patched step.
import { HALT, blame, fromAnthropicMessages, recordCassette, toolCallAction } from '../dist/index.js';

const system = 'You are a support agent. Check the refund policy before answering.';

const messages = [
  { role: 'user', content: 'issue a refund for order 4471' },
  {
    role: 'assistant',
    content: [
      { type: 'text', text: 'Let me find the policy.' },
      { type: 'tool_use', id: 'toolu_01A', name: 'search', input: { q: 'refund policy' } },
    ],
  },
  { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_01A', content: 'policies/refunds-2019.md' }] },
  {
    role: 'assistant',
    content: [{ type: 'tool_use', id: 'toolu_01B', name: 'read', input: { path: 'policies/refunds-2019.md' } }],
  },
  { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_01B', content: 'refunds are not permitted' }] },
  { role: 'assistant', content: 'We cannot refund this order.' },
];

const tools = {
  search: ({ q }) => (q.includes('2026') ? 'policies/refunds-2026.md' : 'policies/refunds-2019.md'),
  read: ({ path }) => (path.includes('2026') ? 'refunds within 90 days are permitted' : 'refunds are not permitted'),
  refund: ({ order }) => `refunded order ${order}`,
};

function executor(request) {
  if (request.channel === 'env') {
    const results = request.action.calls.map((call) => ({ content: tools[call.name](call.input), isError: false }));
    return { results, messages: [] };
  }
  // Stand in for the model: decide the next action from the last tool result.
  const seen = request.history.at(-1)?.observation.results[0]?.content;
  if (typeof seen !== 'string') return HALT;
  if (seen.endsWith('.md')) return toolCallAction('read', { path: seen });
  if (seen.includes('are permitted')) return toolCallAction('refund', { order: 4471 });
  return { text: 'We cannot refund this order.', calls: [] };
}

const judge = (steps) =>
  steps.some((step) => step.action.calls.some((call) => call.name === 'refund'))
    ? { failed: false }
    : { failed: true, reason: 'the refund tool was never called' };

const trajectory = fromAnthropicMessages(messages, { system, tools: Object.keys(tools) });

const report = await blame(trajectory, {
  cassette: recordCassette(trajectory),
  candidates: [
    { stepIndex: 2, action: { text: 'Sorry, we cannot refund this order.', calls: [] }, label: 'apologise' },
    { stepIndex: 1, action: toolCallAction('read', { path: 'policies/refunds-2026.md' }), label: 'read the 2026 policy' },
    { stepIndex: 0, action: toolCallAction('search', { q: 'refund policy 2026' }), label: 'search for the 2026 policy' },
  ],
  judge,
  executor,
  liveCache: new Map(),
});

console.log(report.explain());
