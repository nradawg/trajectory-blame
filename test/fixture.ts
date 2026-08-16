import { HALT } from '../src/index.js';
import type { ReplayRequest, Trajectory, Verdict, ReplayedStep } from '../src/index.js';

/**
 * A three step refund agent that fails because step 1 reads the 2019 policy.
 * Repairing step 0 (search for the current policy) or step 1 (read the current
 * policy) both save the run. Repairing step 2 does not.
 */
export function refundTrajectory(): Trajectory {
  return {
    root: { task: 'issue a refund for order 4471', tools: ['search', 'read', 'refund', 'reply'] },
    steps: [
      {
        id: 'search-policy',
        action: { tool: 'search', q: 'refund policy' },
        observation: { hits: ['policies/refunds-2019.md'] },
      },
      {
        id: 'read-policy',
        action: { tool: 'read', path: 'policies/refunds-2019.md' },
        observation: { text: 'refunds are not permitted' },
      },
      {
        id: 'answer',
        action: { tool: 'reply', text: 'we cannot refund this order' },
        observation: { status: 'sent' },
      },
    ],
  };
}

/** A live environment and model, deterministic given the branch it is asked about. */
export function refundExecutor(request: ReplayRequest): unknown {
  if (request.channel === 'env') {
    const action = request.action as Record<string, unknown>;
    switch (action['tool']) {
      case 'search':
        return String(action['q']).includes('2026')
          ? { hits: ['policies/refunds-2026.md'] }
          : { hits: ['policies/refunds-2019.md'] };
      case 'read':
        return String(action['path']).includes('2026')
          ? { text: 'refunds within 90 days are permitted' }
          : { text: 'refunds are not permitted' };
      case 'refund':
        return { refunded: true, order: 4471 };
      case 'reply':
        return { status: 'sent' };
      default:
        return { status: 'unknown tool' };
    }
  }

  const last = request.history[request.history.length - 1];
  const observed = last?.observation as Record<string, unknown> | undefined;
  if (observed === undefined) return HALT;
  const hits = observed['hits'];
  if (Array.isArray(hits)) return { tool: 'read', path: String(hits[0]) };
  const text = observed['text'];
  if (typeof text === 'string') {
    return text.includes('are permitted')
      ? { tool: 'refund', order: 4471 }
      : { tool: 'reply', text: 'we cannot refund this order' };
  }
  return HALT;
}

export function refundJudge(steps: readonly ReplayedStep[]): Verdict {
  const paid = steps.some(
    (step) => (step.observation as Record<string, unknown> | null)?.['refunded'] === true,
  );
  return paid ? { failed: false } : { failed: true, reason: 'no refund was ever issued' };
}

export const readCurrentPolicy = { tool: 'read', path: 'policies/refunds-2026.md' };
export const searchCurrentPolicy = { tool: 'search', q: 'refund policy 2026' };
export const politerReply = { tool: 'reply', text: 'sorry, we cannot refund this order' };
