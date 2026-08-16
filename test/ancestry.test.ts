import { describe, expect, it } from 'vitest';
import { BlameError, ancestryChain, canonical, isKey, recordCassette } from '../src/index.js';
import type { Trajectory } from '../src/index.js';
import { refundTrajectory } from './fixture.js';

function chainOf(actions: unknown[]): string[] {
  const trajectory: Trajectory = {
    root: 'root',
    steps: actions.map((action, i) => ({ id: `s${i}`, action, observation: null })),
  };
  return ancestryChain(trajectory).links.map((link) => link.context);
}

describe('canonical encoding', () => {
  it('normalizes object key order', () => {
    expect(canonical({ a: 1, b: 2 }, 'x')).toBe(canonical({ b: 2, a: 1 }, 'x'));
  });

  it('keeps array order significant', () => {
    expect(canonical([1, 2], 'x')).not.toBe(canonical([2, 1], 'x'));
  });

  it('separates a string from a number that prints the same', () => {
    expect(canonical('1', 'x')).not.toBe(canonical(1, 'x'));
  });

  it('separates an empty object from an empty array', () => {
    expect(canonical({}, 'x')).not.toBe(canonical([], 'x'));
  });

  it('length prefixes strings so concatenation cannot be reparsed', () => {
    expect(canonical(['ab', 'c'], 'x')).not.toBe(canonical(['a', 'bc'], 'x'));
  });

  it('length prefixes object keys against value bleed', () => {
    expect(canonical({ ab: 'c' }, 'x')).not.toBe(canonical({ a: 'bc' }, 'x'));
  });

  it('treats negative zero as zero because JSON cannot carry the difference', () => {
    expect(canonical(-0, 'x')).toBe(canonical(0, 'x'));
  });

  it('refuses undefined', () => {
    expect(() => canonical({ limit: undefined }, 'x')).toThrowError(BlameError);
    try {
      canonical({ limit: undefined }, 'x');
    } catch (error) {
      expect((error as BlameError).code).toBe('UNENCODABLE_VALUE');
      expect((error as BlameError).message).toContain('x.limit');
    }
  });

  it('refuses NaN and the infinities', () => {
    for (const value of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
      expect(() => canonical(value, 'x')).toThrowError(/no canonical form/);
    }
  });

  it('refuses a BigInt', () => {
    expect(() => canonical(10n, 'x')).toThrowError(/BigInt/);
  });

  it('refuses a symbol and a function', () => {
    expect(() => canonical(Symbol('s'), 'x')).toThrowError(/symbol/);
    expect(() => canonical(() => 1, 'x')).toThrowError(/function/);
  });

  it('refuses a Map, a Set, a Date and a RegExp rather than flattening them to {}', () => {
    for (const value of [new Map(), new Set(), new Date(0), /a/]) {
      expect(() => canonical(value, 'x')).toThrowError(BlameError);
    }
  });

  it('refuses a class instance and names its constructor', () => {
    class ToolCall {}
    expect(() => canonical(new ToolCall(), 'x')).toThrowError(/ToolCall/);
  });

  it('refuses symbol keyed properties that would be silently dropped', () => {
    const value: Record<string, unknown> = { a: 1 };
    (value as Record<symbol, unknown>)[Symbol('hidden')] = 2;
    expect(() => canonical(value, 'x')).toThrowError(/symbol keyed/);
  });

  it('refuses a cycle', () => {
    const value: Record<string, unknown> = {};
    value['self'] = value;
    try {
      canonical(value, 'x');
      expect.unreachable('a cycle has no finite encoding');
    } catch (error) {
      expect((error as BlameError).code).toBe('CYCLE');
    }
  });

  it('refuses a value nested past the depth limit', () => {
    let value: unknown = 1;
    for (let i = 0; i < 60; i += 1) value = { deeper: value };
    try {
      canonical(value, 'x');
      expect.unreachable('60 levels is past the limit');
    } catch (error) {
      expect((error as BlameError).code).toBe('DEPTH_LIMIT');
    }
  });

  it('accepts nesting under the depth limit', () => {
    let value: unknown = 1;
    for (let i = 0; i < 20; i += 1) value = { deeper: value };
    expect(typeof canonical(value, 'x')).toBe('string');
  });

  it('refuses a lone surrogate that UTF-8 would collapse to U+FFFD', () => {
    expect(() => canonical('a\uD800b', 'x')).toThrowError(/unpaired surrogate/);
    expect(() => canonical('a\uDC00b', 'x')).toThrowError(/unpaired surrogate/);
  });

  it('accepts a paired surrogate', () => {
    expect(typeof canonical('a😀b', 'x')).toBe('string');
  });
});

describe('the ancestry chain', () => {
  it('produces 64 character hex keys', () => {
    const chain = ancestryChain(refundTrajectory());
    expect(isKey(chain.root)).toBe(true);
    for (const link of chain.links) {
      expect(isKey(link.modelKey)).toBe(true);
      expect(isKey(link.envKey)).toBe(true);
      expect(isKey(link.context)).toBe(true);
    }
  });

  it('is stable across two builds of the same trajectory', () => {
    const a = ancestryChain(refundTrajectory());
    const b = ancestryChain(refundTrajectory());
    expect(a.links.map((l) => l.context)).toEqual(b.links.map((l) => l.context));
  });

  it('changes every context after a changed action, and none before it', () => {
    const before = ancestryChain(refundTrajectory()).links;
    const patched = refundTrajectory();
    const steps = [...patched.steps];
    steps[1] = { ...(steps[1] as (typeof steps)[number]), action: { tool: 'read', path: 'other' } };
    const after = ancestryChain({ root: patched.root, steps }).links;

    expect(after[0]?.context).toBe(before[0]?.context);
    expect(after[1]?.context).not.toBe(before[1]?.context);
    expect(after[2]?.context).not.toBe(before[2]?.context);
    // The environment key at the patched step must move too. If it does not,
    // the replay serves the observation of a call this branch never makes.
    expect(after[1]?.envKey).not.toBe(before[1]?.envKey);
    expect(after[1]?.modelKey).toBe(before[1]?.modelKey);
    expect(after[2]?.modelKey).not.toBe(before[2]?.modelKey);
  });

  it('changes every context after a changed observation', () => {
    const before = ancestryChain(refundTrajectory()).links;
    const patched = refundTrajectory();
    const steps = [...patched.steps];
    steps[0] = { ...(steps[0] as (typeof steps)[number]), observation: { hits: [] } };
    const after = ancestryChain({ root: patched.root, steps }).links;
    expect(after[0]?.envKey).toBe(before[0]?.envKey);
    expect(after[0]?.context).not.toBe(before[0]?.context);
    expect(after[1]?.modelKey).not.toBe(before[1]?.modelKey);
  });

  it('changes every key when the root changes', () => {
    const before = ancestryChain(refundTrajectory()).links;
    const other = refundTrajectory();
    const after = ancestryChain({ root: { task: 'something else' }, steps: other.steps }).links;
    expect(after[0]?.modelKey).not.toBe(before[0]?.modelKey);
  });

  it('ignores the step id, because renaming a step does not change what happened', () => {
    const before = ancestryChain(refundTrajectory()).links;
    const renamed = refundTrajectory();
    const steps = renamed.steps.map((step, i) => ({ ...step, id: `renamed-${i}` }));
    const after = ancestryChain({ root: renamed.root, steps }).links;
    expect(after.map((l) => l.context)).toEqual(before.map((l) => l.context));
  });

  it('does not confuse a split action list with a joined one', () => {
    expect(chainOf(['ab', 'c'])[1]).not.toBe(chainOf(['a', 'bc'])[1]);
  });

  it('does not let an action and an observation trade places', () => {
    const a = ancestryChain({
      root: 'r',
      steps: [{ id: 's', action: 'x', observation: 'y' }],
    }).links[0]?.context;
    const b = ancestryChain({
      root: 'r',
      steps: [{ id: 's', action: 'y', observation: 'x' }],
    }).links[0]?.context;
    expect(a).not.toBe(b);
  });

  it('never reuses one digest for two roles at the same point', () => {
    const link = ancestryChain(refundTrajectory()).links[0];
    const digests = new Set([link?.prefix, link?.modelKey, link?.envKey, link?.context]);
    expect(digests.size).toBe(4);
  });

  it('gives a repaired branch a cassette with no key in common past the repair', () => {
    const original = recordCassette(refundTrajectory());
    const repaired = refundTrajectory();
    const steps = [...repaired.steps];
    steps[1] = {
      ...(steps[1] as (typeof steps)[number]),
      action: { tool: 'read', path: 'policies/refunds-2026.md' },
      observation: { text: 'refunds within 90 days are permitted' },
    };
    const patchedChain = ancestryChain({ root: repaired.root, steps }).links;
    expect(original.entries.has(patchedChain[1]?.envKey ?? '')).toBe(false);
    expect(original.entries.has(patchedChain[2]?.modelKey ?? '')).toBe(false);
    expect(original.entries.has(patchedChain[0]?.modelKey ?? '')).toBe(true);
  });
});
