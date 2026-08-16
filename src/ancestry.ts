/**
 * Ancestry keys.
 *
 * A replay cassette maps "a request the agent made" to "the response it got".
 * The obvious key for that map is the step index, or a hash of the step's own
 * prompt. Both are wrong the moment you intervene, and wrong in a way that
 * never surfaces as an error.
 *
 * Patch the action at step 3 and replay. Under index keying, step 3's
 * environment lookup still hits the entry recorded for the original action, so
 * the tool "returns" the result of a call that was never made. Step 4's model
 * lookup still hits the entry recorded under the original prefix, so the agent
 * says something that only makes sense if the patch never happened. The replay
 * completes, the judge reads a coherent transcript, and the blame report names
 * a step with total confidence. Nothing in that pipeline can notice, because
 * every stale response is a perfectly valid response to a question nobody
 * asked.
 *
 * The fix is to make the key cover the entire causal ancestry of the request,
 * so that a patched descendant is cache invalid by construction rather than by
 * remembering to invalidate it:
 *
 *   context(0) = H(root)
 *   modelKey(i)   = H(context(i - 1))
 *   envKey(i)     = H(context(i - 1), action(i))
 *   context(i)    = H(context(i - 1), action(i), observation(i))
 *
 * Change the action at step i and context(i) changes, therefore context(i + 1)
 * changes, therefore every key downstream changes. There is no invalidation
 * pass to forget to run. A stale entry cannot be found because the lookup no
 * longer knows its name.
 *
 * Two properties make that argument hold rather than merely sound good:
 *
 *   DOMAIN SEPARATION  each of the four hashes above carries a distinct
 *                      prefix, so a context digest can never be mistaken for a
 *                      model key over the same bytes.
 *   LENGTH PREFIXING   every component written into a hash input is preceded
 *                      by its length, so concatenation cannot be reparsed two
 *                      ways. Without it, the actions ['ab', 'c'] and
 *                      ['a', 'bc'] would produce the same context and two
 *                      genuinely different branches would share a cache.
 */
import { createHash } from 'node:crypto';
import { BlameError } from './errors.js';

const DOMAIN = 'trajectory-blame/v1';

/**
 * Deep enough for any realistic tool call payload, shallow enough that a
 * pathological value fails with a readable error instead of a stack overflow
 * thrown from somewhere inside the encoder.
 */
const MAX_DEPTH = 48;

/**
 * A surrogate that is not part of a pair has no UTF-8 encoding. Node replaces
 * it with U+FFFD on the way into the hash, so two different strings would hash
 * to the same digest. That is a silent key collision between two different
 * branches, which is exactly the failure this file exists to prevent.
 */
const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;

const CONTROL_CHARS = /[\u0000-\u001f\u007f]/;

export function sha256Hex(text: string): string {
  return createHash('sha256').update(text, 'utf8').digest('hex');
}

/** Write one component into a hash input so concatenation stays unambiguous. */
function field(text: string): string {
  return `${text.length}:${text}`;
}

/**
 * Encode a value to the single string that stands for it, or throw explaining
 * why it has none. `path` only exists to make that error point somewhere.
 */
export function canonical(value: unknown, path: string): string {
  return encode(value, path, new Set<object>(), 0);
}

function encode(value: unknown, path: string, seen: Set<object>, depth: number): string {
  if (depth > MAX_DEPTH) {
    throw new BlameError(
      'DEPTH_LIMIT',
      `The value at ${path} nests deeper than ${MAX_DEPTH} levels, which is past the point where this encoder will walk it. A step payload that deep is almost always a whole object graph that was handed in by accident rather than an action or an observation. Record a projection of the payload that holds only the fields the agent actually reacted to.`,
    );
  }

  if (value === null) return 'z';

  switch (typeof value) {
    case 'boolean':
      return value ? 'b1' : 'b0';

    case 'number': {
      if (!Number.isFinite(value)) {
        throw new BlameError(
          'UNENCODABLE_VALUE',
          `The value at ${path} is ${String(value)}, which has no canonical form here. NaN is not equal to itself, so a key derived from it would not be stable across a replay, and the two infinities are indistinguishable from the strings they print as. Record the number that the agent actually saw, or record null and put the reason in a sibling field.`,
        );
      }
      // Object.is separates -0 from 0, and JSON does not. A cassette has to
      // survive being written to disk and read back, so a distinction that
      // cannot make the round trip must not be allowed to change a key.
      return `n${field(Object.is(value, -0) ? '0' : String(value))}`;
    }

    case 'string': {
      if (LONE_SURROGATE.test(value)) {
        throw new BlameError(
          'UNENCODABLE_VALUE',
          `The string at ${path} contains an unpaired surrogate code unit. Encoding it as UTF-8 replaces that unit with U+FFFD, so two different strings would produce the same ancestry key and two different branches would silently share a cached response. Repair the string before recording the step, or replace the unpaired unit with its escaped text.`,
        );
      }
      return `s${field(value)}`;
    }

    case 'undefined':
      throw new BlameError(
        'UNENCODABLE_VALUE',
        `The value at ${path} is undefined. An absent key and a key explicitly set to undefined would encode identically, so a step that set a field to undefined and a step that never mentioned it would share an ancestry key, and a patched branch would then reuse the unpatched response. Use null for "present and empty", or delete the key before recording the step.`,
      );

    case 'bigint':
      throw new BlameError(
        'UNENCODABLE_VALUE',
        `The value at ${path} is a BigInt, which JSON cannot carry, so a cassette holding it could not be written to disk and read back unchanged. Record it as a string in whatever base the agent saw it in.`,
      );

    case 'symbol':
      throw new BlameError(
        'UNENCODABLE_VALUE',
        `The value at ${path} is a symbol. Symbols have no serialized identity, so two distinct symbols with the same description would key the same and two identical symbols across two processes would key differently. Record the description as a plain string.`,
      );

    case 'function':
      throw new BlameError(
        'UNENCODABLE_VALUE',
        `The value at ${path} is a function. A function's behaviour is not visible to a hash, so two different implementations would produce the same ancestry key. Record the name or the source digest of the function instead of the function.`,
      );

    default:
      return encodeObject(value as object, path, seen, depth);
  }
}

function encodeObject(value: object, path: string, seen: Set<object>, depth: number): string {
  if (seen.has(value)) {
    throw new BlameError(
      'CYCLE',
      `The value at ${path} contains a reference back to itself, so it has no finite encoding and therefore no ancestry key. Break the cycle before recording the step, usually by replacing the back reference with the id of the thing it points at.`,
    );
  }

  if (Array.isArray(value)) {
    seen.add(value);
    // Array order is meaningful (a list of tool calls is not a set of them),
    // so it is preserved rather than normalized.
    const parts: string[] = [`a${value.length}|`];
    for (let i = 0; i < value.length; i += 1) {
      parts.push(field(encode(value[i], `${path}[${i}]`, seen, depth + 1)));
    }
    seen.delete(value);
    return parts.join('');
  }

  const proto: unknown = Object.getPrototypeOf(value);
  if (proto !== Object.prototype && proto !== null) {
    const name = describeConstructor(value);
    throw new BlameError(
      'UNENCODABLE_VALUE',
      `The value at ${path} is a ${name}, and this encoder only walks plain objects and arrays. Walking it by its own enumerable keys would produce {} for a Map, a Set, and a RegExp alike, which means three genuinely different actions would share one ancestry key. Convert it to plain JSON data before recording the step, choosing a shape that keeps whatever the agent actually reacted to.`,
    );
  }

  if (Object.getOwnPropertySymbols(value).length > 0) {
    throw new BlameError(
      'UNENCODABLE_VALUE',
      `The object at ${path} carries symbol keyed properties. Those keys are invisible to Object.keys, so they would be dropped from the encoding and two objects that differ only in them would share an ancestry key. Move that data onto string keys before recording the step.`,
    );
  }

  seen.add(value);
  const record = value as Record<string, unknown>;
  // Key insertion order is not semantic, so it is normalized away. Otherwise
  // the same action built by two code paths would key differently and a
  // baseline replay would miss the cassette for no real reason.
  const keys = Object.keys(record).sort();
  const parts: string[] = [`o${keys.length}|`];
  for (const key of keys) {
    parts.push(field(`s${field(key)}`));
    parts.push(field(encode(record[key], `${path}.${key}`, seen, depth + 1)));
  }
  seen.delete(value);
  return parts.join('');
}

function describeConstructor(value: object): string {
  const tag = Object.prototype.toString.call(value).slice(8, -1);
  const name = value.constructor?.name;
  return name && name !== tag ? `${name} (${tag})` : tag;
}

/** The context digest before any step has run. */
export function rootContext(root: unknown): string {
  return sha256Hex(`${DOMAIN}/root|${field(canonical(root, 'root'))}`);
}

/** The key for "what does the model do next", given everything that came before. */
export function modelKey(context: string): string {
  return sha256Hex(`${DOMAIN}/model|${field(context)}`);
}

/**
 * The key for "what does the environment return", given everything that came
 * before and the action being taken now. The action has to be in here. Leaving
 * it out is the single most damaging shortcut available, because then patching
 * an action at step i still hits the observation recorded for the original
 * action, and the replay reports the consequences of a command that was never
 * run.
 */
export function envKey(context: string, action: unknown, path: string): string {
  return sha256Hex(`${DOMAIN}/env|${field(context)}${field(canonical(action, path))}`);
}

/**
 * The context digest after a step. Note what is absent: the step id. Ids are
 * labels for a report, not causes, and folding one in would make renaming a
 * step invalidate a cassette that describes exactly the same run.
 */
export function linkContext(
  context: string,
  action: unknown,
  observation: unknown,
  path: string,
): string {
  return sha256Hex(
    `${DOMAIN}/link|${field(context)}${field(canonical(action, `${path}.action`))}${field(
      canonical(observation, `${path}.observation`),
    )}`,
  );
}

/** True for the 64 character lowercase hex digests this module produces. */
export function isKey(value: unknown): value is string {
  return typeof value === 'string' && /^[0-9a-f]{64}$/.test(value);
}

/** Shorten a key for an error message without pretending it is the whole key. */
export function shortKey(key: string): string {
  return `${key.slice(0, 12)}...`;
}

export function assertLabel(value: unknown, what: string): string {
  if (typeof value !== 'string' || value.length === 0) {
    throw new BlameError(
      'BAD_STEP',
      `${what} must be a non empty string, and it was ${describe(value)}. Ids appear in the blame report and are the only way a reader can map a step index back to something in their own logs, so an unusable id makes the report unusable.`,
    );
  }
  if (value.trim() !== value) {
    throw new BlameError(
      'BAD_STEP',
      `${what} is "${value}", which has leading or trailing whitespace. Padded ids compare unequal to their trimmed forms, so the same step read from two sources would look like two steps. Trim it before recording.`,
    );
  }
  if (CONTROL_CHARS.test(value)) {
    throw new BlameError(
      'BAD_STEP',
      `${what} contains a control character. Control characters break the alignment of the rendered report and can hide the real id from a reader looking at a terminal. Use printable characters only.`,
    );
  }
  return value;
}

export function describe(value: unknown): string {
  if (value === null) return 'null';
  if (value === undefined) return 'undefined';
  if (Array.isArray(value)) return `an array of length ${value.length}`;
  const type = typeof value;
  if (type === 'string') return `the string ${JSON.stringify(value)}`;
  if (type === 'object') return 'an object';
  if (type === 'function') return 'a function';
  return `the ${type} ${String(value)}`;
}
