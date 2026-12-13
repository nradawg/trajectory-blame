# trajectory-blame

Find the step that actually caused a failed agent run, by replaying the run with one action replaced and seeing whether the failure goes away.

```ts
import { recordCassette, blame } from 'trajectory-blame';

const cassette = recordCassette(trajectory);

const report = await blame(trajectory, {
  cassette,
  candidates: [
    { stepIndex: 0, action: { tool: 'search', q: 'refund policy 2026' } },
    { stepIndex: 1, action: { tool: 'read', path: 'policies/refunds-2026.md' } },
  ],
  judge: (steps) => ({
    failed: !steps.some((s) => (s.observation as { refunded?: boolean }).refunded === true),
    reason: 'no refund was ever issued',
  }),
  executor: (request) => callModelOrTool(request),
});

report.verdict;    // 'decisive'
report.blamed;     // { stepIndex: 0, stepId: 'search-policy', label: '...' }
report.alsoDecisive; // [1]
console.log(report.explain());
```

A step is decisive when replacing its action, and only its action, turns a failing run into a passing one. Nothing here scores how wrong a step looks, because how wrong a step looks is the signal that makes people blame the loudest error rather than the one that mattered.

## The cache is the whole problem

Replaying an agent means reading recorded responses out of a cassette instead of paying for them again. The obvious key for that cassette is the step index, or a hash of the step's own prompt. Both work perfectly right up until you intervene, which is the only reason this library exists.

Take a three step run that fails. Step 1 read the 2019 refund policy, which says refunds are not permitted, so step 2 declined the refund. Patch step 1 to read the current policy and replay:

```
step 1  action: read policies/refunds-2026.md     (patched)
step 1  observation: "refunds are not permitted"  (recorded under env:1)
step 2  action: reply "we cannot refund"          (recorded under model:2)
```

Step 1's environment lookup still finds the observation recorded for the original action, so a tool returns the result of a call this branch never made. Patch a shell command from `rm -rf build` to `rm -rf build/tmp` and the replay hands back the output of the destructive one. Step 2's model lookup still finds the action recorded under the original prefix, so the agent replies to a conversation it is not having.

Every response there is real. Every one of them was genuinely recorded. None of them belongs to this branch.

Now look at what the failure looks like from outside. The replay does not throw. It returns a complete, coherent, three step branch. The judge reads it and says the run still failed, which is true of the fiction it was handed and false of the counterfactual it was asked about. The search concludes that step 1 was not decisive, moves on, and reports some other step, or reports that no single step was at fault. The report is well formed, specific, and confidently wrong, and there is nothing in it that a reader could use to tell.

`test/naive.test.ts` writes that implementation out in full and asserts each stage of the failure: the wrong observation, the wrong continuation, zero live calls, an identical judge verdict, and a final finding that the decisive step was not decisive.

## Ancestry hashed keys

A key here covers the entire causal ancestry of the request, not the request:

```
context(0) = H(root)
modelKey(i)   = H(context(i - 1))
envKey(i)     = H(context(i - 1), action(i))
context(i)    = H(context(i - 1), action(i), observation(i))
```

Change the action at step i and `envKey(i)` changes, therefore `context(i)` changes, therefore every key after it changes. Stale entries are not invalidated by a pass that somebody has to remember to run. They become unreachable, because the lookup no longer knows their names. Cache invalidation under intervention stops being a rule to enforce and becomes a fact about addressing.

Two details keep that argument from being merely persuasive:

**Domain separation.** Each of the four hashes carries its own prefix, so a context digest can never be mistaken for a model key over the same bytes.

**Length prefixing.** Every component written into a hash input is preceded by its length. Without it the actions `['ab', 'c']` and `['a', 'bc']` produce the same context, and two genuinely different branches share a cache.

The action has to be inside the environment key. Leaving it out is the single most damaging shortcut available, because then patching an action still hits the observation recorded for the original one, and the branch reports the consequences of a command that was never run.

The step id is deliberately not in the chain. Ids are labels for a report, not causes, and folding one in would make renaming a step invalidate a cassette that describes exactly the same run.

## When a key is absent, there is no answer

A miss means this context never occurred during the recording. There is no recorded response, and no approximation of one worth serving, so either an executor answers live or the replay refuses:

```
The replay needs a response on the env channel at step 1 ("read-policy") for
ancestry key 4f2a91c0e8b7..., and the cassette does not hold it, because this
exact context never occurred during the recording. The action at this step
differs from the recorded one, so the recorded observation belongs to a call
that this branch never makes. There is no recorded answer to reuse here: the
nearest recorded response presupposes the prefix that the intervention
replaced, so serving it would produce a branch that reads as real and
describes a run that never happened. Supply an executor that can answer live,
or drop this intervention.
```

The same refusal runs in the other direction. `replayBaseline` replays the unmodified trajectory and insists on a total cache hit. If the baseline misses anywhere, the cassette and the trajectory disagree about what happened, and every counterfactual measured against that baseline would be measuring the disagreement rather than the intervention.

And `blame` asserts, for every candidate, that the patched branch obtained at least one response from outside the cassette. A patched action is hashed into the environment key for its own step, so at minimum that one request must miss. If it does not, the key does not depend on the action, and the branch just replayed is the original run wearing a patch as a costume. That failure is invisible in the output, so it is checked in the code and raises `INVALIDATION_FAILED`.

## Refusals

Every refusal is a refusal to guess, and each one exists because the alternative is a report that is well formed and wrong.

- **The canonical encoder** refuses `undefined` (absent and explicitly unset would key alike), `NaN` and the infinities, BigInt, symbols, functions, `Date`, `Map`, `Set`, `RegExp` and class instances (all of which walk to `{}`), symbol keyed properties (invisible to `Object.keys`, so silently dropped), cycles, and unpaired surrogates (UTF-8 collapses them to U+FFFD, which is a key collision between two different strings). Object key order is normalized away because it is not semantic. Array order is kept because it is.
- **A no op patch** is rejected. Replacing an action with the action the step already had leaves the keys unchanged, so the branch is the recorded run and the verdict would just be the baseline verdict presented as a counterfactual. Equality is canonical, so a patch that differs only in key order is caught too.
- **A nondeterministic judge** is caught by running it twice on the baseline. Every conclusion here is a comparison of two judge calls on two branches, so a judge that changes its mind makes each comparison a coin flip that then gets reported as a cause.
- **A passing baseline** raises `NOTHING_TO_BLAME`. Running counterfactuals against a run that succeeded finds steps whose repair also succeeds and reports one of them as decisive.
- **A judge returning a bare boolean** is rejected on purpose. `true` reads as success to about half of readers and as failure to the other half.
- **A cassette from another task or another run length** is rejected before replay. Pairing the wrong cassette misses on the first key, which is indistinguishable from a patched prefix, so a blame run would treat a task mismatch as a counterfactual.
- **A merge that disagrees with itself** raises `CASSETTE_CONFLICT`. Two entries under one key came from the same complete context, so they are answers to the same question and must agree. Where they do not, the underlying system was nondeterministic at that point.

## Starting from a real transcript

Nobody has a `Trajectory` lying around. What they have is the messages array from the run that failed, so there is an adapter for each of the two shapes that array usually takes:

```ts
import { fromAnthropicMessages, fromOpenAIMessages, toolCallAction, recordCassette, blame } from 'trajectory-blame';

const trajectory = fromAnthropicMessages(messages, { system, tools });
// or: fromOpenAIMessages(messages, { tools })

const report = await blame(trajectory, {
  cassette: recordCassette(trajectory),
  candidates: [{ stepIndex: 1, action: toolCallAction('read', { path: 'policies/refunds-2026.md' }) }],
  judge,
  executor,
});
```

One assistant message is one step, because one assistant message is one model decision, however many tools it called in parallel. Both adapters produce the same shapes, so the same run recorded through either API yields the same trajectory and one judge and one executor serve both:

```
action       { text: string | null, calls: [{ name, input }] }
observation  { results: [{ content, isError }], messages: [{ role, content }] }
root         { system, tools, prompt: [{ role, content }] }
```

`results` holds one entry per call, in call order, whatever order the transcript listed them in. `messages` holds anything else that arrived before the next assistant turn, such as a user follow up. Everything before the first assistant turn goes into the root along with the system prompt and tool list, so two runs of different tasks can never share a cassette.

Three decisions in there are about keys rather than convenience:

**Tool call ids are not kept.** `toolu_01...` and `call_...` are nonces minted per request. Hash one into an action and the same call made on a second pass keys differently, so `liveCache` never hits and two recordings of one run can never merge. Ids pair each result with its call, and then the pairing is carried by position.

**Thinking blocks are not kept.** Their signatures are opaque and unrepeatable, and a patched action has no way to supply one.

**OpenAI arguments are parsed.** They arrive as a JSON string, and two strings that differ in key order or whitespace are the same call. Arguments that do not parse are kept verbatim under `rawArguments` instead of `input`, because a model emitting malformed JSON is a real action and often the decisive one.

The executor needs the trip in the other direction. A live model call on a patched branch has to be sent what happened on that branch, not what was recorded, so `toAnthropicMessages` rebuilds the request from the root and `request.history`, and `anthropicAction` turns the response back into an action:

```ts
const executor = async (request) => {
  if (request.channel === 'env') return runTools(request.action.calls); // { results, messages: [] }
  const { system, tools, messages } = toAnthropicMessages(trajectory.root, request.history);
  const response = await client.messages.create({ model, max_tokens, system, tools, messages });
  return anthropicAction(response.content);
};
```

Tool call ids in the rebuilt request are minted from step and call position, since the API only needs each result to name its call. `examples/anthropic-transcript.mjs` runs the whole loop offline against a scripted model: `npm run build && node examples/anthropic-transcript.mjs`.

Anything else that cannot be mapped raises `BAD_TRANSCRIPT`: a tool call with no result, a result with no call, two results for one call, a block type the adapter does not know (server tool use, for example), a role the API does not have. The alternative in each case is dropping something, and a step that silently lost its observation replays as a tool that returned nothing. A run that was cut off in the middle of a tool call has to lose that final message before it can be blamed.

## The verdicts

`decisive` names the earliest step whose single step repair saved the run. Later steps that also saved it are listed in `alsoDecisive`, because a later repair is a missed chance to recover rather than a second cause.

`no-single-step-cause` is a real finding, reported as one rather than as the least bad candidate. It means every repair tried replayed cleanly and none of them was enough on its own.

A candidate that could not be evaluated is not a third verdict. It throws. A report that quietly omits the branches it could not complete is the same failure as a report built on stale cache entries, one layer up.

## Known limitations

**Single step interventions only.** `blame` patches one action per branch. A failure that needed two things to go right is reported as `no-single-step-cause`, which is honest but not the whole answer. You can pass several patches to `replay` directly and judge the result yourself, but the search does not enumerate combinations, and the number of them grows fast.

**The counterfactual cannot run longer than the recording.** A branch replays for at most as many steps as the original had. An executor can return `HALT` to end a branch early, which covers the case where a repair lets the agent finish sooner, but there is no way to say "and then it would have taken four more steps".

**The repairs are yours to supply.** This library tests candidates, it does not generate them. The quality of a blame report is bounded by the quality of the alternatives you thought to try, and a decisive step that nobody proposed a repair for will not appear.

**A counterfactual branch costs real calls.** Everything downstream of a patch is cache invalid by construction, so patching step 2 of a forty step run means re running thirty eight steps live. That is the price of the correctness, not an implementation gap. `liveCache` shares answers across branches where their ancestry genuinely coincides, and `recordBranch` plus `mergeCassettes` lets a branch be replayed for free the next time.

**Step ids on a diverged branch are positional.** After a branch diverges, the id attached to a replayed step is the id of whatever was recorded at that position, not of the step that just ran. `actionSource` and `observationSource` say which responses came from where, and those are the fields to trust.

**Recording nondeterminism is detected at merge time, not at record time.** A single recording cannot contradict itself, because the chain always advances, so `CASSETTE_CONFLICT` only fires when two recordings of the same task are merged. A model that would have said something different on a second pass is invisible until you record that second pass.

## Test

```bash
npm install
npm test   # 156 tests: ancestry keying, cassette integrity, replay refusals, blame verdicts, transcript adapters, and the naive implementation failing
```

## License

MIT
