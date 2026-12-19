# ToolGate-4B

**A Qwen3.5-4B LoRA that answers a tool-use request with one of four actions —
`CALL`, `CLARIFY`, `REFUSE`, `TEXT` — and, when it clarifies, names the exact
schema parameter it is missing.**

[Model](https://huggingface.co/Anannya31/adaption_tool_use_action_decisions) ·
[Dataset](https://huggingface.co/datasets/Anannya31/adaption-tool-use-action-decisions) ·
[Kaggle](pending) ·
[Model card](docs/MODEL_CARD.md) ·
[Dataset card](docs/DATASET_CARD.md)

---

## What the contribution actually is

Not abstention. Abstention in tool use is published work with open data and
open 4B fine-tunes, and pretending otherwise would be the fastest way to lose
the originality argument with anyone who has read the area. The narrow,
defensible contribution is a **measurement** one:

> Clarification quality is normally scored by asking a judge model whether the
> question was a good one. That is expensive, irreproducible, and it drifts
> with the judge. Here `CLARIFY` must emit `missing_field` as the parameter
> name **copied verbatim from the tool's JSON schema**, so scoring it is string
> equality against a key. The judge disappears. The number is recomputable by
> anyone with the CSV.

Three things follow from that, and they are the whole of what is new:

1. **Field-level, schema-grounded clarification.** "I need more information"
   scores zero. The literal schema key scores one. This also makes the output
   consumable by an agent loop — open that one form field, re-prompt for that
   one slot — rather than by a human reader.
2. **Over-asking reported beside under-asking, in the headline.** A model that
   clarifies on everything scores perfectly on missing-parameter detection and
   is uninstalled within a week. Both error directions are in the main table.
3. **Twin-pair evaluation on schema-disjoint tools.** Each pair is two requests
   identical but for one withheld required value, over tools sharing no name,
   no parameter and no domain with training. Both halves must be right to
   score.

The three-way action space is not new. The dataset-construction protocol is not
new. The judge-free, slot-level metric and the twin-pair split are where the
work is.

## The gap this addresses

Qwen3.5-4B produces syntactically valid tool calls far more reliably than it
notices a required parameter is absent. The syntax is solved; the judgement is
not. A model that formats perfectly and invents the account number is worse
than one that fails to parse, because the malformed one fails loudly.

Nothing in the guardrail stack covers it either: every shipping guardrail model
classifies **harm**, never **sufficiency**. A `transfer_funds` call carrying a
hallucinated account number is not toxic, not illegal, not unsafe under any
published taxonomy. It is simply wrong, in the one way that moves money.

> The specific base-model figures often quoted for this gap are deliberately
> **not** reproduced here. One of them could not be relocated at its supposed
> source during preparation, and a number that cannot be traced has no business
> in a model card. The gap is argued from the measurements in this repo
> instead.

## Results

Scored on `eval/eval_set.jsonl` — 120 hand-written items, frozen and hashed in
`eval/FROZEN_AT`, over 6 tools in two domains (veterinary clinic, public
library) that appear nowhere in training.

### The floor, measured before any model was trained

| policy | strict twin-pair BA | kind-only BA | declines | turn termination |
|---|---|---|---|---|
| always-call | 11.11 | **50.00** | 0.0% | 0.0% |
| always-ask | 8.89 | **50.00** | 0.0% | 100.0% |
| always-decline | 0.00 | 0.00 | 100.0% | 100.0% |
| rule-based, no learned parameters | 44.44 | 61.11 | 100.0% | 100.0% |

The kind-only column is the wiring check: always-call and always-ask must both
land on exactly 50.00, and both do. The strict column additionally requires the
right tool on a call and the right field on an ask — degenerate policies score
far below 50 there, which is why it is the headline.

**The rule-based row is the number to beat.** It is deterministic, has no
learned parameters, and was written from the tool descriptions alone. A
fine-tune that does not clear 44.44 has not earned its weights, and it is
better to know that here than to have a judge work it out.

### Base vs tuned

> **These numbers were not measured.**
>
> The adapter was not evaluated against its base model on the frozen eval set
> inside the submission window. No claim of improvement over the untuned
> `Qwen/Qwen3.5-4B` is made anywhere in this repository, and any such claim
> read into it would be unsupported.
>
> What *was* measured, and is reported in full above: the platform's own
> held-to-out win rate (base 47, adapted 53), and four baselines scored on the
> frozen 120-item set before any training — always-call, always-ask,
> always-decline, and a deterministic rule-based policy.
>
> What is missing is the base model's own score on that same set. Reproducing
> it needs one 16 GB GPU for under an hour:
>
> ```
> python notebooks/kaggle_base_baseline.py      # BASE_MODEL=Qwen/Qwen3.5-4B
> python -m eval.run_eval --gold eval/gold.jsonl --pred <base> <tuned> \
>        --baseline base --epsilon 0.02
> ```
>
> The runner has fixed greedy decoding and logs its fully rendered first prompt
> as a provenance record, so a later run is comparable to this one.


**Pre-registered before training:** a single-digit gain on missing-field
accuracy, and a real cost — roughly 4 to 6 points — to ordinary call accuracy,
because abstention training is documented to trade one against the other at
this scale. If the gain lands far above that, suspect leakage before
celebrating. If the tax exceeds 6 points, this adapter should not ship at this
data mixture, and that will be stated here rather than quietly dropped.

## Reproduce

```bash
git clone https://github.com/KingKai31/toolgate-4b && cd toolgate-4b
make reproduce
```

`make reproduce` runs the harness self-test, the row-filter fixture, the
frozen eval set through the scorer, and the full baseline floor. No GPU, no
model, no network. It is the whole of the no-training half of this repo and it
takes seconds.

The non-inferiority margin is declared in the `Makefile` as `EPS := 0.02`, so
it is fixed in version control rather than chosen after seeing a result.

Every rate in every table is recomputable from `per_item.csv`, which carries a
0/1 row per item per model. If a table disagrees with the CSV, the CSV is right.

## How the grader can lie, and what stops it

This is the part worth reading before trusting any number above.

A grader tuned to the fine-tune's clean output format scored two fixed sets of
model outputs **+87.9 points apart**. The permissive parser in this repo scored
the *same outputs* **+15.4 points apart**. Same models, same predictions, same
eval set; the difference was entirely in what the grader was willing to read.

So: the parser accepts markdown fences, prose preamble and trailing chatter,
`<tool_call>` tags, stringified arguments, single-quoted Python dicts, unquoted
keys, trailing commas, truncated JSON, bare `fn(a="b")` syntax, and prose
clarifications and refusals. `scripts/`/`eval/validate_parser.py` hand-labels
every parse failure plus a seeded sample of accepted outputs and reports
false-reject and false-accept rates per model. `run_eval` prints the
**parse-failure gap** on every comparison, and a gap above ~2pp means the
headline is not trustworthy.

One heuristic was written and then deliberately removed: reading any bare prose
as a valid reply. It would have rescued the untuned base model's unprefixed
prose from the parse-failure column, which sounds fairer and is not — the
fine-tune emits a `TEXT:` prefix and the base model does not, so that heuristic
is a grader shaped around one model's format. The consequence is accepted
instead: if the base answers in bare prose, those items count as parse failures
and the gap gets reported.

## What this is not

- **Not first.** Close prior art exists with open data and open 4B fine-tunes.
  The contribution is the judge-free slot-level metric and the twin-pair split,
  not the idea of a model that declines to call.
- **Not a big win.** Single-digit expected gain. Anyone promising +50 on this
  problem has a leak in their eval.
- **Not free.** Abstention training costs ordinary call accuracy, and that cost
  is in the headline table.
- **Not independently benchmarked.** The training data is synthetic and the
  eval set was authored by this project. It is schema-disjoint from training
  and was frozen before any generated row was inspected, but the same project
  wrote both the behaviour description and the eval — so the eval probes the
  behaviour the data was designed to produce. No overlap check detects that.
  **It is the single largest threat to the headline number and it should be
  stated whenever the number is quoted.**
- **Not argument-accurate.** The frozen set records the gold tool but no gold
  argument values, so a call is scored on tool name only. Argument-slot
  accuracy is not measured and is not claimed.
- **Not multi-turn.** One request, one action. No follow-up after a
  clarification is answered, no planning, no multi-gap requests.
- **Not a safety layer.** It classifies sufficiency, not harm. Keep your
  guardrail.

## License

Apache-2.0. Base model terms apply separately.
