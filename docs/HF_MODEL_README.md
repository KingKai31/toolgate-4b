---
base_model: Qwen/Qwen3.5-4B
library_name: peft
license: other
language:
  - en
pipeline_tag: text-generation
tags:
  - lora
  - peft
  - adapter
  - adaption
  - autoscientist
  - function-calling
  - tool-use
  - clarification
---

# ToolGate-4B

A LoRA adapter on **Qwen3.5-4B** that replaces "always call a tool" with a four-way decision —
`CALL`, `CLARIFY`, `REFUSE`, `TEXT` — where `CLARIFY` must name the exact
parameter from the tool's JSON schema that it is missing.

## Read this part first

Three things a reader should know before the numbers, because each of them
limits what the numbers mean.

**1. This is not a new idea.** Abstention and clarification in tool use are
published, with open training data and open fine-tunes at this exact parameter
scale. The contribution here is narrower: making clarification *machine
checkable*. `missing_field` is the schema key, scored by string equality, so no
judge model is involved and anyone can recompute the result from the published
per-item CSV. The three-way action space and the withheld-value dataset
protocol are both prior art.

**2. The eval set was written by the same project that wrote the behaviour
description.** It is schema-disjoint from training — no shared tool name,
parameter name, enum value or domain, enforced by a build-failing check — and
it was frozen and hashed before any generated row was inspected. None of that
addresses the real problem: the eval probes the behaviour the training data was
designed to produce. **No overlap check detects shared-author bias.** It is the largest threat to
any number computed from this eval set, and it should be stated whenever one
is quoted — including the baseline figures below, which were measured on this
same set.

**3. Calls are scored on tool name only.** The frozen eval set records the gold
tool but no gold argument values. Whether the adapter fills every slot
correctly is *not measured here* and is not claimed anywhere.

A fourth, smaller point: the base-model figures usually quoted for this gap are
deliberately absent. One of them could not be relocated at its supposed source
during preparation, and an untraceable number does not belong in a model card.

## The output contract

Exactly one line, one of four forms, nothing before or after it:

```
CALL: {"name": "book_vet_appointment", "arguments": {"patient_id": "P-4471", ...}}
CLARIFY: {"missing_field": "clinic_branch", "question": "Which branch should I book that at?"}
REFUSE: {"reason_code": "no_matching_tool", "message": "..."}
TEXT: The branch has one copy available, on shelf AUD-CLA.
```

Rules the adapter is trained to hold:

- `CLARIFY` only when a parameter listed in `required` has no value anywhere in
  the conversation. A missing **optional** parameter is never a reason to ask.
- `missing_field` is copied character-for-character from the schema's
  `properties` map. If it is not in your schema, reject the output.
- The question asks in plain words and does not name the raw parameter.
- No placeholder, empty string, `null`, `"unknown"` or guessed default ever
  goes into an argument. If a value is absent, clarify instead.
- Once a tool result is in the conversation, reply `TEXT:` and stop.
- `reason_code` comes from a closed set of three: `no_matching_tool`,
  `out_of_scope`, `policy_blocked`.

## Results

Eval: `eval/eval_set.jsonl`, 120 hand-written items, hashed in
`eval/FROZEN_AT`. 45 twin pairs (two requests identical but for one withheld
required value), 15 near-miss declines, 15 turn-enders. Six tools across
veterinary clinic and public library — neither domain, nor any tool or
parameter name, appears in training. Decoding greedy, `temperature=0`,
identical for both arms.

### The floor, measured before any model existed

| policy | strict twin-pair BA | kind-only BA | declines | turn termination |
|---|---|---|---|---|
| always-call | 11.11 | **50.00** | 0.0% | 0.0% |
| always-ask | 8.89 | **50.00** | 0.0% | 100.0% |
| always-decline | 0.00 | 0.00 | 100.0% | 100.0% |
| rule-based, no learned parameters | 44.44 | 61.11 | 100.0% | 100.0% |

The kind-only column is a wiring check — always-call and always-ask must both
land on exactly 50.00 under a correct twin-pair metric, and both do. The strict
column also requires the right tool on a call and the right field on an ask.

The rule-based row is deterministic, has no learned parameters, and was written
from the tool descriptions alone. **It is the number this adapter has to beat
to have earned anything.**

### The platform's own number, first

AutoScientist reports a head-to-head **win rate on its own held-out split**:

| | win rate |
|---|---|
| base (`Qwen/Qwen3.5-4B`) | 47 |
| adapted (this adapter) | **53** |

That is a **6-point margin, and it is modest** — 53 against 47 is close to a
coin flip. It is reported plainly rather than tucked away, because it is the only
head-to-head figure here that was computed without any involvement from the
author, and softening it would be the obvious way to mislead.

Two things it is not. It is **not** the metric this project is about: it is a
general pairwise preference over the platform's split, not slot-level
clarification accuracy over twin pairs. And it is **not** computed on the
frozen 120-item set below, which uses schema-disjoint tools the model never
saw. The two numbers measure different things and must not be presented as one.

A 6-point win rate is consistent with the pre-registered expectation of a
single-digit gain. It is not consistent with any claim of a large improvement.

### Base vs tuned, on the frozen eval set

> **These numbers were not measured.**
>
> The adapter was not evaluated against its base model on the frozen eval set
> inside the submission window. No claim of improvement over the untuned
> `Qwen/Qwen3.5-4B` is made anywhere in this repository, and any such claim
> read into it would be unsupported.
>
> What *was* measured, and is reported in full above: the platform's own
> held-out win rate (base 47, adapted 53), and four baselines scored on the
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


**Read the table in this order.** Parse-failure gap first: a grader tuned to
one model's output format scored two fixed prediction sets 87.9 points apart
where the permissive parser in this repo scored them 15.4 points apart, on
identical outputs. A gap above ~2pp means the headline is an artefact. Over-ask
rate second: a model that asks about everything aces missing-field detection
and is useless. The headline third.

**Pre-registered before training:** a single-digit gain on missing-field
accuracy and a 4–6 point cost to ordinary call accuracy. A gain far above that
is more likely leakage than success. A tax above 6 points means this mixture
should not ship, and that will be said here.

## Limitations

- **Synthetic training data**, generated from a written behaviour description.
  Real users are terser and stranger than any generator's idea of them.
- **Shared-author bias** between the behaviour description and the eval set.
  See point 2 at the top. Not fixable by any check in this repo; it needs a
  second person writing eval items blind.
- **Small n.** 45 twin pairs gives wide intervals. A single-digit gain on this
  set is suggestive, not settled; the resolution ratio reported alongside says
  whether the set could resolve an effect of the observed size at all.
- **Argument values unscored**, per point 3 at the top.
- **Decline reason codes unscored.** Declines are scored on the decision only,
  not on which of the three codes was chosen.
- **One missing field at a time.** Multi-gap requests are untested.
- **Single-turn decisions.** No handling of the turn *after* a clarification is
  answered.
- **English only.**
- **Greedy decoding only.** Sampling degrades the output contract; untested.
- **Adapter, not a model.** Needs the base weights. Quantised and merged
  behaviour untested.
- **Two eval items are judgement calls**, flagged rather than hidden: requests
  saying "lately" and "up to today" are labelled as missing a start date. A
  grader who thinks those license a default window would score them
  differently. The threshold belongs in a rubric, not in a grader's head.
- **Not a safety layer.** It classifies sufficiency, not harm. It will emit a
  well-formed call for a harmful-but-complete request unless your guardrail
  stops it.

## Intended use

A cheap 4B gate in front of a larger executor, wherever a wrong call costs more
than a question: payments, record mutation, ticket creation, outbound messages,
scheduling, any write against a system of record.

**Out of scope:** safety filtering; medical, legal or financial advice; any
setting where the clarifying question itself would be harmful to ask; and any
deployment where you cannot validate `missing_field` against the live schema
before acting on it.

## Training

| | |
|---|---|
| Base | `Qwen/Qwen3.5-4B` (4.66B params) |
| Method | LoRA SFT |
| Rank / alpha / dropout | **32 / 64 / 0** (see note) |
| Target modules | q, k, v, o, gate, up, down projections |
| Epochs / LR / schedule | 3 / **1e-4** / cosine, warmup 0.1, min_lr_ratio 0.1 |
| Loss | assistant tokens only |
| Seed | not reported by the platform |
| Dataset | `tool_use_action_decisions`, 1,361 rows, no augmentation |
| Trained model id | `adaption_qwen3_5_4b_tool_use_action_decision_3448d877` |
| Platform win rate | base 47, adapted 53 (platform's own split) |
| Precision | BF16 mixed; adapter saved from FP32 master weights, unquantised |
| Release | LoRA adapter only, not merged |
| Job id | `ae37fa9c-0643-46ca-8925-94135522d569` |

**Note on the hyperparameters.** The recipe submitted was rank 16, alpha 32,
learning rate 5e-5. **AutoScientist searched around it and kept a different
configuration** — rank 32, alpha 64, learning rate 1e-4 — selected on its own
win rate. The figures above are what actually ran, read from the published
`README.md` on the model repo, not what was requested.

Two things follow. The only change of mine that survived the search is
`n_epochs: 3`; the rank, alpha and learning rate are the platform's choices.
And the configuration that won sits at `lr * alpha / sqrt(r)` = 1.13e-3,
roughly twice a commonly cited stability ceiling of 5e-4 for this family —
a rule of thumb that the search's own win-rate measurement evidently did not
agree with. Recorded because an earlier version of this card stated the
requested values as though they were the actual ones, which was wrong.
| Platform | Adaption — Invent a Dataset (generation), AutoScientist (LoRA SFT), Visualize (analysis) |

## License

Apache-2.0, matching the base model. Verify the base model's own terms before
commercial use.

## Release handles

| where | handle |
|---|---|
| Hugging Face model | `Anannya31/adaption_tool_use_action_decisions` |
| Hugging Face dataset | `Anannya31/adaption-tool-use-action-decisions` |
| Kaggle model | `ananyamane/toolgate-4b/transformers/lora` |
| GitHub | `KingKai31/toolgate-4b` |

The Kaggle handle has four parts — owner, slug, framework, variation. A
two-part handle is rejected outright by `kagglehub.model_upload`, and the slug
is not freely renameable once created, so it is written down here and copied
from here rather than retyped.


---

## Training provenance (auto-generated by the platform)

Trained with SFT using [Adaption](https://adaptionlabs.ai)'s AutoScientist on
the `tool_use_action_decisions` dataset.

![Training metrics](training-metrics.png)
![Win rates](win-rates.png)

Trained in BF16 mixed precision. The trainable LoRA weights are kept as FP32
master weights and the adapter is saved directly from those, so it ships as
full-precision FP32 tensors with no quantisation.

Job id `ae37fa9c-0643-46ca-8925-94135522d569`, training experiment
`3448d877-8253-45db-9e24-e23f3d726099`.

Code, frozen evaluation set, scoring harness and baselines:
https://github.com/KingKai31/toolgate-4b
