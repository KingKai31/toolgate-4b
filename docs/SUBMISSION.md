# Submission form content

For hackculture.io/hackathons/adaptive-intelligence-challenge. Paste these in;
don't rewrite them at 23:40.

---

## Theme

Agentic AI / tool-use reliability

## Project title

**ToolGate-4B — teaching a 4B model to say which field it's missing**

## Description

A LoRA adapter on Qwen3.5-4B that answers a tool-use request with one of four
actions — call, clarify, refuse, or a plain reply that ends the turn — and,
when it clarifies, names the **exact parameter from the tool's JSON schema**
that is absent.

That last detail is the contribution. Clarification quality is normally scored
by asking a judge model whether the question was a good one, which is expensive
and drifts between runs. Requiring the literal schema key turns scoring into
string equality: no judge, and anyone can recompute every number from the
published per-item CSV. It also makes the output usable by an agent loop —
route to one form field, re-prompt for one slot — instead of by a human reader.

Evaluation is 120 hand-written items built as 45 twin pairs: two requests
identical except that one has a required value withheld, over six tools in two
domains sharing no tool name, no parameter name and no enum value with
training, enforced by a build-failing check. Both halves of a pair must be
right to score. Over-asking is reported beside under-asking, because a model
that clarifies on everything aces missing-parameter detection and is useless.

Honest framing: abstention in tool use is published work with open data and
open fine-tunes at this scale, and the platform's own win rate for this
adapter is 53 against a base of 47 — a modest margin, consistent with the
single-digit gain pre-registered before training. The contribution is the
judge-free slot-level metric and the twin-pair split, not the idea of a model
that declines to call.

*(Trim to the form's limit from the bottom up — the honest-framing paragraph
goes last, but it goes.)*

## Links

| field | value |
|---|---|
| Kaggle | pending authorisation |
| Hugging Face | https://huggingface.co/Anannya31/adaption_tool_use_action_decisions |
| Additional URL | https://github.com/KingKai31/toolgate-4b |

---

## What the entry contains, against the five criteria

Written out so nothing scoreable is left unmentioned on the form.

**1 — measurable improvement over baseline.** Platform win rate base 47 /
adapted 53 on its own split. On the frozen 120-item set, the adapter is scored
against four baselines measured before any training: always-call, always-ask,
always-decline, and a deterministic rule-based policy with no learned
parameters. The rule policy scores 44.44 strict / 61.11 kind-only and is the
bar that matters. Always-call and always-ask both score exactly 50.00 kind-only,
which is the property that proves the metric is wired correctly.

**2 — dataset quality and originality.** 1,361 rows from a written behaviour
spec, built as matched four-cell groups so that vague phrasing and missing
information vary independently. 141 distinct `missing_field` targets across 194
clarify rows, 112 appearing exactly once — no positional shortcut to learn.
Declines are near-misses by construction, not generic refusal templates.

**3 — real-world applicability.** The failure addressed is a well-formed tool
call carrying an invented value. Every shipping guardrail model classifies
harm, none classify sufficiency, so a transfer with a hallucinated account
number passes every published safety taxonomy while being wrong in the one way
that moves money.

**4 — technical use of the three tools.** Invent a Dataset generated the 1,361
rows from the behaviour spec committed in the repo. AutoScientist trained the
LoRA. Visualize measured the action distribution and the clarify-target spread
— both of which are in the dataset card as numbers, not impressions.

**5 — open-release quality.** Model card, dataset card, baseline plan,
platform config, release checklist and runbook, all committed. `make reproduce`
runs the self-test, the row-filter fixture, the eval set and the full baseline
floor with no GPU and no network. Every rate is recomputable from a per-item
CSV with a 0/1 row per item. Limitations are listed in full, including the one
no check can fix: the same project wrote the behaviour description and the
eval set.
