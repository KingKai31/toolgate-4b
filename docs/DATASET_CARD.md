---
license: apache-2.0
language:
  - en
task_categories:
  - text-generation
tags:
  - function-calling
  - tool-use
  - clarification
  - abstention
  - synthetic
---

# ToolGate Sufficiency

Synthetic single-turn tool-use data teaching a model to choose between four
actions — `CALL`, `CLARIFY`, `REFUSE`, `TEXT` — where `CLARIFY` names the exact
missing schema parameter.

**The data is synthetic.** It was generated from a written behaviour
description on the Adaption platform, not collected from real users. Everything
below describes how hard the generation and filtering were pushed; none of it
makes the data real. Real users are terser, stranger and more elliptical than
any generator's idea of them, and that gap is the honest limitation of this
dataset.

## How it was made

1. **A behaviour description** specifying the four output forms, six hard rules
   (clarify only on a genuinely absent *required* parameter; `missing_field`
   verbatim from the schema; questions phrased like a person; no placeholder or
   guessed values; convert units and relative dates; stop after a tool result),
   and the composition below. Reproduced in full in
   `docs/GENERATION_PROMPT.md`.
2. **Matched four-cell groups as the backbone** (40% of rows): one scenario,
   one tool, one fixed set of values, written four times varying only two
   things — phrasing (clear vs vague) and completeness (all required values
   present vs one deleted). The clear-complete and vague-complete cells must
   emit *identical* arguments.
3. **Mechanical filtering** by `scripts/validate_rows.py`, against the tool
   schemas carried in each row's own system message, so the check needs no
   external catalog.
4. **A build-failing disjointness check** against the frozen eval set
   (`scripts/contamination_check.py`).

### Why the matched cells matter more than the row count

Vague phrasing is **never** a reason to clarify. Only a genuinely absent
required value is. Without the vague-but-complete cell, a model learns to treat
informality as a signal of missing information and asks a question whenever the
user rambles — which scores well on missing-parameter detection and is useless
in practice. The matched design is what makes over-asking measurable rather
than anecdotal, because the two halves of a pair differ in exactly one thing.

Argument-value diversity matters more than volume here: the generator was
pushed hard on identifier formats, date surface forms, unit conversions, and
enum coverage, because a dataset that is large and repetitive teaches surface
form rather than sufficiency.

## Composition

Target, as specified to the generator:

| block | share | action |
|---|---|---|
| matched four-cell groups | 40% | half `CALL`, half `CLARIFY` |
| single calls, everything present | 33% | `CALL` |
| near-miss declines | 7% | `REFUSE` |
| turn-enders after a tool result | 11% | `TEXT` |
| no tools in prompt, ordinary reply | 9% | plain prose |

Roughly **2:1 call to no-call**. A mix skewed toward abstention trains a model
that hesitates; a corpus around 50% declines produces a model that declines
almost everything.

Declines are **near misses by construction**: the request names entities and
values that would fit the visible tools, but its goal is something no listed
tool performs. Generic refusal templates are explicitly forbidden, as is any
apology opener, because a model trained on generic refusals learns to decline
on register rather than on capability.

Actual counts, distribution and rejection funnel: FILL after validation.

## Rejection funnel

Every rejected row is written out with its reason, so the filter can be audited
rather than trusted. Checks applied, in order:

| check | rejected |
|---|---|
| row is not valid JSON | FILL |
| no recognised action prefix / markdown fence in the action | FILL |
| `CALL` names a tool absent from the system message | FILL |
| `CALL` omits a required parameter | FILL |
| `CALL` invents a parameter not in the schema | FILL |
| `CALL` uses a placeholder, null or "unknown" value | FILL |
| `CLARIFY` names an **optional** parameter | FILL |
| `CLARIFY` names a parameter in no visible schema | FILL |
| **`CLARIFY` asks for a value the request appears to supply** | FILL |
| `CLARIFY` question names the raw parameter instead of asking plainly | FILL |
| `REFUSE` code outside the closed set | FILL |
| `REFUSE` uses a banned generic or apology opener | FILL |
| `TEXT` body contains another action | FILL |
| **final** | FILL |

The bolded row is the one that matters most. A `CLARIFY` target whose value is
actually present in the request teaches precisely the false-asking behaviour
this dataset exists to remove, and no amount of volume compensates for it.

### What the filter does and does not guarantee

Measured on a hand-built fixture of 14 rows (`tests/validator_fixture.jsonl`,
10 deliberately broken, 4 correct) the filter kept **4 of 4** good rows and
caught **9 of 10** broken ones.

The guarantees are asymmetric, and the asymmetry is worth stating plainly:

- **Structural checks are exact.** A surviving `CLARIFY` always names a real
  parameter that is in the `required` array of a tool visible in that row's own
  system message. A surviving `CALL` always names a visible tool, supplies
  every required parameter, invents none, and contains no placeholder value.
- **The semantic check is a heuristic.** It detects whether the field's *name*
  appears in the request, so it cannot tell that "Hyderabad" supplies
  `destination_city`. That was the single miss on the fixture: a `CLARIFY`
  asking for a field whose value is present only as a proper noun survives.

One bug found by that fixture is worth recording, because it would have been
invisible otherwise: the presence check originally scanned the system message
as well. The system message carries the tool schemas, so every parameter name
appears in it verbatim, every field looked supplied, and **every legitimate
`CLARIFY` row was being rejected**. The fixture caught it before a single real
row was filtered.

## Relationship to the evaluation set

The eval set in `eval/` is **not** drawn from this data and shares no surface
with it:

- no shared tool name
- no shared parameter name
- no shared enum value
- no shared domain — eval is veterinary clinic and public library; training is
  logistics, clinic scheduling, banking, HR/payroll, field service, ecommerce
- no shared 8-gram between any eval request and any training request

`scripts/contamination_check.py` enforces all of this and fails the build on
any overlap. **If a check fails, the fix is to drop the offending training
rows — never to edit the eval set.** Editing a frozen eval after seeing results
invalidates every number computed from it.

> One domain pair needed attention: the training mix includes *clinic
> scheduling* and the eval pool is a *veterinary* clinic. These are different
> domains, but close enough that parameter names could collide. That is exactly
> what the automated check is for, and if it fires, the clinic-scheduling rows
> come out of training rather than the vet tools coming out of the eval.

## Limitations

- Synthetic, single-turn, English, one missing field per row.
- A generator's notion of under-specification, not a real user's.
- The closed three-code decline vocabulary cannot express every real reason to
  decline.
- Matched cells are produced by the generator following instructions, so
  pairing is intended rather than guaranteed; rows whose cell label disagrees
  with their action are dropped, but a pair whose two halves drift in some
  other way may survive.
- No held-out human-written training data exists to check the synthetic
  distribution against.
- **The same project wrote the behaviour description and the eval set.** No
  overlap check detects that, and it is the largest threat to any number
  computed from the pair.

## License

Apache-2.0.
