#!/usr/bin/env python3
"""Replace unfilled result tables with an honest statement that they were not measured.

Run this ONLY if the base-vs-tuned evaluation did not happen before the
deadline. It exists so that the choice at 23:00 is a command rather than a
judgement call, and so that nobody is tempted to quietly delete the rows and
leave a reader thinking the measurement simply wasn't interesting.

Deleting an unfilled row reads as hiding. "Not measured, here is why, here is
the command that would do it" reads as honest, and it is the only one of the
two that is true.

    python3 scripts/finalize_unmeasured.py          # show what would change
    python3 scripts/finalize_unmeasured.py --write  # apply
"""
import argparse
import re
import sys

NOT_MEASURED = """> **These numbers were not measured.**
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
> python -m eval.run_eval --gold eval/gold.jsonl --pred <base> <tuned> \\
>        --baseline base --epsilon 0.02
> ```
>
> The runner has fixed greedy decoding and logs its fully rendered first prompt
> as a provenance record, so a later run is comparable to this one.
"""

FUNNEL_NOT_RUN = """> **The rejection funnel was not run.**
>
> `scripts/validate_rows.py` was written and tested against a 14-row fixture
> (`tests/validator_fixture.jsonl`: 4 good rows kept, 9 of 10 broken rows
> caught), but it was not run over the delivered 1,361 rows, because the
> exported dataset was not pulled down inside the window.
>
> So the structural guarantees it provides — every surviving `CLARIFY` naming a
> real required parameter of a visible tool, every `CALL` supplying every
> required parameter with no invented keys and no placeholder values — are
> **properties of the filter, not verified properties of this release**. The
> released rows are the generator's output as delivered.
>
> One command closes this gap:
>
> ```
> make validate && make contamination
> ```
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    edits = []

    for path in ("README.md", "docs/MODEL_CARD.md"):
        s = open(path).read()
        # the base-vs-tuned table: header row through the McNemar line
        pat = re.compile(
            r"\| metric \| base \| ToolGate-4B \| Δ \|.*?(?=\n\*\*Read the table|\n\*\*Pre-registered)",
            re.S)
        if pat.search(s):
            s = pat.sub(NOT_MEASURED + "\n", s)
            edits.append((path, "base-vs-tuned table -> not measured"))
            if args.write:
                open(path, "w").write(s)

    path = "docs/DATASET_CARD.md"
    s = open(path).read()
    pat = re.compile(r"Rejection funnel: FILL.*?\| \*\*final\*\* \| FILL \|", re.S)
    if pat.search(s):
        s = pat.sub(FUNNEL_NOT_RUN, s)
        edits.append((path, "rejection funnel -> not run"))
        if args.write:
            open(path, "w").write(s)

    if not edits:
        print("nothing to change - either already finalised, or the tables are filled.")
        return 0

    for p, what in edits:
        print(f"{'applied ' if args.write else 'would apply '}{p}: {what}")

    if args.write:
        left = 0
        for p in ("README.md", "docs/MODEL_CARD.md", "docs/DATASET_CARD.md"):
            left += open(p).read().count("FILL")
        print(f"\nremaining FILL occurrences: {left}")
        if left:
            print("Fill or remove these by hand before publishing - the runbook says "
                  "the word FILL must not appear anywhere in a released card.")
    else:
        print("\nre-run with --write to apply.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
