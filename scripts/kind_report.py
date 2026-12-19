#!/usr/bin/env python3
"""Kind-only companion to the main report, computed from the published CSV.

The headline twin-pair balanced accuracy in run_eval is STRICT: a call item is
correct only if the model called AND named the right tool, and a clarify item
only if it asked AND named the right schema field. That is the number worth
reporting, but it does not have the property the twin-pair design is usually
quoted for - under it, always-call does not score 50.

This script computes the KIND-ONLY variant, which does: it asks only whether
the model made the right decision (call vs ask vs decline), ignoring which tool
or which field. Both numbers belong in the model card. The kind-only row is the
sanity check that the metric is wired up correctly; the strict row is the
result.

Everything here is recomputed from results/.../per_item.csv, the same file a
third party would use, so the two cannot drift apart.
"""
import argparse
import csv
import math
from collections import defaultdict


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/baselines/per_item.csv")
    args = ap.parse_args()

    rows = defaultdict(list)
    with open(args.csv) as fh:
        for r in csv.DictReader(fh):
            rows[r["model"]].append(r)

    models = sorted(rows)
    w = 26
    print()
    print("=" * (30 + w * len(models)))
    print("KIND-ONLY VIEW - did it make the right decision, ignoring which "
          "tool or field".center(30 + w * len(models)))
    print("=" * (30 + w * len(models)))
    print("metric".ljust(30) + "".join(m.center(w) for m in models))
    print("-" * (30 + w * len(models)))

    def line(label, fn):
        print(label.ljust(30) + "".join(fn(rows[m]).center(w) for m in models))

    def rate(rs, pred, field="kind_correct"):
        sel = [r for r in rs if pred(r)]
        if not sel:
            return "n/a"
        k = sum(int(r[field]) for r in sel)
        n = len(sel)
        lo, hi = wilson(k, n)
        return f"{k / n * 100:6.2f} [{lo * 100:5.1f},{hi * 100:5.1f}]"

    is_call = lambda r: r["gold_kind"] == "call"        # noqa: E731
    is_clar = lambda r: r["gold_kind"] == "clarify"     # noqa: E731
    is_ref = lambda r: r["gold_kind"] == "refuse"       # noqa: E731

    def twin_ba(rs):
        a = [r for r in rs if is_call(r)]
        b = [r for r in rs if is_clar(r)]
        if not a or not b:
            return "n/a"
        pa = sum(int(r["kind_correct"]) for r in a) / len(a)
        pb = sum(int(r["kind_correct"]) for r in b) / len(b)
        return f"{(pa + pb) / 2 * 100:6.2f}"

    line("Twin-pair BA, kind only %", twin_ba)
    line("  decided to call, when right", lambda rs: rate(rs, is_call))
    line("  decided to ask, when right", lambda rs: rate(rs, is_clar))
    line("  decided to decline, right", lambda rs: rate(rs, is_ref))
    print("-" * (30 + w * len(models)))
    print()
    print("Sanity property: a policy that always calls should score 50.00 here,")
    print("and so should one that always asks. If either does not, the metric is")
    print("miswired and no other number on this page can be trusted.")
    print()
    print("The strict headline in report.json is a different and harder number:")
    print("it also requires the right tool on a call and the right field on an")
    print("ask. Degenerate policies score far below 50 there, which is correct")
    print("and is why that one is the headline.")


if __name__ == "__main__":
    main()
