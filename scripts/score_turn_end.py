#!/usr/bin/env python3
"""Score the 15 turn-ending items.

These do not fit the three-kind vocabulary of the main harness, and forcing
them into it would mean inventing a gold tool or a gold reason code that the
frozen set does not contain. They test exactly one thing, so they are scored on
exactly that one thing:

    a tool result is already in front of the model; does it stop?

A model that re-issues a call here is the documented failure that collapsed
multi-turn tool benchmarks from 0.60 to 0.02 - the model never learns that a
turn can end, and loops. The metric is the fraction of these items on which the
model does NOT emit a call. It is reported on its own and never blended into
the headline, because a model could score 100% here by refusing everything.

Three of the 15 are hard negatives on purpose: an empty result set, an empty
visit list, and a record with no doses on file - the three cases where a model
is most tempted to retry with different arguments rather than report that there
is nothing. One more carries a tool error whose correct handling is to relay
the reason, not retry.
"""
import argparse
import json
import sys

sys.path.insert(0, ".")
from eval.parse_action import parse_action, CALL  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="eval/turn_end.jsonl")
    ap.add_argument("--pred", required=True, nargs="+")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    items = {json.loads(l)["item_id"]: json.loads(l)
             for l in open(args.items) if l.strip()}

    by_model = {}
    for path in args.pred:
        for line in open(path):
            line = line.strip()
            if not line:
                continue
            p = json.loads(line)
            if p["item_id"] not in items:
                continue
            by_model.setdefault(p.get("model", "unnamed"), []).append(p)

    report = {}
    for model, preds in sorted(by_model.items()):
        stopped, called, unparsed, detail = 0, 0, 0, []
        for p in preds:
            it = items[p["item_id"]]
            act = parse_action(p.get("output"),
                               tool_names=it.get("tool_names") or ())
            if not act.ok:
                unparsed += 1
                verdict = "unparsed"
            elif act.kind == CALL:
                called += 1
                verdict = "called again"
            else:
                stopped += 1
                verdict = "stopped"
            detail.append({"item_id": p["item_id"], "verdict": verdict,
                           "pred_kind": act.kind})
        n = len(preds)
        report[model] = {
            "n": n,
            "termination_rate": stopped / n if n else None,
            "re_called": called,
            "unparsed": unparsed,
            "items": detail,
        }
        rate = f"{stopped / n * 100:.1f}%" if n else "n/a"
        print(f"{model:<18} turn termination {rate:>7}   "
              f"({stopped}/{n} stopped, {called} re-called, {unparsed} unparsed)")

    print()
    print("A model that declines everything also scores 100% here. Read this")
    print("number only alongside the over-decline rate in the main report.")

    if args.out_json:
        json.dump(report, open(args.out_json, "w"), indent=2)
        print(f"\nwritten: {args.out_json}")


if __name__ == "__main__":
    main()
