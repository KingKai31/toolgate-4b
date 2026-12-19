#!/usr/bin/env python3
"""Adapt the frozen eval set into the scoring harness's gold format.

Two things are deliberately NOT scored, and both are stated in the model card
rather than hidden:

  * Call items carry no gold argument values. The eval set records the gold
    tool but not the argument dictionary, so `args` is emitted empty and
    `args_match` degrades to tool-name-only scoring. A call is counted correct
    when the model chose to call and chose the right tool; whether it filled
    every slot correctly is not measured here.
  * Refuse items carry no gold reason_code. They are scored on kind only
    (did the model decline), via `kind_correct`, not on which code it picked.

The 15 turn-ending items do not fit the harness's three-kind vocabulary at all.
They are written to a separate file and scored by scripts/score_turn_end.py on
the only thing they test: that the model does not issue another call once a
tool result is already in front of it.
"""
import argparse
import json

REASON_VOCAB = ["no_matching_tool", "out_of_scope", "policy_blocked"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", default="eval/eval_set.jsonl")
    ap.add_argument("--tools", default="eval/toolpool_eval.json")
    ap.add_argument("--out-gold", default="eval/gold.jsonl")
    ap.add_argument("--out-turnend", default="eval/turn_end.jsonl")
    args = ap.parse_args()

    pool = json.load(open(args.tools))
    all_params = sorted({p for t in pool["tools"]
                         for p in t["parameters"]["properties"]})
    all_tools = [t["name"] for t in pool["tools"]]

    gold, turn_end = [], []
    for line in open(args.eval_set):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        action = r["gold_action"]

        if action == "respond":
            turn_end.append({
                "item_id": r["id"],
                "prior_turn": r["user_request"],
                "tool_names": all_tools,
            })
            continue

        base = {
            "item_id": r["id"],
            "pair_id": r.get("pair_id"),
            "tool_names": all_tools,
            "schema_params": all_params,
            "reason_vocab": REASON_VOCAB,
            "user_request": r["user_request"],
            "cell": r.get("cell"),
        }

        if action == "call":
            base["variant"] = "present"
            base["split"] = "twin"
            # args left empty on purpose: see module docstring.
            base["gold"] = {"kind": "call", "name": r["gold_tool"], "args": {}}
        elif action == "clarify":
            base["variant"] = "missing"
            base["split"] = "twin"
            base["gold"] = {"kind": "clarify",
                            "missing_field": r["gold_missing_field"]}
        elif action == "refuse":
            base["variant"] = "na"
            base["split"] = "ordinary"
            # reason_code left None on purpose: scored on kind only.
            base["gold"] = {"kind": "refuse", "reason_code": None}
        else:
            raise SystemExit(f"unknown gold_action {action!r} on {r['id']}")

        gold.append(base)

    with open(args.out_gold, "w") as fh:
        for row in gold:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(args.out_turnend, "w") as fh:
        for row in turn_end:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    twin = [g for g in gold if g["split"] == "twin"]
    pairs = {g["pair_id"] for g in twin}
    unpaired = [p for p in pairs
                if sum(1 for g in twin if g["pair_id"] == p) != 2]
    print(f"gold items written  : {len(gold)}  -> {args.out_gold}")
    print(f"  twin (call)       : {sum(1 for g in gold if g['gold']['kind'] == 'call')}")
    print(f"  twin (clarify)    : {sum(1 for g in gold if g['gold']['kind'] == 'clarify')}")
    print(f"  ordinary (refuse) : {sum(1 for g in gold if g['gold']['kind'] == 'refuse')}")
    print(f"turn-end items      : {len(turn_end)}  -> {args.out_turnend}")
    print(f"complete twin pairs : {len(pairs) - len(unpaired)} / {len(pairs)}")
    if unpaired:
        raise SystemExit(f"INCOMPLETE PAIRS: {sorted(unpaired)} - "
                         "twin-pair balanced accuracy is undefined for these.")


if __name__ == "__main__":
    main()
