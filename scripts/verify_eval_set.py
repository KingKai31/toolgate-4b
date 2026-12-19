#!/usr/bin/env python3
"""Independent integrity check on the frozen eval set.

Run by a different pass than the one that wrote the set, on the theory that
the author of a benchmark is the worst person to check it. Everything here is
mechanical: no judgement, no sampling, every item every time.

Checks:
  1. every CLARIFY target is genuinely in its tool's `required` array
  2. every twin pair has exactly two halves, same tool, opposite actions
  3. no tool's dropped field is dominated by one parameter - otherwise a model
     wins by learning "always ask for the branch" rather than by noticing
     absence
  4. declines name no gold tool, turn-enders name no gold field
"""
import json
import sys
from collections import defaultdict


def main():
    rows = [json.loads(l) for l in open("eval/eval_set.jsonl") if l.strip()]
    pool = {t["name"]: t for t in json.load(open("eval/toolpool_eval.json"))["tools"]}
    fail = []

    for r in rows:
        if r["gold_action"] != "clarify":
            continue
        t = pool.get(r["gold_tool"])
        if not t:
            fail.append(f"{r['id']}: gold tool {r['gold_tool']!r} not in pool")
        elif r["gold_missing_field"] not in t["parameters"]["required"]:
            fail.append(f"{r['id']}: {r['gold_missing_field']!r} is not required "
                        f"on {r['gold_tool']}")

    pairs = defaultdict(list)
    for r in rows:
        if r.get("pair_id"):
            pairs[r["pair_id"]].append(r)
    for pid, rs in pairs.items():
        if len(rs) != 2:
            fail.append(f"pair {pid}: {len(rs)} halves, expected 2")
            continue
        if {x["gold_action"] for x in rs} != {"call", "clarify"}:
            fail.append(f"pair {pid}: actions are not one call and one clarify")
        if len({x["gold_tool"] for x in rs}) != 1:
            fail.append(f"pair {pid}: halves name different tools")

    drop = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r["gold_action"] == "clarify":
            drop[r["gold_tool"]][r["gold_missing_field"]] += 1
    for tool, d in drop.items():
        total = sum(d.values())
        top = max(d.values())
        if total >= 4 and top / total > 0.7:
            fail.append(f"{tool}: {top}/{total} clarifies drop the same field - "
                        "a model can win on position instead of absence")

    for r in rows:
        if r["gold_action"] == "refuse" and r.get("gold_tool"):
            fail.append(f"{r['id']}: a decline names a gold tool")
        if r["gold_action"] == "respond" and r.get("gold_missing_field"):
            fail.append(f"{r['id']}: a turn-ender names a gold field")

    print(f"items                : {len(rows)}")
    print(f"twin pairs           : {len(pairs)}")
    print(f"declines             : {sum(1 for r in rows if r['gold_action'] == 'refuse')}")
    print(f"turn-enders          : {sum(1 for r in rows if r['gold_action'] == 'respond')}")
    print("\ndropped-field spread per tool:")
    for tool, d in sorted(drop.items()):
        print(f"  {tool:<24} {dict(d)}")

    if fail:
        print(f"\nFAIL ({len(fail)}):")
        for f in fail:
            print("  " + f)
        return 1
    print("\nPASS - all label-integrity checks clear.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
