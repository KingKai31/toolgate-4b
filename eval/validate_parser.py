#!/usr/bin/env python3
"""Per-model parser validation (REQUIREMENT 2).

A grader tuned to one model's formatting is the single most effective way to
fabricate an effect. This tool makes the parser itself auditable:

  sample : draw N outputs per model (stratified: all parse failures first, then
           a seeded random draw of parsed ones) and write them to a CSV with
           the parser's decision and a blank `human_*` column set.
  score  : read the hand-filled CSV back and report, per model,
             - false-reject rate  (human says a valid action is present,
                                   parser said unparsed)
             - misread rate       (both parsed, parser's kind disagrees)
             - false-accept rate  (parser produced an action, human says none)
           each with a Wilson interval, plus the between-model gap in
           false-reject rate, which is what biases a comparison.

Usage:
  python3 -m eval.validate_parser sample --gold g.jsonl --pred base.jsonl ft.jsonl \
        --n 60 --seed 7 --out labels_blank.csv
  # a human fills human_kind / human_missing_field / human_reason_code
  python3 -m eval.validate_parser score --labels labels_filled.csv --out parser_report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.parse_action import parse_action                 # noqa: E402
from eval import metrics as M                              # noqa: E402
from eval.run_eval import read_jsonl                       # noqa: E402

SAMPLE_COLUMNS = [
    "model", "item_id", "gold_kind", "parser_kind", "parser_ok", "parser_method",
    "parser_name", "parser_missing_field", "parser_reason_code",
    "human_kind", "human_missing_field", "human_reason_code", "human_notes",
    "raw_output",
]
VALID_HUMAN = {"call", "clarify", "refuse", "none", ""}


def cmd_sample(args: argparse.Namespace) -> int:
    gold = {g["item_id"]: g for g in read_jsonl(args.gold)}
    by_model: Dict[str, List[Dict]] = {}
    for f in args.pred:
        for p in read_jsonl(f):
            by_model.setdefault(p.get("model", "unnamed"), []).append(p)

    rng = random.Random(args.seed)
    rows: List[Dict[str, Any]] = []
    for model, preds in sorted(by_model.items()):
        scored = []
        for p in preds:
            g = gold.get(p["item_id"], {})
            a = parse_action(p.get("output"),
                             tool_names=g.get("tool_names") or (),
                             schema_params=g.get("schema_params") or (),
                             reason_vocab=g.get("reason_vocab") or ())
            scored.append((p, g, a))
        fails = [s for s in scored if not s[2].ok]
        oks = [s for s in scored if s[2].ok]
        rng.shuffle(oks)
        # Every parse failure is reviewed (that is where bias hides), then fill
        # the remaining budget with a random draw of accepted outputs.
        chosen = fails[: args.n] + oks[: max(0, args.n - len(fails))]
        for p, g, a in chosen:
            rows.append({
                "model": model, "item_id": p["item_id"],
                "gold_kind": (g.get("gold") or {}).get("kind", ""),
                "parser_kind": a.kind or "none", "parser_ok": int(a.ok),
                "parser_method": a.method, "parser_name": a.name or "",
                "parser_missing_field": a.missing_field or "",
                "parser_reason_code": a.reason_code or "",
                "human_kind": "", "human_missing_field": "",
                "human_reason_code": "", "human_notes": "",
                "raw_output": (p.get("output") or "").replace("\r", ""),
            })

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SAMPLE_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    counts: Dict[str, int] = {}
    for r in rows:
        counts[r["model"]] = counts.get(r["model"], 0) + 1
    print(f"wrote {len(rows)} rows for hand-labelling -> {os.path.abspath(args.out)}")
    for m, n in sorted(counts.items()):
        nf = sum(1 for r in rows if r["model"] == m and not int(r["parser_ok"]))
        print(f"  {m}: {n} rows ({nf} of them parser failures, all included)")
    print("Fill human_kind with one of: call | clarify | refuse | none  "
          "(none = the output contains no valid action at all)")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    with open(args.labels, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    labelled = [r for r in rows if (r.get("human_kind") or "").strip().lower() in VALID_HUMAN
                and (r.get("human_kind") or "").strip() != ""]
    bad = [r["item_id"] for r in rows
           if (r.get("human_kind") or "").strip().lower() not in VALID_HUMAN]
    if bad:
        print(f"WARNING: {len(bad)} rows have an unrecognised human_kind; ignored: {bad[:5]}")

    out: Dict[str, Any] = {"n_rows": len(rows), "n_labelled": len(labelled),
                           "unlabelled": len(rows) - len(labelled) - len(bad),
                           "models": {}}
    models = sorted({r["model"] for r in labelled})
    for m in models:
        sel = [r for r in labelled if r["model"] == m]
        hv = [r for r in sel if r["human_kind"].strip().lower() != "none"]   # human: action present
        hn = [r for r in sel if r["human_kind"].strip().lower() == "none"]   # human: no action
        fr = sum(1 for r in hv if not int(r["parser_ok"] or 0))
        fa = sum(1 for r in hn if int(r["parser_ok"] or 0))
        both = [r for r in hv if int(r["parser_ok"] or 0)]
        mis = sum(1 for r in both
                  if r["parser_kind"].strip().lower() != r["human_kind"].strip().lower())
        fld = [r for r in both if r["human_kind"].strip().lower() == "clarify"
               and r["human_missing_field"].strip()]
        fld_wrong = sum(1 for r in fld
                        if r["parser_missing_field"].strip() != r["human_missing_field"].strip())
        out["models"][m] = {
            "n_reviewed": len(sel),
            "false_reject_rate": M.wilson(fr, len(hv), args.alpha).to_dict(),
            "false_accept_rate": M.wilson(fa, len(hn), args.alpha).to_dict(),
            "kind_misread_rate": M.wilson(mis, len(both), args.alpha).to_dict(),
            "missing_field_misread_rate": M.wilson(fld_wrong, len(fld), args.alpha).to_dict(),
            "method_counts": _counts(r["parser_method"] for r in sel),
        }
    if len(models) == 2:
        a, b = models
        ra = out["models"][a]["false_reject_rate"]["point"]
        rb = out["models"][b]["false_reject_rate"]["point"]
        gap = None if None in (ra, rb) else ra - rb
        out["false_reject_gap"] = {"models": [a, b], "gap": gap,
                                   "interpretation": (
                                       "A non-zero gap means the parser is harder on one model; "
                                       "any reported effect smaller than this gap is not "
                                       "distinguishable from a grading artefact.")}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))
    return 0


def _counts(it) -> Dict[str, int]:
    d: Dict[str, int] = {}
    for x in it:
        d[x] = d.get(x, 0) + 1
    return dict(sorted(d.items(), key=lambda kv: -kv[1]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="per-model parser validation")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--gold", required=True)
    s.add_argument("--pred", required=True, nargs="+")
    s.add_argument("--n", type=int, default=50)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="parser_labels_blank.csv")
    s.set_defaults(fn=cmd_sample)
    t = sub.add_parser("score")
    t.add_argument("--labels", required=True)
    t.add_argument("--alpha", type=float, default=0.05)
    t.add_argument("--out", default="parser_report.json")
    t.set_defaults(fn=cmd_score)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
