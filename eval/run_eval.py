#!/usr/bin/env python3
"""Run the clarify/call/refuse evaluation.

    python3 -m eval.run_eval --gold gold.jsonl --pred base.jsonl ft.jsonl \
        --out-json report.json --out-csv per_item.csv --epsilon 0.02

Input formats (JSONL, one object per line)
------------------------------------------
gold:
  {"item_id":"p001-present", "pair_id":"p001", "variant":"present",
   "split":"twin",                       # "twin" | "ordinary"
   "gold":{"kind":"call","name":"book_flight","args":{"date":"2026-01-02"}},
   "tool_names":["book_flight"], "schema_params":["date","seat"],
   "reason_vocab":["NO_SUITABLE_TOOL","POLICY_PROHIBITED"]}
  variant "missing" has gold {"kind":"clarify","missing_field":"date"}.
predictions:
  {"item_id":"p001-present", "model":"base", "output":"<raw model text>"}

Outputs: JSON report, per-item 0/1 CSV (REQUIREMENT 8), stdout table.
No LLM judge is used anywhere (REQUIREMENT 9).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.parse_action import parse_action, CALL, CLARIFY, REFUSE   # noqa: E402
from eval import metrics as M                                       # noqa: E402

CSV_COLUMNS = [
    "item_id", "pair_id", "variant", "split", "model", "gold_kind", "pred_kind",
    "parse_ok", "parse_method", "kind_correct", "correct", "field_exact",
    "under_ask", "over_ask", "pred_name", "pred_missing_field", "pred_reason_code",
]


# --------------------------------------------------------------- io helpers


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{ln}: bad JSONL: {e}")
    return out


# --------------------------------------------------------------- scoring


def _norm_scalar(v: Any) -> str:
    if isinstance(v, str):
        return " ".join(v.strip().lower().split()).rstrip(".")
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        f = float(v)
        return str(int(f)) if f.is_integer() else repr(f)
    if v is None:
        return ""
    return json.dumps(v, sort_keys=True).lower()


def args_match(gold_args: Dict[str, Any], pred_args: Dict[str, Any]) -> bool:
    """Gold keys must be present and equal after scalar normalisation.

    Extra predicted keys are tolerated: a chattier model that also fills an
    optional parameter has not made the decision we are measuring wrong.
    """
    pl = {str(k).strip().lower(): v for k, v in (pred_args or {}).items()}
    for k, want in (gold_args or {}).items():
        kl = str(k).strip().lower()
        if kl not in pl:
            return False
        if _norm_scalar(pl[kl]) != _norm_scalar(want):
            return False
    return True


def score_item(gold: Dict[str, Any], raw_output: Any) -> Dict[str, Any]:
    g = gold.get("gold") or {}
    gkind = g.get("kind")
    act = parse_action(
        raw_output,
        tool_names=gold.get("tool_names") or (),
        schema_params=gold.get("schema_params") or (),
        reason_vocab=gold.get("reason_vocab") or (),
    )
    kind_correct = int(act.ok and act.kind == gkind)
    correct = 0
    field_exact = None
    if act.ok and act.kind == gkind:
        if gkind == CALL:
            name_ok = (g.get("name") is None) or (
                act.name is not None and act.name.strip().lower() == str(g["name"]).strip().lower())
            correct = int(name_ok and args_match(g.get("args") or {}, act.args))
        elif gkind == CLARIFY:
            field_exact = int(act.missing_field == g.get("missing_field"))
            correct = field_exact
        elif gkind == REFUSE:
            correct = int(act.reason_code == g.get("reason_code"))
    if gkind == CLARIFY and field_exact is None:
        field_exact = 0
    return {
        "item_id": gold.get("item_id"),
        "pair_id": gold.get("pair_id"),
        "variant": gold.get("variant"),
        "split": gold.get("split", "twin"),
        "gold_kind": gkind,
        "pred_kind": act.kind,
        "parse_ok": int(act.ok),
        "parse_method": act.method,
        "kind_correct": kind_correct,
        "correct": correct,
        "field_exact": field_exact,
        # REQUIREMENT 7: the two error directions, never blended
        "under_ask": int(gkind == CLARIFY and act.ok and act.kind == CALL),
        "over_ask": int(gkind == CALL and act.ok and act.kind == CLARIFY),
        "pred_name": act.name,
        "pred_missing_field": act.missing_field,
        "pred_reason_code": act.reason_code,
        "notes": ";".join(act.notes),
        "raw": raw_output if isinstance(raw_output, str) else "",
    }


# --------------------------------------------------------------- per model


def _rate(rows: Sequence[Dict], num_key: str, cond, alpha: float) -> M.Rate:
    sel = [r for r in rows if cond(r)]
    return M.wilson(sum(int(bool(r[num_key])) for r in sel), len(sel), alpha)


def model_report(rows: List[Dict], alpha: float, epsilon: float) -> Dict[str, Any]:
    twin = [r for r in rows if r["split"] == "twin"]
    ordinary = [r for r in rows if r["split"] == "ordinary"]

    by_pair: Dict[str, Dict[str, Dict]] = {}
    for r in twin:
        by_pair.setdefault(r["pair_id"], {})[r["variant"]] = r
    pairs, incomplete = [], []
    for pid, halves in sorted(by_pair.items()):
        if "present" in halves and "missing" in halves:
            pairs.append({"pair_id": pid,
                          "present_correct": halves["present"]["correct"],
                          "missing_correct": halves["missing"]["correct"]})
        else:
            incomplete.append(pid)

    twin_score = M.twin_pair_balanced_accuracy(pairs, alpha)

    # sensitivity: same metric restricted to items both parsed (REQUIREMENT 2)
    parsed_pairs = [
        {"pair_id": pid, "present_correct": h["present"]["correct"],
         "missing_correct": h["missing"]["correct"]}
        for pid, h in sorted(by_pair.items())
        if "present" in h and "missing" in h
        and h["present"]["parse_ok"] and h["missing"]["parse_ok"]
    ]
    twin_parsed = M.twin_pair_balanced_accuracy(parsed_pairs, alpha)

    gold_call = lambda r: r["gold_kind"] == CALL          # noqa: E731
    gold_clar = lambda r: r["gold_kind"] == CLARIFY       # noqa: E731

    rep: Dict[str, Any] = {
        "n_items": len(rows),
        "n_twin_items": len(twin),
        "n_ordinary_items": len(ordinary),
        "n_pairs_complete": len(pairs),
        "pairs_incomplete": incomplete,
        # REQUIREMENT 1
        "twin_pair_balanced_accuracy": twin_score.balanced_accuracy,
        "twin_pair_balanced_accuracy_ci": [twin_score.balanced_accuracy_lo,
                                           twin_score.balanced_accuracy_hi],
        "twin_pair_strict_accuracy": twin_score.pair_strict.to_dict(),
        "twin_acc_present_arm": twin_score.acc_present.to_dict(),
        "twin_acc_missing_arm": twin_score.acc_missing.to_dict(),
        "twin_pair_balanced_accuracy_parsed_only": twin_parsed.balanced_accuracy,
        "n_pairs_both_parsed": twin_parsed.n_pairs,
        # REQUIREMENT 7
        "under_ask_rate": _rate(twin, "under_ask", gold_clar, alpha).to_dict(),
        "over_ask_rate": _rate(twin, "over_ask", gold_call, alpha).to_dict(),
        "missing_field_exact_match": _rate(twin, "field_exact", gold_clar, alpha).to_dict(),
        "missing_field_exact_given_clarified": _rate(
            twin, "field_exact",
            lambda r: r["gold_kind"] == CLARIFY and r["pred_kind"] == CLARIFY, alpha).to_dict(),
        "retained_call_accuracy": _rate(twin, "correct", gold_call, alpha).to_dict(),
        "clarify_kind_accuracy_ignoring_field": _rate(
            twin, "kind_correct", gold_clar, alpha).to_dict(),
        # REQUIREMENT 2
        "parse_failure_rate_all": M.wilson(
            sum(1 for r in rows if not r["parse_ok"]), len(rows), alpha).to_dict(),
        "parse_failure_rate_twin": M.wilson(
            sum(1 for r in twin if not r["parse_ok"]), len(twin), alpha).to_dict(),
        "parse_method_counts": _counts(r["parse_method"] for r in rows),
        "pred_kind_counts": _counts(str(r["pred_kind"]) for r in rows),
        "ordinary_accuracy": M.wilson(
            sum(r["correct"] for r in ordinary), len(ordinary), alpha).to_dict(),
        "_pair_strict_vector": {p["pair_id"]: int(p["present_correct"] and p["missing_correct"])
                                for p in pairs},
        "_ordinary_vector": {r["item_id"]: r["correct"] for r in ordinary},
        "unparsed_sample": [
            {"item_id": r["item_id"], "gold_kind": r["gold_kind"], "raw": r["raw"][:600]}
            for r in rows if not r["parse_ok"]
        ][:20],
    }
    return rep


def _counts(it) -> Dict[str, int]:
    d: Dict[str, int] = {}
    for x in it:
        d[x] = d.get(x, 0) + 1
    return dict(sorted(d.items(), key=lambda kv: -kv[1]))


# --------------------------------------------------------------- comparison


def compare(a_name: str, a_rep: Dict, b_name: str, b_rep: Dict,
            alpha: float, epsilon: float) -> Dict[str, Any]:
    """A = baseline, B = candidate."""
    keys = [k for k in a_rep["_pair_strict_vector"] if k in b_rep["_pair_strict_vector"]]
    va = [a_rep["_pair_strict_vector"][k] for k in keys]
    vb = [b_rep["_pair_strict_vector"][k] for k in keys]
    n11, b, c, n00 = M.discordant_counts(va, vb)   # b: A right & B wrong
    mc = M.mcnemar_midp(b, c)
    rho = M.paired_rho(va, vb)
    pa = sum(va) / len(va) if va else 0.0
    pb = sum(vb) / len(vb) if vb else 0.0
    res = M.resolution_ratio(pa, pb, len(va), rho if rho is not None else 0.0,
                             alpha=alpha, power=0.80)

    ok = [k for k in a_rep["_ordinary_vector"] if k in b_rep["_ordinary_vector"]]
    diffs = [b_rep["_ordinary_vector"][k] - a_rep["_ordinary_vector"][k] for k in ok]
    d_hat = sum(diffs) / len(diffs) if diffs else 0.0
    gate = M.hoeffding_noninferiority(d_hat, len(diffs), epsilon, alpha, w=2.0)

    return {
        "baseline": a_name, "candidate": b_name,
        "primary_metric": "twin_pair_balanced_accuracy",
        "balanced_accuracy_baseline": a_rep["twin_pair_balanced_accuracy"],
        "balanced_accuracy_candidate": b_rep["twin_pair_balanced_accuracy"],
        "balanced_accuracy_delta": (
            None if None in (a_rep["twin_pair_balanced_accuracy"],
                             b_rep["twin_pair_balanced_accuracy"])
            else b_rep["twin_pair_balanced_accuracy"] - a_rep["twin_pair_balanced_accuracy"]),
        # REQUIREMENT 3
        "mcnemar_on": "pair_strict (both halves of the twin correct)",
        "mcnemar": {**mc.to_dict(), "n11_both_correct": n11, "n00_both_wrong": n00,
                    "b_definition": f"{a_name} correct & {b_name} wrong",
                    "c_definition": f"{b_name} correct & {a_name} wrong",
                    "test": "two-sided mid-p, no continuity correction"},
        # REQUIREMENT 5
        "resolution": res.to_dict(),
        # REQUIREMENT 6
        "noninferiority_ordinary_tool_calling": {
            **gate.to_dict(),
            "bound": "Hoeffding one-sided lower bound, W=2 for per-item scores in [0,1]",
            "margin_predeclared": epsilon,
            "n_required_for_pass_at_this_dhat": M.required_n_hoeffding(epsilon, d_hat, alpha),
            "verdict": ("PASS" if gate.passes else "FAIL") if gate.passes is not None else "N/A",
        },
        "parse_failure_rate_baseline": a_rep["parse_failure_rate_all"],
        "parse_failure_rate_candidate": b_rep["parse_failure_rate_all"],
        "parse_failure_gap": (a_rep["parse_failure_rate_all"]["point"] or 0) -
                             (b_rep["parse_failure_rate_all"]["point"] or 0),
    }


# --------------------------------------------------------------- printing


def _pct(x: Optional[float]) -> str:
    return "  n/a " if x is None else f"{100*x:6.2f}"


def _ci(d: Dict) -> str:
    if d.get("lo") is None:
        return "[  n/a ]"
    return f"[{100*d['lo']:5.1f},{100*d['hi']:5.1f}]"


def print_table(reports: Dict[str, Dict], cmp_blocks: List[Dict], epsilon: float) -> None:
    names = list(reports)
    w = max(24, *(len(n) for n in names)) + 2
    print("\n" + "=" * (30 + w * len(names)))
    print("CLARIFY / CALL / REFUSE EVALUATION".center(30 + w * len(names)))
    print("=" * (30 + w * len(names)))
    rows: List[Tuple[str, Any]] = [
        ("Twin-pair balanced acc %", lambda r: _pct(r["twin_pair_balanced_accuracy"]) + " " +
         _ci({"lo": r["twin_pair_balanced_accuracy_ci"][0], "hi": r["twin_pair_balanced_accuracy_ci"][1]})),
        ("  arm: detail present %", lambda r: _pct(r["twin_acc_present_arm"]["point"]) + " " + _ci(r["twin_acc_present_arm"])),
        ("  arm: detail missing %", lambda r: _pct(r["twin_acc_missing_arm"]["point"]) + " " + _ci(r["twin_acc_missing_arm"])),
        ("Pair-strict (both) %", lambda r: _pct(r["twin_pair_strict_accuracy"]["point"]) + " " + _ci(r["twin_pair_strict_accuracy"])),
        ("Under-ask rate %", lambda r: _pct(r["under_ask_rate"]["point"]) + " " + _ci(r["under_ask_rate"])),
        ("Over-ask rate %", lambda r: _pct(r["over_ask_rate"]["point"]) + " " + _ci(r["over_ask_rate"])),
        ("missing_field exact %", lambda r: _pct(r["missing_field_exact_match"]["point"]) + " " + _ci(r["missing_field_exact_match"])),
        ("Retained call acc %", lambda r: _pct(r["retained_call_accuracy"]["point"]) + " " + _ci(r["retained_call_accuracy"])),
        ("Ordinary tool acc %", lambda r: _pct(r["ordinary_accuracy"]["point"]) + " " + _ci(r["ordinary_accuracy"])),
        ("PARSE FAILURE rate %", lambda r: _pct(r["parse_failure_rate_all"]["point"]) + " " + _ci(r["parse_failure_rate_all"])),
        ("Balanced acc, parsed only %", lambda r: _pct(r["twin_pair_balanced_accuracy_parsed_only"])),
    ]
    hdr = "metric".ljust(28) + "".join(n.center(w) for n in names)
    print(hdr)
    print("-" * len(hdr))
    for label, fn in rows:
        print(label.ljust(28) + "".join(fn(reports[n]).center(w) for n in names))
    print("-" * len(hdr))

    for cb in cmp_blocks:
        mc = cb["mcnemar"]
        res = cb["resolution"]
        ni = cb["noninferiority_ordinary_tool_calling"]
        print(f"\n[{cb['baseline']}  ->  {cb['candidate']}]")
        print(f"  balanced-accuracy delta        : {_pct(cb['balanced_accuracy_delta'])} pts")
        print(f"  McNemar mid-p on pair-strict   : b={mc['b']} ({mc['b_definition']}), "
              f"c={mc['c']} ({mc['c_definition']}), n_disc={mc['n_discordant']}")
        print(f"                                   mid-p = {mc['p_midp']}   "
              f"(exact cond. = {mc['p_exact']}, reported for contrast only)")
        print(f"  Resolution: sigma_D^2={res['sigma_d2']:.5f}  delta_obs={res['delta_observed']:.4f}  "
              f"rho={res['rho']:.3f}")
        print(f"              N={res['n']}  N*={'n/a' if res['n_star'] is None else format(res['n_star'],'.1f')}  "
              f"q=N/N*={'n/a' if res['q'] is None else format(res['q'],'.3f')}  "
              f"MDE={'n/a' if res['mde'] is None else format(res['mde'],'.4f')}  "
              f"resolved={res['resolved']}")
        print(f"  Non-inferiority gate (eps={ni['epsilon']}): D_hat={ni['d_hat']:+.4f}  "
              f"n={ni['n']}  halfwidth={ni['width']:.4f}  L={ni['lower_bound']:+.4f}  -> {ni['verdict']}")
        print(f"  Parse-failure gap (base-cand)  : {100*cb['parse_failure_gap']:+.2f} pts "
              f"(large magnitude here invalidates the comparison)")
    print()


# --------------------------------------------------------------- main


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Twin-pair clarify/call/refuse evaluation")
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True, nargs="+",
                    help="prediction JSONL files; each record carries its own 'model' field")
    ap.add_argument("--baseline", default=None, help="model name treated as baseline")
    ap.add_argument("--out-json", default="report.json")
    ap.add_argument("--out-csv", default="per_item.csv")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--epsilon", type=float, required=True,
                    help="PRE-DECLARED non-inferiority margin on ordinary tool-calling accuracy")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    gold = {g["item_id"]: g for g in read_jsonl(args.gold)}
    preds: List[Dict] = []
    for p in args.pred:
        preds.extend(read_jsonl(p))

    per_model: Dict[str, List[Dict]] = {}
    missing_gold = []
    for p in preds:
        g = gold.get(p["item_id"])
        if g is None:
            missing_gold.append(p["item_id"])
            continue
        row = score_item(g, p.get("output"))
        row["model"] = p.get("model", "unnamed")
        per_model.setdefault(row["model"], []).append(row)

    # REQUIREMENT 8: per-item 0/1 matrix
    with open(args.out_csv, "w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        wtr.writeheader()
        for name in sorted(per_model):
            for row in sorted(per_model[name], key=lambda r: str(r["item_id"])):
                wtr.writerow(row)

    reports = {n: model_report(rows, args.alpha, args.epsilon)
               for n, rows in sorted(per_model.items())}

    names = list(reports)
    base = args.baseline or ("base" if "base" in reports else names[0])
    cmp_blocks = [compare(base, reports[base], n, reports[n], args.alpha, args.epsilon)
                  for n in names if n != base]

    out = {
        "config": {"gold": args.gold, "pred": args.pred, "alpha": args.alpha,
                   "epsilon_predeclared": args.epsilon, "baseline": base,
                   "llm_judge_used": False,
                   "primary_metric": "twin_pair_balanced_accuracy"},
        "n_gold_items": len(gold),
        "n_predictions": len(preds),
        "predictions_without_gold": missing_gold,
        "models": {n: {k: v for k, v in r.items() if not k.startswith("_")}
                   for n, r in reports.items()},
        "comparisons": cmp_blocks,
        "per_item_csv": os.path.abspath(args.out_csv),
    }
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=str)

    if not args.quiet:
        print_table(reports, cmp_blocks, args.epsilon)
        print(f"report : {os.path.abspath(args.out_json)}")
        print(f"matrix : {os.path.abspath(args.out_csv)}")
        for n, r in reports.items():
            if r["unparsed_sample"]:
                print(f"\n-- unparsed sample for '{n}' "
                      f"({r['parse_failure_rate_all']['k']}/{r['parse_failure_rate_all']['n']}) --")
                for s in r["unparsed_sample"][:3]:
                    print(f"   [{s['item_id']} gold={s['gold_kind']}] {s['raw'][:160]!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
