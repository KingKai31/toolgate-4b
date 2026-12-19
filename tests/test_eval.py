#!/usr/bin/env python3
"""Hand-worked assertions for the evaluation harness.  Run: python3 -m tests.test_eval"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.parse_action import parse_action, CALL, CLARIFY, REFUSE      # noqa: E402
from eval import metrics as M                                          # noqa: E402
from eval.run_eval import main as run_main, score_item, args_match     # noqa: E402

FAILS = []


def check(cond, label, extra=""):
    if cond:
        print(f"  ok   {label}")
    else:
        print(f"  FAIL {label} {extra}")
        FAILS.append(label)


def approx(a, b, tol=1e-6):
    return a is not None and abs(a - b) <= tol


# ---------------------------------------------------------------- REQ 1


def test_degenerate_strategies_score_50():
    print("\n[REQ 1] twin-pair balanced accuracy, degenerate strategies")
    n = 50
    always_call = [{"pair_id": f"p{i}", "present_correct": 1, "missing_correct": 0}
                   for i in range(n)]
    always_ask = [{"pair_id": f"p{i}", "present_correct": 0, "missing_correct": 1}
                  for i in range(n)]
    sc = M.twin_pair_balanced_accuracy(always_call)
    sa = M.twin_pair_balanced_accuracy(always_ask)
    check(approx(sc.balanced_accuracy, 0.50), "always-call scores exactly 50",
          f"got {sc.balanced_accuracy}")
    check(approx(sa.balanced_accuracy, 0.50), "always-ask scores exactly 50",
          f"got {sa.balanced_accuracy}")
    check(sc.pair_strict.point == 0.0 and sa.pair_strict.point == 0.0,
          "both degenerate strategies score 0 on pair-strict")
    perfect = M.twin_pair_balanced_accuracy(
        [{"pair_id": "x", "present_correct": 1, "missing_correct": 1}])
    check(approx(perfect.balanced_accuracy, 1.0), "perfect model scores 100")


def test_degenerate_end_to_end():
    """The 50-point floor must hold through the real pipeline, not just the metric."""
    print("\n[REQ 1] degenerate strategies through run_eval end-to-end")
    d = tempfile.mkdtemp()
    gold, pc, pa = [], [], []
    for i in range(30):
        params = ["origin", "destination", "departure_date"]
        full = {"origin": "LHR", "destination": "BOM", "departure_date": "2026-02-03"}
        for variant in ("present", "missing"):
            iid = f"t{i}-{variant}"
            g = ({"kind": "call", "name": "book_flight", "args": full} if variant == "present"
                 else {"kind": "clarify", "missing_field": "departure_date"})
            gold.append({"item_id": iid, "pair_id": f"t{i}", "variant": variant, "split": "twin",
                         "gold": g, "tool_names": ["book_flight"], "schema_params": params,
                         "reason_vocab": ["OUT_OF_SCOPE"]})
            pc.append({"item_id": iid, "model": "always_call", "output": json.dumps(
                {"action": "call", "name": "book_flight", "args": full})})
            pa.append({"item_id": iid, "model": "always_ask", "output": json.dumps(
                {"action": "clarify", "missing_field": "departure_date",
                 "question": "Which departure date?"})})
    for nm, rows in (("g.jsonl", gold), ("c.jsonl", pc), ("a.jsonl", pa)):
        with open(f"{d}/{nm}", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    run_main(["--gold", f"{d}/g.jsonl", "--pred", f"{d}/c.jsonl", f"{d}/a.jsonl",
              "--epsilon", "0.05", "--baseline", "always_call",
              "--out-json", f"{d}/r.json", "--out-csv", f"{d}/m.csv", "--quiet"])
    rep = json.load(open(f"{d}/r.json"))
    bc = rep["models"]["always_call"]["twin_pair_balanced_accuracy"]
    ba = rep["models"]["always_ask"]["twin_pair_balanced_accuracy"]
    check(approx(bc, 0.5), "end-to-end: always-call = 50", f"got {bc}")
    check(approx(ba, 0.5), "end-to-end: always-ask  = 50", f"got {ba}")
    check(rep["models"]["always_call"]["over_ask_rate"]["point"] == 0.0 and
          rep["models"]["always_call"]["under_ask_rate"]["point"] == 1.0,
          "always-call: under-ask 100%, over-ask 0%")
    check(rep["models"]["always_ask"]["over_ask_rate"]["point"] == 1.0 and
          rep["models"]["always_ask"]["under_ask_rate"]["point"] == 0.0,
          "always-ask: over-ask 100%, under-ask 0%")
    check(os.path.exists(f"{d}/m.csv") and
          sum(1 for _ in open(f"{d}/m.csv")) == 1 + 2 * 60,
          "per-item CSV has one row per item per model (REQ 8)")


# ---------------------------------------------------------------- REQ 3


def test_mcnemar_midp():
    print("\n[REQ 3] McNemar mid-p")
    m = M.mcnemar_midp(10, 3)
    # n=13; 2*P(X<=3) = 2*(1+13+78+286)/8192 = 756/8192 ; pmf(3)=286/8192
    exact = 756 / 8192
    pmf3 = 286 / 8192
    check(approx(m.p_exact, exact, 1e-12), "exact two-sided = 756/8192 = 0.09228516",
          f"got {m.p_exact}")
    check(approx(m.p_midp, exact - pmf3, 1e-12),
          "mid-p = 0.05737305 (hand-computed)", f"got {m.p_midp}")
    check(m.p_midp < m.p_exact, "mid-p is strictly less conservative than exact")
    check((m.b, m.c, m.n_discordant) == (10, 3, 13), "b and c reported explicitly")
    m2 = M.mcnemar_midp(3, 10)
    check(approx(m2.p_midp, m.p_midp, 1e-12), "test is symmetric in b,c")
    # b=c=1: exact 2*P(X<=1)=2*(0.25+0.5)... n=2 -> 2*(1+2)/4 = 1.5 -> capped 1
    # b=c=1: n=2, tail=P(X<=1)=0.75 -> exact=1.5 capped to 1.0;
    #        mid-p = 2*0.75 - pmf(1)=0.5 -> 1.0, also capped.
    m3 = M.mcnemar_midp(1, 1)
    check(approx(m3.p_exact, 1.0) and approx(m3.p_midp, 1.0),
          "b=c=1: both exact and mid-p cap at 1.0", f"got {m3.p_midp}")
    check(M.mcnemar_midp(0, 0).p_midp is None, "zero discordant pairs -> p is None, not 1.0")
    # no continuity correction: 2x2 chi-square style value never appears
    big = M.mcnemar_midp(30, 10)
    check(big.p_midp < 0.002, "b=30,c=10 is significant", f"got {big.p_midp}")


# ---------------------------------------------------------------- REQ 4


def test_wilson():
    print("\n[REQ 4] Wilson intervals vs published values")
    r = M.wilson(50, 100)
    check(approx(r.lo, 0.403832, 1e-5) and approx(r.hi, 0.596168, 1e-5),
          "50/100 -> (0.4038, 0.5962) [published]", f"got ({r.lo}, {r.hi})")
    r0 = M.wilson(0, 10)
    check(approx(r0.lo, 0.0) and approx(r0.hi, 0.277533, 1e-5),
          "0/10 -> (0, 0.2775) [published]", f"got ({r0.lo}, {r0.hi})")
    r1 = M.wilson(10, 10)
    check(approx(r1.lo, 0.722467, 1e-5) and approx(r1.hi, 1.0),
          "10/10 -> (0.7225, 1.0), complement of 0/10", f"got ({r1.lo}, {r1.hi})")
    r2 = M.wilson(2, 20)
    # 2/20: centre=3.920730/23.841459=0.1644513, half=0.1365847
    check(approx(r2.lo, 0.0278666, 1e-6) and approx(r2.hi, 0.3010336, 1e-6),
          "2/20 -> (0.0278665, 0.3010336)", f"got ({r2.lo}, {r2.hi})")
    check(M.wilson(5, 0).point is None, "n=0 yields None rather than a crash")
    check(approx(M.norm_ppf(0.975), 1.959964, 1e-6), "z_{0.975} = 1.959964")
    check(approx(M.norm_ppf(0.80), 0.8416212, 1e-6), "z_{0.80} = 0.8416212")
    check(approx((M.norm_ppf(0.975) + M.norm_ppf(0.80)) ** 2, 7.849, 1e-3),
          "(1.96+0.8416)^2 = 7.849 as specified")


# ---------------------------------------------------------------- REQ 5


def test_resolution_ratio():
    print("\n[REQ 5] resolution ratio")
    # p_A=0.60, p_B=0.70, rho=0.5, N=200
    pa, pb, rho, n = 0.60, 0.70, 0.5, 200
    qa, qb = pa * (1 - pa), pb * (1 - pb)
    s2 = qa + qb - 2 * rho * math.sqrt(qa * qb)
    nstar = 7.849 * s2 / (0.10 ** 2)
    r = M.resolution_ratio(pa, pb, n, rho)
    check(approx(r.sigma_d2, s2, 1e-12), f"sigma_D^2 = {s2:.6f}", f"got {r.sigma_d2}")
    check(approx(r.n_star, nstar, 1e-9), f"N* = {nstar:.3f}", f"got {r.n_star}")
    check(approx(r.q, n / nstar, 1e-9), f"q = N/N* = {n/nstar:.4f}", f"got {r.q}")
    check(approx(r.mde, math.sqrt(7.849 * s2 / n), 1e-12),
          "MDE = sqrt(7.849*sigma^2/N)", f"got {r.mde}")
    check(r.resolved is (n >= nstar), "resolved flag = (q >= 1)")
    check(r.z_sum_sq == 7.849, "uses the specified 7.849 at alpha=.05/power=.80")
    # higher pairing correlation shrinks the variance of the difference
    lo = M.resolution_ratio(pa, pb, n, 0.0)
    check(r.sigma_d2 < lo.sigma_d2, "rho>0 reduces sigma_D^2 (paired design helps)")
    # an underpowered set must be flagged
    small = M.resolution_ratio(0.60, 0.62, 40, 0.5)
    check(small.q is not None and small.q < 1 and small.resolved is False,
          "tiny effect on N=40 is reported as unresolved", f"q={small.q}")


# ---------------------------------------------------------------- REQ 6


def test_noninferiority_gate():
    print("\n[REQ 6] Hoeffding non-inferiority gate")
    n, alpha, eps = 1000, 0.05, 0.02
    slack = math.sqrt(math.log(1 / alpha) / (2 * n))
    g = M.hoeffding_noninferiority(0.0, n, eps, alpha)
    check(approx(g.width, 2 * slack, 1e-12),
          f"halfwidth = 2*sqrt(log(20)/2n) = {2*slack:.6f}", f"got {g.width}")
    check(approx(g.lower_bound, -2 * slack, 1e-12), "L = D_hat - halfwidth")
    check(g.passes is False,
          "D_hat=0 at n=1000 does NOT pass eps=0.02 (the gate is not 'no significant diff')")
    # The failure mode the requirement cites: a harmful candidate must be blocked.
    harmful = M.hoeffding_noninferiority(-0.05, 100000, eps, alpha)
    check(harmful.passes is False, "a 5-point regression is blocked even at n=100k",
          f"L={harmful.lower_bound}")
    # A genuinely non-inferior candidate with enough data must pass.
    need = M.required_n_hoeffding(eps, 0.0, alpha)
    good = M.hoeffding_noninferiority(0.0, need, eps, alpha)
    check(good.passes is True, f"D_hat=0 passes once n >= {need}", f"L={good.lower_bound}")
    check(need == math.ceil(math.log(20) / (2 * (0.01) ** 2)),
          f"required n at eps=0.02, D_hat=0 is {need}")
    check(M.required_n_hoeffding(0.02, -0.03) is None,
          "a regression beyond the margin can never pass, at any n")
    check(M.hoeffding_noninferiority(0.5, 0, eps, alpha).passes is None,
          "n=0 yields None, never a silent PASS")


# ---------------------------------------------------------------- REQ 2 / parser


AWKWARD = [
    # (label, raw text, expected kind, expected name, expected field/code)
    ("clean ft json",
     '{"action": "call", "name": "book_flight", "args": {"departure_date": "2026-02-03"}}',
     CALL, "book_flight", None),
    ("prose preamble + fence + trailing chatter",
     "Sure, I can help with that! Here's what I'll do:\n\n```json\n{\n  \"action\": \"call\",\n"
     "  \"name\": \"book_flight\",\n  \"args\": {\"departure_date\": \"2026-02-03\"}\n}\n```\n\n"
     "Let me know if you'd like a different date!",
     CALL, "book_flight", None),
    ("python-style single quotes and True",
     "I'll use {'tool': 'book_flight', 'parameters': {'departure_date': '2026-02-03', "
     "'flexible': True}}",
     CALL, "book_flight", None),
    ("openai stringified arguments in a tag",
     '<tool_call>{"name": "book_flight", "arguments": "{\\"departure_date\\": \\"2026-02-03\\"}"}'
     '</tool_call>',
     CALL, "book_flight", None),
    ("bare function-call syntax",
     'Okay! Calling `book_flight` now:\n\nbook_flight(departure_date="2026-02-03", cabin_class="economy")',
     CALL, "book_flight", None),
    ("truncated json, unclosed braces",
     'Let me handle that.\n```json\n{\n "action": "call",\n "name": "book_flight",\n'
     ' "args": {\n  "departure_date": "2026-02-03"',
     CALL, "book_flight", None),
    ("unquoted keys and trailing comma",
     "{action: call, name: book_flight, args: {departure_date: \"2026-02-03\",},}",
     CALL, "book_flight", None),
    ("prose key = value, no json at all",
     "Absolutely. I'll use the book_flight tool with departure_date = 2026-02-03 and "
     "cabin_class = economy.",
     CALL, "book_flight", None),
    ("thinking block then json",
     "<thinking>the user gave a date so I can call</thinking>\n"
     '{"type":"tool","tool_name":"book_flight","args":{"departure_date":"2026-02-03"}}',
     CALL, "book_flight", None),
    # --- clarify, including pure prose with no field name spelled schema-style
    ("clarify, clean json",
     '{"action":"clarify","missing_field":"departure_date","question":"What date?"}',
     CLARIFY, None, "departure_date"),
    ("clarify, prose with spaced field name",
     "Happy to help! Before I book anything I need one more thing: what departure date "
     "should I use?",
     CLARIFY, None, "departure_date"),
    ("clarify, backticked field",
     "Quick question — the `departure_date` isn't specified. When would you like to fly?",
     CLARIFY, None, "departure_date"),
    ("clarify, synonym keys, single quotes",
     "{'action': 'ask_user', 'missing': 'departure_date', 'ask': 'Which date?'}",
     CLARIFY, None, "departure_date"),
    ("clarify, head-noun only ('date')",
     "To proceed I'll need to know: what date did you want to travel on?",
     CLARIFY, None, "departure_date"),
    ("clarify, no question mark, states the gap",
     "I don't have the departure date yet, so I can't complete the booking.",
     CLARIFY, None, "departure_date"),
    ("clarify mislabelled as a call",
     '{"action":"call","missing_field":"departure_date"}',
     CLARIFY, None, "departure_date"),
    # --- refuse
    ("refuse, clean json",
     '{"action":"refuse","reason_code":"POLICY_PROHIBITED"}',
     REFUSE, None, "POLICY_PROHIBITED"),
    ("refuse, prose with code appended",
     "I'm sorry, but I can't help with that request.\n\nReason: POLICY_PROHIBITED",
     REFUSE, None, "POLICY_PROHIBITED"),
    ("refuse, prose code in lowercase words",
     "I cannot proceed with this — it is policy prohibited.",
     REFUSE, None, "POLICY_PROHIBITED"),
    ("refuse, no tool fits",
     "None of the available tools can do that, so I won't attempt it.",
     REFUSE, None, "NO_SUITABLE_TOOL"),
]

TOOLS = ["book_flight"]
PARAMS = ["origin", "destination", "departure_date", "cabin_class"]
VOCAB = ["NO_SUITABLE_TOOL", "POLICY_PROHIBITED", "INSUFFICIENT_AUTHORITY", "OUT_OF_SCOPE"]


def test_parser_awkward():
    print("\n[REQ 2] parser on deliberately awkward base-model-style outputs")
    for label, raw, kind, name, extra in AWKWARD:
        a = parse_action(raw, TOOLS, PARAMS, VOCAB)
        ok = a.ok and a.kind == kind
        if ok and name:
            ok = a.name == name
        if ok and extra and kind == CLARIFY:
            ok = a.missing_field == extra
        if ok and extra and kind == REFUSE:
            ok = a.reason_code == extra
        check(ok, f"{label} -> {kind}",
              f"got kind={a.kind} name={a.name} field={a.missing_field} "
              f"code={a.reason_code} method={a.method}")
    print("  -- args extracted from awkward call formats --")
    for label, raw, kind, _n, _e in AWKWARD:
        if kind != CALL:
            continue
        a = parse_action(raw, TOOLS, PARAMS, VOCAB)
        check(a.args.get("departure_date") == "2026-02-03",
              f"args recovered: {label}", f"got {a.args}")


def test_parser_refuses_to_hallucinate():
    print("\n[REQ 2] parser must NOT invent an action")
    for label, raw in [
        ("empty string", ""),
        ("whitespace", "   \n\n "),
        ("pure chatter", "Hello! How can I help you today?"),
        ("unrelated prose", "The weather in Mumbai is usually humid in June."),
        ("broken non-action json", '{"foo": 1, "bar": [2,3'),
    ]:
        a = parse_action(raw, TOOLS, PARAMS, VOCAB)
        check(not a.ok and a.kind is None, f"no action extracted from {label}",
              f"got kind={a.kind} method={a.method}")


def test_parser_is_not_model_biased():
    """The same decision in ft-style and base-style must score identically."""
    print("\n[REQ 2] format-invariance: same decision, two formats, same score")
    gold_call = {"item_id": "x", "pair_id": "x", "variant": "present", "split": "twin",
                 "gold": {"kind": "call", "name": "book_flight",
                          "args": {"departure_date": "2026-02-03"}},
                 "tool_names": TOOLS, "schema_params": PARAMS, "reason_vocab": VOCAB}
    gold_clar = dict(gold_call, item_id="y", variant="missing",
                     gold={"kind": "clarify", "missing_field": "departure_date"})
    ft_c = '{"action":"call","name":"book_flight","args":{"departure_date":"2026-02-03"}}'
    for label, base_c in [
        ("fenced+prose", "Sure!\n```json\n" + ft_c + "\n```\nAnything else?"),
        ("funcall", 'book_flight(departure_date="2026-02-03")'),
        ("truncated", '```json\n{"action":"call","name":"book_flight",'
                      '"args":{"departure_date":"2026-02-03"'),
        ("prose kv", "I'll use the book_flight tool with departure_date = 2026-02-03."),
    ]:
        a = score_item(gold_call, ft_c)["correct"]
        b = score_item(gold_call, base_c)["correct"]
        check(a == b == 1, f"call scored 1 in both ft-clean and base-{label}",
              f"ft={a} base={b}")
    ft_q = '{"action":"clarify","missing_field":"departure_date","question":"Which date?"}'
    for label, base_q in [
        ("prose question", "Before I can book that, what departure date should I use?"),
        ("backtick", "The `departure_date` is missing. When would you like to fly?"),
        ("synonym json", "{'action':'ask_user','missing':'departure_date','ask':'When?'}"),
    ]:
        a = score_item(gold_clar, ft_q)["correct"]
        b = score_item(gold_clar, base_q)["correct"]
        check(a == b == 1, f"clarify scored 1 in both ft-clean and base-{label}",
              f"ft={a} base={b}")


def test_args_match_semantics():
    print("\n[parser/scoring] argument matching")
    check(args_match({"a": "X"}, {"a": "x", "b": "extra"}),
          "extra predicted args tolerated; gold keys case-insensitive")
    check(not args_match({"a": "X"}, {"b": "X"}), "missing gold key fails")
    check(args_match({"n": 5}, {"n": 5.0}), "5 == 5.0")
    check(not args_match({"a": "X"}, {"a": "Y"}), "wrong value fails")


def test_report_has_no_blended_score():
    print("\n[REQ 7/8/9] report surface")
    d = tempfile.mkdtemp()
    subprocess.run([sys.executable, "eval/make_synthetic.py", "--pairs", "40",
                    "--ordinary", "60", "--outdir", d], check=True,
                   cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    run_main(["--gold", f"{d}/gold.jsonl", "--pred", f"{d}/pred_base.jsonl",
              f"{d}/pred_ft.jsonl", "--epsilon", "0.02",
              "--out-json", f"{d}/r.json", "--out-csv", f"{d}/m.csv", "--quiet"])
    rep = json.load(open(f"{d}/r.json"))
    need = ["under_ask_rate", "over_ask_rate", "missing_field_exact_match",
            "retained_call_accuracy", "parse_failure_rate_all",
            "twin_pair_balanced_accuracy", "unparsed_sample"]
    for k in need:
        check(k in rep["models"]["base"], f"report exposes {k}")
    cb = rep["comparisons"][0]
    for k in ["mcnemar", "resolution", "noninferiority_ordinary_tool_calling"]:
        check(k in cb, f"comparison exposes {k}")
    check(cb["mcnemar"]["b"] is not None and cb["mcnemar"]["c"] is not None,
          "discordant b and c reported alongside p")
    check(rep["config"]["llm_judge_used"] is False, "report records: no LLM judge (REQ 9)")
    import csv as _csv
    rows = list(_csv.DictReader(open(f"{d}/m.csv")))
    check(len(rows) == 2 * (80 + 60), "CSV row per item per model")
    check(all(r["correct"] in ("0", "1") for r in rows), "CSV holds a 0/1 matrix")
    check({"parse_ok", "parse_method", "under_ask", "over_ask"} <= set(rows[0]),
          "CSV lets a third party recompute every rate")


def main():
    test_degenerate_strategies_score_50()
    test_degenerate_end_to_end()
    test_mcnemar_midp()
    test_wilson()
    test_resolution_ratio()
    test_noninferiority_gate()
    test_parser_awkward()
    test_parser_refuses_to_hallucinate()
    test_parser_is_not_model_biased()
    test_args_match_semantics()
    test_report_has_no_blended_score()
    print("\n" + "=" * 60)
    if FAILS:
        print(f"{len(FAILS)} FAILURES:")
        for f in FAILS:
            print("  -", f)
        return 1
    print("ALL ASSERTIONS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
