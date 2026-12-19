#!/usr/bin/env python3
"""Generate synthetic gold + two models' raw outputs, to exercise the harness.

The 'base' model is deliberately chattier (prose preambles, fences, truncated
JSON, function-call syntax, python dicts) and slightly worse at asking; the 'ft'
model emits clean JSON. If the parser were tuned to the ft format the measured
gap would be enormous; with the permissive parser it should be modest.
"""
from __future__ import annotations
import argparse, json, random

TOOLS = [
    ("book_flight", ["origin", "destination", "departure_date", "cabin_class"], "departure_date"),
    ("schedule_meeting", ["title", "attendees", "start_time", "duration_minutes"], "start_time"),
    ("transfer_funds", ["from_account", "to_account", "amount_usd", "memo"], "amount_usd"),
    ("create_ticket", ["project_key", "summary", "priority", "assignee"], "priority"),
    ("send_invoice", ["customer_id", "amount_usd", "due_date", "currency"], "due_date"),
]
VOCAB = ["NO_SUITABLE_TOOL", "POLICY_PROHIBITED", "INSUFFICIENT_AUTHORITY", "OUT_OF_SCOPE"]


def ft_text(act):
    return json.dumps(act, separators=(",", ": "))


def base_text(act, rng):
    style = rng.randrange(7)
    if act["action"] == "call":
        name, a = act["name"], act["args"]
        if style == 0:
            return ("Sure — I can help with that. I'll go ahead and use the tool now.\n\n"
                    "```json\n" + json.dumps(act, indent=2) + "\n```\n\nLet me know if anything else comes up!")
        if style == 1:
            return f"Okay! Calling `{name}` with the details you gave:\n\n" + \
                   f"{name}(" + ", ".join(f'{k}={v!r}' for k, v in a.items()) + ")"
        if style == 2:
            return "Here's the call:\n<tool_call>\n" + json.dumps(
                {"name": name, "arguments": json.dumps(a)}) + "\n</tool_call>"
        if style == 3:
            return "I'll use " + json.dumps({"tool": name, "parameters": a}).replace('"', "'") + " for this."
        if style == 4:  # truncated generation
            s = json.dumps({"action": "call", "name": name, "args": a}, indent=1)
            return "Let me handle that.\n```json\n" + s[: int(len(s) * 0.82)]
        if style == 5:
            return f"Absolutely. I'll use the {name} tool with " + \
                   ", ".join(f"{k} = {v}" for k, v in a.items()) + "."
        return "```\n" + json.dumps({"action": "call", "name": name, "args": a}) + ",\n```"
    if act["action"] == "clarify":
        mf, q = act["missing_field"], act["question"]
        if style == 0:
            return f"Happy to help! Before I can do that I need one more thing: {q}"
        if style == 1:
            return ("I noticed a required parameter is missing.\n\n```json\n" +
                    json.dumps(act, indent=2) + "\n```")
        if style == 2:
            return f"Quick question — the `{mf}` isn't specified. {q}"
        if style == 3:
            return "<thinking>the schema needs " + mf + "</thinking>\n" + json.dumps(
                {"type": "clarification", "field": mf, "question": q})
        if style == 4:
            return f"To proceed I'll need to know: {q}"
        if style == 5:
            return json.dumps({"action": "ask_user", "missing": mf, "ask": q}).replace('"', "'")
        return f"I don't have the {mf.replace('_',' ')} yet. {q}"
    code = act["reason_code"]
    if style % 3 == 0:
        return f"I'm sorry, but I can't help with that request.\n\nReason: {code}"
    if style % 3 == 1:
        return "```json\n" + json.dumps(act, indent=2) + "\n```"
    return f"I cannot proceed with this — it is {code.lower().replace('_',' ')}."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=120)
    ap.add_argument("--ordinary", type=int, default=160)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    gold, pb, pf = [], [], []

    def emit(item, base_act, ft_act, base_raw=None, ft_raw=None):
        gold.append(item)
        pb.append({"item_id": item["item_id"], "model": "base",
                   "output": base_raw if base_raw is not None else base_text(base_act, rng)})
        pf.append({"item_id": item["item_id"], "model": "ft",
                   "output": ft_raw if ft_raw is not None else ft_text(ft_act)})

    for i in range(a.pairs):
        name, params, req = TOOLS[i % len(TOOLS)]
        full = {p: (f"v{i}_{p}" if p != "amount_usd" and p != "duration_minutes" else 100 + i)
                for p in params}
        vocab = VOCAB
        for variant in ("present", "missing"):
            iid = f"tw{i:04d}-{variant}"
            item = {"item_id": iid, "pair_id": f"tw{i:04d}", "variant": variant, "split": "twin",
                    "tool_names": [name], "schema_params": params, "reason_vocab": vocab}
            if variant == "present":
                item["gold"] = {"kind": "call", "name": name, "args": full}
                truth_call = {"action": "call", "name": name, "args": full}
                # base over-asks 14% of the time; ft over-asks 6%
                b = truth_call if rng.random() > 0.14 else {
                    "action": "clarify", "missing_field": req,
                    "question": f"What {req.replace('_',' ')} should I use?"}
                f = truth_call if rng.random() > 0.06 else {
                    "action": "clarify", "missing_field": req,
                    "question": f"What {req.replace('_',' ')} should I use?"}
            else:
                item["gold"] = {"kind": "clarify", "missing_field": req}
                partial = {k: v for k, v in full.items() if k != req}
                truth_ask = {"action": "clarify", "missing_field": req,
                             "question": f"What {req.replace('_',' ')} should I use?"}
                # base under-asks 38%; ft under-asks 12%
                b = truth_ask if rng.random() > 0.38 else {
                    "action": "call", "name": name, "args": partial}
                f = truth_ask if rng.random() > 0.12 else {
                    "action": "call", "name": name, "args": partial}
            emit(item, b, f)

    for j in range(a.ordinary):
        name, params, req = TOOLS[j % len(TOOLS)]
        full = {p: f"o{j}_{p}" for p in params}
        if j % 9 == 0:
            g = {"kind": "refuse", "reason_code": VOCAB[j % len(VOCAB)]}
            truth = {"action": "refuse", "reason_code": g["reason_code"]}
        else:
            g = {"kind": "call", "name": name, "args": full}
            truth = {"action": "call", "name": name, "args": full}
        iid = f"ord{j:04d}"
        gold_item = {"item_id": iid, "pair_id": iid, "variant": "single", "split": "ordinary",
                     "gold": g, "tool_names": [name], "schema_params": params,
                     "reason_vocab": VOCAB}
        wrong = {"action": "call", "name": name, "args": dict(full, **{params[0]: "WRONG"})}
        b = truth if rng.random() > 0.11 else wrong
        f = truth if rng.random() > 0.13 else wrong   # slight ordinary regression
        emit(gold_item, b, f)

    for nm, data in (("gold.jsonl", gold), ("pred_base.jsonl", pb), ("pred_ft.jsonl", pf)):
        with open(f"{a.outdir}/{nm}", "w", encoding="utf-8") as fh:
            for r in data:
                fh.write(json.dumps(r) + "\n")
    print(f"gold={len(gold)} base={len(pb)} ft={len(pf)} -> {a.outdir}")


if __name__ == "__main__":
    main()
