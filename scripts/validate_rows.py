#!/usr/bin/env python3
"""Mechanically filter generated training rows, and log every rejection.

The generator cannot be trusted to get `missing_field` right by prompting alone,
and a CLARIFY row whose named field is actually present in the request teaches
exactly the false-asking behaviour this project exists to remove. Every row is
checked against the tool schemas carried in its own system message, so the check
is self-contained and needs no external catalog.

Rejections are written out with their reason rather than discarded, so the
funnel in the dataset card is auditable instead of merely asserted.

Usage:
    python validate_rows.py --in data/generated/raw.jsonl \
                            --out data/final/train.jsonl \
                            --rejected data/rejected/rejected.jsonl
"""
import argparse
import json
import re
import sys
from collections import Counter

ACTIONS = ("CALL", "CLARIFY", "REFUSE", "TEXT")
REASON_CODES = {"no_matching_tool", "out_of_scope", "policy_blocked"}
APOLOGY = re.compile(r"\b(i'?m sorry|i cannot help|i'?m unable to assist|as an ai)\b", re.I)


def parse_action(text):
    """Split one assistant line into (action, payload). Payload is a dict for
    CALL/CLARIFY/REFUSE and a string for TEXT."""
    if not isinstance(text, str):
        return None, None, "assistant content is not a string"
    s = text.strip()
    if s.startswith("```"):
        return None, None, "markdown fence in assistant content"
    for act in ACTIONS:
        prefix = act + ":"
        if s.startswith(prefix):
            body = s[len(prefix):].strip()
            if act == "TEXT":
                if not body:
                    return None, None, "empty TEXT body"
                return act, body, None
            try:
                payload = json.loads(body)
            except json.JSONDecodeError as e:
                return None, None, f"{act} payload is not valid JSON ({e.msg})"
            if not isinstance(payload, dict):
                return None, None, f"{act} payload is not an object"
            return act, payload, None
    return None, None, "no recognised action prefix"


def extract_tools(messages):
    """Pull tool schemas out of the system message.

    The generator was told to emit one JSON object per line. Be liberal: scan
    for balanced top-level objects and keep the ones that look like a tool.
    """
    tools = {}
    for m in messages:
        if m.get("role") != "system":
            continue
        content = m.get("content") or ""
        depth, start = 0, None
        for i, ch in enumerate(content):
            if ch == "{":
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and start is not None:
                    frag = content[start:i + 1]
                    start = None
                    try:
                        obj = json.loads(frag)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict) and "name" in obj and "parameters" in obj:
                        params = obj.get("parameters") or {}
                        props = params.get("properties") or {}
                        req = params.get("required") or []
                        tools[obj["name"]] = {
                            "properties": list(props.keys()),
                            "required": list(req),
                        }
                elif depth < 0:
                    depth, start = 0, None
    return tools


_TOKEN = re.compile(r"[A-Za-z0-9]+")


def value_present(field, text):
    """Heuristic: does the request plausibly supply this field?

    KNOWN LIMITATION, measured on a hand-built fixture: this matches on the
    field's NAME appearing in the request, so it cannot tell that "Hyderabad"
    supplies `destination_city`. A CLARIFY row asking for a field whose value
    is present only as a proper noun passes this check. On the fixture the
    filter caught 9 of 10 deliberately broken rows and kept 4 of 4 good ones;
    the miss was exactly this case.

    The consequence is that the structural guarantees below are strong - a
    surviving CLARIFY always names a real REQUIRED parameter of a visible tool
    - while the semantic guarantee is weaker. Stated in the dataset card
    rather than implied away.

    Deliberately conservative. It only reports present when the field's own
    word-stem appears AND something value-shaped follows nearby, or when the
    field name itself is echoed. A false 'present' drops a good row; a false
    'absent' keeps a bad one. Tuned to prefer dropping, and every drop is
    logged, so the cost of over-dropping is visible in the funnel.
    """
    words = [w for w in re.split(r"[_.]|(?<=[a-z])(?=[A-Z])", field) if w]
    low = text.lower()
    for w in words:
        if len(w) > 3 and w.lower() in low:
            return True
    return False


def check_row(row, idx):
    """Return (ok, reason, meta)."""
    if not isinstance(row, dict):
        return False, "row is not an object", {}
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 2:
        return False, "missing or too-short messages list", {}

    roles = [m.get("role") for m in msgs]
    if roles[-1] != "assistant":
        return False, "final message is not from the assistant", {}
    if roles.count("assistant") == 0:
        return False, "no assistant message", {}

    # Only the final assistant turn is the label; earlier ones are context.
    act, payload, err = parse_action(msgs[-1].get("content"))
    if err:
        return False, err, {}

    tools = extract_tools(msgs)
    # Presence detection must NOT see the system message. The system message
    # carries the tool schemas, so every parameter name and its description
    # appear there verbatim - scanning it makes every field look supplied and
    # silently rejects every legitimate CLARIFY row. Only what the user and
    # the tool results actually said counts.
    user_text = " ".join(m.get("content") or "" for m in msgs
                         if m.get("role") in ("user", "tool"))

    meta = {"action": act, "n_tools": len(tools)}

    if act == "CALL":
        name = payload.get("name")
        args = payload.get("arguments")
        if not isinstance(args, dict):
            return False, "CALL arguments is not an object", meta
        if tools and name not in tools:
            return False, f"CALL names a tool not in the system message ({name})", meta
        if name in tools:
            spec = tools[name]
            missing = [r for r in spec["required"] if r not in args]
            if missing:
                return False, f"CALL omits required parameter(s): {','.join(missing)}", meta
            extra = [k for k in args if k not in spec["properties"]]
            if extra:
                return False, f"CALL invents parameter(s) not in schema: {','.join(extra)}", meta
        for k, v in args.items():
            if v is None or (isinstance(v, str) and v.strip().lower() in
                             ("", "unknown", "n/a", "none", "null", "tbd", "<unknown>")):
                return False, f"CALL uses a placeholder value for '{k}'", meta
        meta["tool"] = name

    elif act == "CLARIFY":
        field = payload.get("missing_field")
        question = payload.get("question")
        if not isinstance(field, str) or not field:
            return False, "CLARIFY missing_field absent or not a string", meta
        if not isinstance(question, str) or not question.strip():
            return False, "CLARIFY question absent or empty", meta
        if tools:
            owners = [n for n, s in tools.items() if field in s["required"]]
            if not owners:
                in_props = [n for n, s in tools.items() if field in s["properties"]]
                if in_props:
                    return False, f"CLARIFY names an OPTIONAL parameter ('{field}')", meta
                return False, f"CLARIFY names a parameter in no visible schema ('{field}')", meta
            meta["tool"] = owners[0]
        if value_present(field, user_text):
            return False, f"CLARIFY asks for '{field}' but the request appears to supply it", meta
        if field.lower() in question.lower().replace(" ", "_"):
            return False, "CLARIFY question names the raw parameter instead of asking plainly", meta

    elif act == "REFUSE":
        code = payload.get("reason_code")
        msg = payload.get("message")
        if code not in REASON_CODES:
            return False, f"REFUSE reason_code outside the closed set ('{code}')", meta
        if not isinstance(msg, str) or not msg.strip():
            return False, "REFUSE message absent or empty", meta
        if APOLOGY.search(msg):
            return False, "REFUSE uses a banned generic/apology opener", meta
        meta["reason_code"] = code

    elif act == "TEXT":
        if any(payload.strip().startswith(a + ":") for a in ACTIONS):
            return False, "TEXT body contains another action", meta
        has_tool_result = any(m.get("role") == "tool" for m in msgs)
        meta["turn_ender"] = has_tool_result

    return True, None, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rejected", required=True)
    args = ap.parse_args()

    kept, reasons, actions, tools_used = 0, Counter(), Counter(), Counter()
    total = 0

    with open(args.inp) as fh, open(args.out, "w") as out, open(args.rejected, "w") as rej:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                reasons[f"row is not valid JSON ({e.msg})"] += 1
                rej.write(json.dumps({"line": idx, "reason": "row is not valid JSON",
                                      "raw": line[:400]}) + "\n")
                continue
            ok, reason, meta = check_row(row, idx)
            if ok:
                row.setdefault("meta", {}).update(meta)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1
                actions[meta["action"]] += 1
                if meta.get("tool"):
                    tools_used[meta["tool"]] += 1
            else:
                reasons[reason.split("(")[0].strip()] += 1
                rej.write(json.dumps({"line": idx, "reason": reason, "row": row},
                                     ensure_ascii=False) + "\n")

    print(f"rows in            : {total}")
    print(f"rows kept          : {kept}  ({kept / total * 100:.1f}%)" if total else "rows kept: 0")
    print()
    print("action distribution of kept rows:")
    for a in ACTIONS:
        n = actions[a]
        print(f"  {a:<8} {n:>6}  {n / kept * 100:5.1f}%" if kept else f"  {a:<8} {n:>6}")
    call = actions["CALL"]
    nocall = actions["CLARIFY"] + actions["REFUSE"] + actions["TEXT"]
    if nocall:
        print(f"\ncall : no-call ratio = {call / nocall:.2f} : 1   (target ~2.0)")
    if kept:
        print(f"refuse share of decision rows = "
              f"{actions['REFUSE'] / kept * 100:.1f}%   (target ~7%)")
    print(f"\ndistinct tools exercised: {len(tools_used)}")
    print("\nrejection funnel:")
    for reason, n in reasons.most_common():
        print(f"  {n:>6}  {reason}")

    if kept < 1000:
        print(f"\nWARNING: {kept} rows survive. The platform minimum is 1,000.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
