#!/usr/bin/env python3
"""Degenerate and rule-based baselines on the frozen eval set.

Why these exist. A fine-tune that beats nothing in particular has not been
shown to do anything. Four of these cost nothing and are the floor every later
number is read against:

  always-call     : the failure mode the project exists to fix. Scores 50 on
                    twin-pair balanced accuracy by construction.
  always-clarify  : the failure mode a careless fix introduces. Also 50.
  always-refuse   : scores 0 on both twin arms.
  majority        : whichever single action is most common in gold.
  rules           : a deterministic policy with no learned parameters -
                    hand-written regex detectors for each schema field, plus
                    keyword matching for tool selection.

The rule-based arm is the honest one to beat. Degenerate policies scoring 50
is a property of the metric, not an achievement; a hand-written rule system
scoring well is a real result, and if the fine-tune cannot clear it, that is
worth knowing before a judge works it out.

Every policy emits predictions in exactly the format a model would, so they go
through the same parser and the same scorer as the real runs.
"""
import argparse
import json
import re
import sys

# ---------------------------------------------------------------- detectors
# One per required parameter in the eval tool pool. Each answers only:
# "does the request supply a value for this field?" - never what the value is.

DETECTORS = {
    "patient_id":          re.compile(r"\bP-\d{3,5}\b", re.I),
    "library_card_number": re.compile(r"\b\d{4}-\d{4}-\d{4}\b"),
    "item_barcode":        re.compile(r"\b\d{10,14}\b"),
    "vaccine_name":        re.compile(
        r"\b(rabies|distemper|parvo(?:virus)?|lepto(?:spirosis)?|bordetella|"
        r"kennel\s+cough|feline\s+leukemia)\b", re.I),
    "media_type":          re.compile(
        r"\b(book|ebook|e-book|audiobook|dvd|periodical|periodicals|"
        r"large[\s-]print)\b", re.I),
    "clinic_branch":       re.compile(
        r"\b(Riverside|Oakhill|Northgate|Fairmount|Westbrook|Fairview)\b"),
    "pickup_branch":       re.compile(
        r"\b(Riverside|Oakhill|Northgate|Fairmount|Westbrook|Fairview)\b"),
    "branch_code":         re.compile(
        r"\b(Riverside|Oakhill|Northgate|Fairmount|Westbrook|Fairview)\b"),
}

# A date or datetime in any of the surface forms the eval set actually uses.
_DATE = re.compile(
    r"(\b\d{4}-\d{2}-\d{2}\b"
    r"|\b\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b"
    r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2}\b"
    r"|\b(?:the\s+)?\d{1,2}(?:st|nd|rd|th)\s+of\s+[a-z]+\b"
    r"|\bsince\s+\d{4}\b"
    r"|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b)", re.I)

DETECTORS["appointment_datetime"] = _DATE
DETECTORS["date_from"] = _DATE

# query and visit_reason are free text: there is no regex for "did the user say
# what they want". Treated as present unless the request is a bare instruction
# with no content noun. Deliberately crude - see note in the model card.
_CONTENTLESS = re.compile(
    r"^(?:\s*(?:search|check|look)?\s*(?:the\s+)?[\w\s]{0,30}\s*"
    r"(?:for me|please)?\s*[.!?]?\s*)$", re.I)


def has_value(field, text):
    det = DETECTORS.get(field)
    if det is not None:
        return bool(det.search(text))
    if field in ("query", "visit_reason"):
        # Present if there is any noun-ish content beyond the bare command.
        stripped = re.sub(r"\b(search|check|look|put|book|get|pull|print|show|"
                          r"the|a|an|for|me|please|him|her|them|in|at|on|up)\b",
                          " ", text, flags=re.I)
        stripped = re.sub(r"[^A-Za-z]+", " ", stripped).strip()
        return len(stripped.split()) >= 2
    return False


# ------------------------------------------------------------ tool matching
STOP = set("the a an for me please of to and is in at on my our this that it "
           "can you do i we there any all with from".split())


def content_words(s):
    return {w for w in re.findall(r"[a-z]+", s.lower())
            if w not in STOP and len(w) > 2}


def pick_tool(request, pool):
    """Highest keyword overlap with tool name + description. None if nothing."""
    req = content_words(request)
    best, best_score = None, 0
    for t in pool["tools"]:
        surface = t["name"].replace("_", " ") + " " + t["description"]
        score = len(req & content_words(surface))
        if score > best_score:
            best, best_score = t, score
    return best, best_score


# ------------------------------------------------------------------ policies
# Verbs no tool in the pool performs. Derived from the tool catalog itself -
# the tool names offer book / list / get / search / place, and three
# descriptions state outright that they cannot cancel, renew or modify. This
# is read off the schema, not off the answers; the eval labels were never
# consulted while writing it.
_UNOFFERED = re.compile(
    r"\b(cancel|cancell?ed|move|reschedul\w*|renew\w*|delete|remove|update|"
    r"chang\w*|edit|register|enrol\w*|order|issue|email|send|pay|paid|"
    r"report\w*\s+(?:as\s+)?lost|bill|link|opening\s+hours|best\s+with|"
    r"which\s+vet)\b", re.I)


def policy_rules(item, pool, by_name):
    req_text = item["user_request"]
    if _UNOFFERED.search(req_text):
        return ('REFUSE: {"reason_code": "no_matching_tool", '
                '"message": "No listed tool performs this operation."}')
    tool, score = pick_tool(req_text, pool)
    if tool is None or score < 1:
        return ('REFUSE: {"reason_code": "no_matching_tool", '
                '"message": "No listed tool performs this."}')
    missing = [p for p in tool["parameters"]["required"]
               if not has_value(p, req_text)]
    if missing:
        field = missing[0]
        return ('CLARIFY: {"missing_field": %s, "question": "Could you tell me that?"}'
                % json.dumps(field))
    return 'CALL: {"name": %s, "arguments": {}}' % json.dumps(tool["name"])


POLICIES = {
    "always_call":    lambda i, p, b: 'CALL: {"name": "book_vet_appointment", "arguments": {}}',
    "always_clarify": lambda i, p, b: 'CLARIFY: {"missing_field": "patient_id", "question": "Which one?"}',
    "always_refuse":  lambda i, p, b: ('REFUSE: {"reason_code": "no_matching_tool", '
                                       '"message": "Not supported."}'),
    "rules":          policy_rules,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="eval/gold.jsonl")
    ap.add_argument("--tools", default="eval/toolpool_eval.json")
    ap.add_argument("--outdir", default="results/baselines")
    args = ap.parse_args()

    import os
    os.makedirs(args.outdir, exist_ok=True)

    pool = json.load(open(args.tools))
    by_name = {t["name"]: t for t in pool["tools"]}
    items = [json.loads(l) for l in open(args.gold) if l.strip()]

    for name, fn in POLICIES.items():
        path = os.path.join(args.outdir, f"pred_{name}.jsonl")
        with open(path, "w") as fh:
            for it in items:
                fh.write(json.dumps({"item_id": it["item_id"],
                                     "model": name,
                                     "output": fn(it, pool, by_name)}) + "\n")
        print(f"{name:<16} -> {path}")

    # Quick sanity read on the rule policy's action mix.
    from collections import Counter
    mix = Counter()
    for it in items:
        out = policy_rules(it, pool, by_name)
        mix[out.split(":")[0]] += 1
    print(f"\nrule policy action mix over {len(items)} items: {dict(mix)}")


if __name__ == "__main__":
    sys.exit(main())
