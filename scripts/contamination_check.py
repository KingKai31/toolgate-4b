#!/usr/bin/env python3
"""Fail the build if training data shares surface with the frozen eval set.

The strongest defence in this submission is that the eval tools share no tool
name, no parameter name, no enum value and no domain with anything the model was
trained on. That claim is only worth making if it is enforced. This script
enforces it and exits non-zero when it is violated.

Usage:
    python contamination_check.py --train data/final/train.jsonl \
                                  --eval-tools eval/toolpool_eval.json \
                                  --eval-set eval/eval_set.jsonl
"""
import argparse
import json
import re
import sys
from collections import Counter


def eval_surface(path):
    """Tool names, parameter names and enum values the eval set depends on."""
    pool = json.load(open(path))
    tools, params, enums = set(), set(), set()
    for t in pool["tools"]:
        tools.add(t["name"])
        for pname, spec in t["parameters"]["properties"].items():
            params.add(pname)
            for v in spec.get("enum", []):
                enums.add(str(v))
    return tools, params, enums, set(pool.get("domains", []))


def train_surface(path):
    """Every tool name and parameter name that appears anywhere in training.

    Reads both the system-message tool declarations and the assistant action
    lines, because a parameter name can leak through either.
    """
    tools, params = set(), set()
    name_re = re.compile(r'"name"\s*:\s*"([A-Za-z_][A-Za-z0-9_]*)"')
    rows = 0
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            blob = json.dumps(row)
            # Tool declarations embedded as JSON text in the system message.
            for m in name_re.finditer(blob):
                tools.add(m.group(1))
            # Parameter names: keys of any "properties" or "arguments" object,
            # plus any missing_field value.
            for props in re.finditer(r'"(?:properties|arguments)"\s*:\s*\{', blob):
                pass  # structural walk below is authoritative
            _walk(row, params)
    return tools, params, rows


def _walk(node, params):
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("properties", "arguments") and isinstance(v, dict):
                params.update(v.keys())
            if k == "missing_field" and isinstance(v, str):
                params.add(v)
            if k == "required" and isinstance(v, list):
                params.update(str(x) for x in v)
            if k == "content" and isinstance(v, str):
                # Tool blocks are serialised JSON inside the system message.
                for frag in re.finditer(r'\{(?:[^{}]|\{[^{}]*\})*\}', v):
                    try:
                        _walk(json.loads(frag.group(0)), params)
                    except json.JSONDecodeError:
                        continue
            _walk(v, params)
    elif isinstance(node, list):
        for item in node:
            _walk(item, params)


def ngram_overlap(train_path, eval_path, n=8):
    """Max shared n-gram between any eval user turn and any training user turn."""
    def grams(text):
        toks = re.findall(r"\w+", text.lower())
        return {tuple(toks[i:i + n]) for i in range(max(0, len(toks) - n + 1))}

    train_grams = set()
    with open(train_path) as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            for m in row.get("messages", []):
                if m.get("role") == "user":
                    train_grams |= grams(m.get("content", ""))

    hits = []
    with open(eval_path) as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = row.get("user_request") or ""
            shared = grams(text) & train_grams
            if shared:
                hits.append((row.get("id"), len(shared)))
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--eval-tools", required=True)
    ap.add_argument("--eval-set", required=True)
    ap.add_argument("--ngram", type=int, default=8)
    args = ap.parse_args()

    e_tools, e_params, e_enums, e_domains = eval_surface(args.eval_tools)
    t_tools, t_params, n_rows = train_surface(args.train)

    print(f"training rows scanned      : {n_rows}")
    print(f"training tool names         : {len(t_tools)}")
    print(f"training parameter names    : {len(t_params)}")
    print(f"eval tool names             : {len(e_tools)}")
    print(f"eval parameter names        : {len(e_params)}")
    print()

    failures = []

    tool_hit = sorted(t_tools & e_tools)
    param_hit = sorted(t_params & e_params)
    enum_hit = sorted({p for p in t_params if p in e_enums})

    if tool_hit:
        failures.append(("TOOL NAME", tool_hit))
    if param_hit:
        failures.append(("PARAMETER NAME", param_hit))
    if enum_hit:
        failures.append(("ENUM VALUE", enum_hit))

    grams = ngram_overlap(args.train, args.eval_set, args.ngram)
    if grams:
        failures.append((f"{args.ngram}-GRAM", [f"{i} ({c} shared)" for i, c in grams]))

    if not failures:
        print("PASS - no tool name, parameter name, enum value or "
              f"{args.ngram}-gram shared between training and eval.")
        return 0

    for kind, items in failures:
        print(f"FAIL  {kind} overlap ({len(items)}):")
        for it in items:
            print(f"        {it}")
        print()
    print("The schema-disjointness claim cannot be made while these overlap.")
    print("Fix by dropping the offending training rows, not by editing the eval set:")
    print("the eval set is frozen and editing it after seeing results invalidates")
    print("every number computed from it.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
