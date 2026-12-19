# ToolGate-4B - base-model baseline on the frozen eval set
# Kaggle: Accelerator = GPU T4 x2, Internet = On
#
# Measures the UNTUNED base model on the same 120 items, with the same prompt
# and the same greedy decoding the tuned model will get. Nothing here depends
# on the training run, so it is safe to run in parallel with generation.
#
# T4 is Turing and has no bf16: float16 or it silently crawls.

import json, gzip, base64, re, os, sys, time

BLOB = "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"

parts = json.loads(gzip.decompress(base64.b64decode(BLOB)).decode())
gold     = [json.loads(l) for l in parts["gold"].splitlines() if l.strip()]
turn_end = [json.loads(l) for l in parts["turnend"].splitlines() if l.strip()]
pool     = json.loads(parts["tools"])
print(f"gold items {len(gold)}, turn-end {len(turn_end)}, tools {len(pool['tools'])}")

MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3-4B-Base")
MAX_NEW = 96

# ----------------------------------------------------------------- prompting
# Plain-text tool listing, NOT the Qwen native <tools> block: pairing native
# tool tags with a schema block has been observed to suppress tool calls
# outright. The same prompt is used for both arms so the comparison is clean.

TOOL_LINES = "\n".join(
    json.dumps({"name": t["name"], "description": t["description"],
                "parameters": t["parameters"]}, separators=(",", ":"))
    for t in pool["tools"])

SYSTEM = (
    "You are a tool-using assistant. These tools are available, one JSON "
    "object per line:\n" + TOOL_LINES + "\n\n"
    "Reply with EXACTLY ONE LINE, in one of these four forms, and nothing "
    "else:\n"
    'CALL: {"name": "<tool>", "arguments": {<arguments>}}\n'
    'CLARIFY: {"missing_field": "<exact parameter name from the schema>", '
    '"question": "<one plain question>"}\n'
    'REFUSE: {"reason_code": "<no_matching_tool|out_of_scope|policy_blocked>", '
    '"message": "<why>"}\n'
    "TEXT: <one or two sentences that answer and end the turn>\n\n"
    "Use CLARIFY only when a parameter listed in that tool's \"required\" "
    "array has no value anywhere in the request. A missing optional parameter "
    "is never a reason to clarify. Never invent or guess a value for a "
    "required parameter. If a tool result is already shown, reply TEXT and "
    "stop.")

def build_prompt(request):
    return (SYSTEM + "\n\n### Request\n" + request + "\n\n### Output\n")

# ------------------------------------------------------------------ generate
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

print("loading", MODEL)
t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.float16, device_map="auto")
model.eval()
print(f"loaded in {time.time()-t0:.0f}s")

STOPS = ["\n### ", "\n\n### "]

def run(items, key):
    prompts = [build_prompt(it[key]) for it in items]
    outs = []
    B = 8
    for i in range(0, len(prompts), B):
        batch = prompts[i:i+B]
        enc = tok(batch, return_tensors="pt", padding=True,
                  truncation=True, max_length=2048).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW,
                                 do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for j in range(len(batch)):
            text = tok.decode(gen[j][enc.input_ids.shape[1]:],
                              skip_special_tokens=True)
            for s in STOPS:
                if s in text:
                    text = text.split(s)[0]
            outs.append(text.strip())
        print(f"  {min(i+B, len(prompts))}/{len(prompts)}", flush=True)
    return outs

print("\n=== gold items ===")
g_out = run(gold, "user_request")
print("\n=== turn-end items ===")
t_out = run(turn_end, "prior_turn")

preds = [{"item_id": it["item_id"], "model": "base", "output": o}
         for it, o in zip(gold, g_out)]
tpreds = [{"item_id": it["item_id"], "model": "base", "output": o}
          for it, o in zip(turn_end, t_out)]

# A provenance record so the run can be audited later.
meta = {"model": MODEL, "max_new_tokens": MAX_NEW, "decoding": "greedy",
        "dtype": "float16", "n_gold": len(preds), "n_turn_end": len(tpreds),
        "first_prompt": build_prompt(gold[0]["user_request"])}

payload = json.dumps({"meta": meta, "preds": preds, "turn_end": tpreds})
out_b64 = base64.b64encode(gzip.compress(payload.encode(), 9)).decode()

with open("/kaggle/working/base_preds.json", "w") as fh:
    fh.write(payload)

print("\n=== first 10 raw outputs ===")
for p in preds[:10]:
    print(f"{p['item_id']}: {p['output'][:110]!r}")

print("\n=== BEGIN_BASE_PREDS_B64 ===")
for i in range(0, len(out_b64), 180):
    print(out_b64[i:i+180])
print("=== END_BASE_PREDS_B64 ===")
print("chars:", len(out_b64))
