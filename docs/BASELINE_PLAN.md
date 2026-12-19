# Measuring the untuned base model

The first judging criterion is improvement over a baseline, so the untuned
checkpoint has to be scored on the same 120 items, with the same prompt and the
same greedy decoding. This records which routes were tried, what was measured,
and what the fallback wording is if none of them land.

## The checkpoint — CHANGED, and it helps

**`Qwen/Qwen3.5-4B`** (4.66B parameters), read off the launch confirmation for
this run, not assumed.

This is NOT what the previous run on this account used. That one trained
`Qwen/Qwen3-4B-Base`; AutoScientist chose a different base this time, and the
whole baseline plan below was written against the old one. Verified live:

```
huggingface.co/api/models/Qwen/Qwen3.5-4B
  gated: False   downloads: 3,509,482   params: 4,659,865,088
  inferenceProviderMapping: NONE
api.deepinfra.com/models/list
  Qwen/Qwen3.5-4B  ->  present, text-generation
```

So Hugging Face still serves no provider for it, but **DeepInfra does**. That
reopens the hosted-API route which was closed for the old checkpoint, and at
this scale the whole evaluation costs cents.

The rule that killed the API route before still holds, and now points the other
way: the baseline must be *this exact checkpoint*. `Qwen3-4B-Base` would now be
the wrong model, just as an instruct sibling would have been before.

## Routes, in order

### 1. Hosted inference API - NOW OPEN

DeepInfra lists `Qwen/Qwen3.5-4B`. 120 items at roughly 1,500 prompt tokens
and 96 completion tokens each is about 180K in and 12K out - cents, not
dollars. Needs a DeepInfra account and an API key.

This was ruled out while the target was `Qwen3-4B-Base`, which nothing serves.
The checkpoint changed; the conclusion changed with it. What has not changed:
**a base score taken from a different model is the one thing that must not be
reported**, whichever direction the substitution runs.

### 2. Workspace CPU - RULED OUT, measured

```
nproc            -> 2
free -g (total)  -> 7 GB
huggingface.co   -> reachable (HTTP 200)
```

The network is fine; the machine is not. fp16 weights are roughly 8 GB against
7 GB of RAM, so the full-precision model does not fit at all. A Q4 GGUF would
fit, but then the base arm is quantised and the tuned arm is not - and an
unequally quantised comparison hands the baseline a handicap, which is exactly
the failure the first criterion exists to catch. Equal quantisation on both
arms would be fair, but converting and running both on two cores is hours of
wall clock that this timeline does not have.

### 3. Kaggle free GPU - still live, now needs the other weights

T4 x2, 30 hours of quota intact, internet on, phone verification already done.
Confirmed working in the browser. Estimated 30 minutes for all 120 items at
`max_new_tokens=96`, batch 8, float16 (T4 is Turing - **no bf16**, or it
silently crawls).

Blocked on one mechanical thing: Kaggle's editor is a cross-origin JupyterLab
iframe, so its contents cannot be set programmatically, and typing a
9,000-character self-contained payload into it froze the renderer twice.

The fix is the GitHub repo. Once it exists the whole notebook is one line:

```
!git clone https://github.com/KingKai31/toolgate-4b && python toolgate-4b/notebooks/kaggle_base_baseline.py
```

The runner is already written and syntax-checked at
`notebooks/kaggle_base_baseline.py`; its `BASE_MODEL` default needs changing
from `Qwen/Qwen3-4B-Base` to `Qwen/Qwen3.5-4B`. At 4.66B params the fp16
weights are about 9.3 GB, which still fits one 16 GB T4.

## Decoding, identical in both arms

```python
do_sample=False            # greedy: seed-free, so the seed question disappears
max_new_tokens=96          # one action line is well under 60 tokens
padding_side="left"
torch_dtype=torch.float16  # T4 has no bf16
stop at "\n### "           # see below
```

The stop string matters. A base checkpoint given a `### Request / ### Output`
prompt will answer, then hallucinate the next turn and answer that too - and
the hallucinated turn gets scored as the model's.

Every prediction file carries a provenance record as its first field: model id,
decoding settings, prompt format, and the fully rendered first prompt.

## The format confound, stated up front

The platform trains with `data_format: "chat"`. `Qwen3-4B-Base` ships without a
chat template, so the base arm has to be prompted some other way - here, a plain
instruction format. **If the two arms end up on different prompt formats, the
comparison is format-confounded and must be reported as such**, because a
format difference is exactly the kind of thing that turns a modest result into
an impressive-looking one. The rendered first prompt is logged for both arms so
the difference is visible rather than buried.

## If no route lands

The claim shrinks rather than inflates. Pre-written so it cannot be fudged at
23:00:

> **Baseline.** A full generation run on the untuned `Qwen/Qwen3-4B-Base` was
> not completed inside the submission window. The comparison reported here is
> against a deterministic rule-based policy and against the degenerate
> always-call, always-ask and always-decline baselines, on the same frozen
> 120-item split, scored by the same script. **No claim is made about
> improvement over the untuned base model; that measurement was not
> performed.** The runner is committed at `notebooks/kaggle_base_baseline.py`
> with fixed greedy decoding and reproduces in under an hour on a single 16 GB
> GPU.

That paragraph survives scrutiny. "Improvement over baseline: see training
loss" does not, and neither does a base number borrowed from a differently
prompted, differently quantised, or differently named model.
