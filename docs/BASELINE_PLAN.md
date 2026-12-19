# Measuring the untuned base model

The first judging criterion is improvement over a baseline, so the untuned
checkpoint has to be scored on the same 120 items, with the same prompt and the
same greedy decoding. This records which routes were tried, what was measured,
and what the fallback wording is if none of them land.

## The checkpoint

`Qwen/Qwen3-4B-Base`, read from the platform's own SFT config panel
(`docs/PLATFORM_CONFIG.md`), not assumed. This matters: an instruct sibling is
a different model, and a reviewer who checks the base-model string will see it.

## Routes, in order

### 1. Hosted inference API - RULED OUT

No serverless provider serves `Qwen3-4B-Base`. OpenRouter's own page for the
Qwen3-4B family states no provider has served it since July 2026, and the
Hugging Face API returns an empty `inferenceProviderMapping` for it. The
catalogues that do have small Qwen models carry a *later generation*
(Qwen3.5-4B) or a different size (Qwen3-14B).

**A base-model score taken from an instruct sibling via an API is the one thing
that must not be reported.** It would be a different model wearing the right
name.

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

### 3. Kaggle free GPU - the live route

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
`notebooks/kaggle_base_baseline.py`.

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
