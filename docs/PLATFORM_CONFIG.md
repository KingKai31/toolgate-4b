# AutoScientist SFT configuration

Read off the platform's own config panel from a previous completed run on this
account, not assumed. The new run is expected to use the same defaults unless
they are changed at launch.

```json
{
  "original_model_name": "Qwen/Qwen3-4B-Base",
  "training_method": "sft",
  "training_type": "lora",
  "data_format": "chat",
  "hyperparams": {
    "lora": true,
    "lora_r": 64,
    "lora_alpha": 128,
    "lora_dropout": 0,
    "n_evals": 5,
    "learning_rate": 0.00005,
    "lr_scheduler_type": "cosine",
    "scheduler_num_cycles": 0.5,
    "min_lr_ratio": 0.1,
    "warmup_ratio": 0.05,
    "weight_decay": 0.01,
    "max_grad_norm": 1,
    "train_on_inputs": false,
    "base_model_size": "4B",
    "lora_trainable_modules": "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
  }
}
```

## What is already right

Three of the defaults match what the literature recommends for a 4B LoRA SFT,
and none of them needed changing:

- **`learning_rate: 5e-5`** — the recommended value for this scale.
- **`train_on_inputs: false`** — loss on assistant tokens only. Training on
  the prompt tokens as well is a common and costly mistake here.
- **`lora_trainable_modules`** — all seven linear projections, rather than the
  attention-only subset that underfits.

## One default worth questioning

`lora_r: 64` with `lora_alpha: 128` gives an effective update scale of

    lr * alpha / sqrt(r)  =  5e-5 * 128 / 8  =  8e-4

against a commonly cited stability ceiling of about **5e-4** for this family.
The platform default sits roughly 60% above it. Lowering `lora_alpha` to 64
would bring it to 4e-4, under the ceiling, at the same rank.

Whether this matters is **not established here** — the previous run on this
account completed successfully at these settings and reported a 70% gain, so
the defaults plainly do train. The heuristic is a rule of thumb about
instability risk, not a measured property of this platform or this dataset,
and no claim is made that changing it would improve anything.

It is recorded because an unexplained flat or unstable result would otherwise
have no suspect, and because the number should be in the model card either
way.

## Two consequences for evaluation

1. **`data_format: "chat"`.** The tuned model is trained through a chat
   template. `Qwen3-4B-Base` ships without one, so the untuned baseline has to
   be prompted in some other format. That is a format difference between the
   two arms, and a format difference is exactly the kind of confound that
   turns a modest result into an impressive-looking one. The baseline run uses
   a plain instruction format and **logs the fully rendered first prompt** in
   its provenance record, so the difference is visible rather than buried. If
   the two arms end up on different formats, the comparison is reported as
   format-confounded.

2. **`n_evals: 5`.** The platform's own gain figure is computed on its own
   held-out split, not on the frozen 120-item set in this repo. The two numbers
   measure different things and must not be presented as the same number.
