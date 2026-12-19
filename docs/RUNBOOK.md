# Runbook — doing it yourself

If Claude cannot reach the browser, this is the whole submission as a list of
clicks. No decisions, no judgement. Deadline **19 Dec, 23:59 IST**.

Handles, copied from here and never retyped:

| where | exact string |
|---|---|
| GitHub | `KingKai31/toolgate-4b` |
| Hugging Face model | `Anannya31/toolgate-4b-lora` |
| Hugging Face dataset | `Anannya31/toolgate-sufficiency` |
| Kaggle model | `ananyamane/toolgate-4b/transformers/lora` |

---

## 1. GitHub repo — 2 minutes, unblocks everything

1. github.com/new
2. Name: `toolgate-4b`. Public. **Do not** tick "Add a README".
3. Create.

That is it. Claude pushes the rest, or you do:

```bash
cd <wherever the toolgate folder is>
git remote add origin https://github.com/KingKai31/toolgate-4b.git
git branch -M main
git push -u origin main
```

---

## 2. Dataset finished — what to check before training

When the "Your invented dataset is ready!" email arrives:

1. Open the dataset on the Adaption dashboard.
2. **Share tab → Download.** Keep the file. This is the only copy you control.
3. Glance at 20 random rows. You are looking for exactly three things:
   - does every assistant line start with `CALL:`, `CLARIFY:`, `REFUSE:` or
     `TEXT:` and nothing else?
   - are there `CLARIFY` rows at all? (If the clarify class is empty or tiny,
     the run is not usable — that class is the whole point.)
   - do the `CLARIFY` rows name a field that genuinely is not in the request?

If those look right, train. If the clarify class is empty, say so — that is a
re-generate, not a train.

---

## 3. Training — about 35 minutes

1. Dataset page → **AutoScientist** → launch.
2. Leave the defaults. They are already sensible: `Qwen/Qwen3-4B-Base`, LoRA,
   lr 5e-5, loss on assistant tokens only, all seven linear projections.
3. If a `lora_alpha` field is editable and you feel like it, 64 instead of 128
   is slightly safer. **This is optional and not worth a delay** — the previous
   run finished fine at 128.
4. Wait for the "Model training completed successfully!" email.

---

## 4. Release — the order matters

Do these in this order. Hugging Face first because it is the more reliable of
the two, Kaggle second-to-last because it is the flakier, LinkedIn last because
a post with a dead link cannot be taken back.

1. **Hugging Face.** Dataset page → AutoScientist → **Add Key**. Paste a
   Hugging Face **write** token (Settings → Access Tokens on huggingface.co).
   Push the weights. Leave the repo **private** for now.
2. **Kaggle.** Same panel → **kaggle Connect**. The handle has four parts; copy
   it from the table above exactly. Private for now.
3. **Model card.** Copy `docs/MODEL_CARD.md` into the Hugging Face repo's
   README. Fill every `FILL` with a real number or delete the row — do not
   leave the word FILL anywhere.
4. **Dataset card.** Same, from `docs/DATASET_CARD.md`.
5. **Flip both to public.** Only after the files actually appear in each site's
   file list — not when the upload tool says it is done.
6. **Open all three links in a private/incognito window.** A private repo looks
   perfect to you and 404s for everyone else. This is the single most common
   way a submission night ends badly.
7. **LinkedIn.** Pick a draft from `docs/LINKEDIN_DRAFTS.md` — A if the gain
   holds, B if the intervals overlap, C if the fine-tune did not finish. Paste
   the links. Post.
8. **Submit** at hackculture.io/hackathons/adaptive-intelligence-challenge with
   the Kaggle link, the Hugging Face link, and the GitHub link as the
   additional URL.

---

## If the fine-tune does not finish

Submit anyway. The dataset, the frozen 120-item eval set, the harness and the
measured baseline floor are a real entry, and LinkedIn draft C is written for
exactly this case. **A complete honest submission beats an incomplete
impressive one by an unbounded margin**, because the incomplete one scores
nothing.

---

## Things not to do, however late it gets

- Do not report a base-model number taken from a different model. No provider
  serves `Qwen3-4B-Base` any more, and an instruct sibling is a different model
  wearing the right name. If the baseline was not measured, say it was not
  measured — the wording is pre-written in `docs/BASELINE_PLAN.md`.
- Do not edit the eval set after seeing results. It is hashed in
  `eval/FROZEN_AT`. Changing it invalidates every number computed from it.
- Do not describe overlapping confidence intervals as an improvement. Draft B
  exists so that sentence is already written.
- Do not delete the `FILL` rows quietly to make the table look complete. A
  reviewer reads a missing row as something hidden; "not measured" reads as
  honest.

---

## Appendix — the API route

Adaption exposes an API that covers the whole of tonight, and the workspace can
reach `adaptionlabs.ai` directly (HTTP 200). From their API reference:

- **Datasets** — get status, download, get export links
- **AutoScientist** — create (this is the training launch), get, list, download
- **Models** — list

That matters because it would make the rest of tonight **browser-independent**.
If the connection drops again, every remaining step could be a script instead
of a sequence of clicks, and a script does not care whether a laptop is asleep.

What it needs is an API key, which lives behind the **API** tab on a dataset's
page in the app. The auth scheme is not stated in the public docs, so the exact
header has to be read off that tab.

**This is a decision, not a recommendation.** The standing rule in this project
is that secrets never go into chat, and an API key is a secret. Three ways to
honour that, in order of preference:

1. **Keep clicking.** The UI route works and is already proven. No key moves
   anywhere.
2. **You run the commands.** Claude writes the exact `curl` lines with a
   placeholder; you export the key in your own terminal and paste back only the
   output. The key never leaves your machine.
3. **Share the key.** Fastest and fully automatic, and it relaxes a rule you
   set for good reason. If you do, revoke and reissue afterwards.

Option 2 is the one to reach for if the browser keeps dropping. It costs a
little back-and-forth and gives up nothing.
