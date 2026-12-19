# Release checklist

Written early, to be executed late. By the time this runs, judgement is the
scarce resource, so there are no decisions in it — only steps. If a step fails,
do what the FAILS line says and move on. Do not improvise at 23:00.

Deadline: **19 Dec 2026, 23:59 IST.**

---

## The one decision, made once, at 22:15

Look at exactly one thing: **are the weights visible in the Hugging Face web
file list?**

- **Yes** → continue with the tuned model.
- **No** → ship what exists: the dataset, the frozen eval set, the harness, the
  baseline floor, and an honest note that the fine-tune did not finish inside
  the window. That is a complete, eligible entry. It is not the entry anyone
  wanted, and it beats an incomplete upload by an unbounded margin.

After 22:15 this document is the only input. Nothing below is a judgement call.

---

## Working backwards from 23:59

| by | step | if it fails |
|---|---|---|
| 22:15 | decision above | ship the fallback |
| 22:30 | paste final numbers into model card + dataset card, proofread once | ship with the numbers that exist and mark the rest "not measured" |
| 22:52 | `git push`, README links live | push to a fresh repo under a new name |
| 23:10 | HF repo → public, card renders | ship Kaggle + GitHub only, say so in the post |
| 23:22 | Kaggle model → public, handle renders | ship HF + GitHub only, say so in the post |
| 23:35 | open all three links in a **private window** | drop any link that 404s |
| 23:45 | LinkedIn post, links pasted in | post with whichever links resolve |
| 23:59 | submission form in | — |

**Kaggle goes second-to-last on purpose.** It is the flakier of the two, and a
flaky step must never be the last thing standing between the work and the
deadline.

---

## Before any of that: upload early, flip late

Private → public is instant. Uploading is not. So the weights go up **private**
as soon as they exist, hours before they are needed, and the 22:15 step is a
visibility switch rather than a transfer.

Measure the upstream link before trusting any of this. A merged fp16 Qwen3-4B
is roughly 8 GB; on a thin connection that is hours, twice over. **If upstream
is slow, publish the LoRA adapter alone** — tens to a few hundred MB, minutes
not hours. That is still open weights and it is normal practice. Say in the
card that the adapter is the release and the merge script is included.

---

## Things that cannot be undone

Each of these is cheap to prevent now and impossible to fix at 23:50.

- **Repo and handle names.** Fixed, written down once, copied from
  `docs/MODEL_CARD.md`, never retyped: `Anannya31/toolgate-4b-lora`,
  `Anannya31/toolgate-sufficiency`, `ananyamane/toolgate-4b/transformers/lora`,
  `KingKai31/toolgate-4b`. The Kaggle handle has four parts; a two-part handle
  is rejected and the slug cannot be renamed afterwards.
- **A public repo while weights are still uploading.** Flip only after the
  files appear in the web file list — not after the upload tool says it is
  done.
- **Secrets in git history.** Deleting the file later does not remove it.
  Before the first push: `git log -p | grep -iE "api[_-]?key|token|sk-|hf_"`.
- **A LinkedIn post with a dead link.** Editing suppresses reach and the first
  readers already saw the 404. Post last, after every link has been opened in a
  private window where no session is signed in. A private repo looks fine to
  its owner and 404s for everyone else — this is the single most common way a
  night like this ends badly.
- **A number that cannot be traced.** Any figure in the card either comes from
  `results/.../per_item.csv` or does not go in. No figures from memory, none
  carried over from another paper.

---

## What must be true for the entry to count at all

Not quality bars — eligibility. Missing any one of these means there is no
submission, however good the rest is.

- Open weights **public on both Hugging Face and Kaggle**. One is not a
  submission.
- A model card attached to the weights.
- A dataset of at least 1,000 rows in the release.
- LoRA SFT only. No DPO anywhere, not even mentioned as an experiment.
- A public GitHub repo.
- The LinkedIn post, with links that resolve for a logged-out stranger.
- At least one genuine, evidenced use of the platform's tools.

And the one that has no tier below it: **honesty**. A cherry-picked or
unverifiable number, if caught, takes every other number in the entry down with
it. Against a large field, the rigorous-and-modest entry outranks the
unverifiable-and-shiny one more often than people expect.

---

## What to cut, in order, if time runs short

1. A second training iteration. One run.
2. Merged fp16 weights — ship the adapter and a merge script.
3. Any further dataset work.
4. Eval set from 120 items down to 100. Report the wider intervals honestly.
   Do not go below 100.
5. Per-class breakdowns and plots.
6. Prose polish. Two honest sentences and working links beat an essay.

Never cut: the baseline comparison, the parse-failure gap, the over-ask rate,
or the limitations section. Those are what make the rest believable.
