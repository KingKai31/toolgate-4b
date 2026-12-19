# LinkedIn post — ready to paste

Links are live and verified. Numbers are the measured ones. Nothing here needs
filling in.

---

"Send 1,200 to my landlord for the rent."

There is no account number in that sentence. A small tool-calling model will
often produce one anyway — a perfectly formed call, valid against the schema,
with an account number it invented.

I spent the last stretch on that specific failure. The part that surprised me
is not that models do it. It's that nothing in the stack is looking for it.
Every shipping guardrail model classifies *harm*. None classify *sufficiency*.
A transfer carrying a hallucinated account number isn't toxic, isn't illegal,
isn't unsafe under any published taxonomy. It's just wrong, in the one way that
moves money. And the failure is silent by construction, because the output
looks exactly like success.

So: a LoRA adapter on Qwen3.5-4B that answers with one of four actions — call,
clarify, refuse, or a plain reply that ends the turn — where `clarify` has to
name the exact parameter from the tool's JSON schema:

    {"missing_field": "clinic_branch", "question": "Which branch should I book that at?"}

Not "I need more information." The literal schema key, so an agent loop can
route it to one form field without parsing English.

That detail is also the methodological point, and the reason I built it this
way. Clarification quality is normally scored by asking a judge model whether
the question was a good one — expensive, and it drifts between runs. Requiring
the schema key turns scoring into string equality. No judge. Anyone can
recompute every number from the per-item CSV.

**Three things I'd want a sceptical reader to know, so I'll say them myself.**

**This isn't new.** Abstention in tool use is published work, with open data
and open fine-tunes at this exact parameter scale. What's mine is narrower: the
judge-free slot-level metric, and evaluating on twin pairs — two requests
identical except that one has a required value withheld, over tools sharing no
name, no parameter and no domain with anything in training. A build-failing
check enforces that disjointness.

**I measured the floor before training anything.** A deterministic rule-based
policy with no learned parameters scores 44.44 on the headline metric. Always
calling and always asking both score exactly 50.00 on the kind-only variant —
which is the property that tells you the metric is wired up correctly rather
than measuring something else. If a fine-tune can't beat a regex, that's worth
knowing before a reader works it out.

**And the honest result: I did not finish the measurement I set out to make.**
The platform's own held-out win rate puts the adapter at 53 against a base of
47 — a six-point margin, close to a coin flip, and consistent with the
single-digit gain I pre-registered before training. But the base-versus-tuned
comparison on my own frozen 120-item set didn't run inside the deadline. The
model card says that outright rather than implying otherwise, and no claim of
improvement over the untuned model appears anywhere in the repo, because I
never measured one.

The thing I'd still point at is the dataset. Across 194 clarify rows there are
141 distinct `missing_field` targets, 112 appearing exactly once, the most
common at 5%. That matters more than it sounds: if a few fields dominated, a
model could score well by learning *which field to name* rather than *that
something is absent* — a shortcut that looks like competence and generalises to
nothing. At that spread there's no shortcut available.

One more thing worth saying out loud. While building the grader I tried a
strict variant and a permissive one on the same fixed model outputs. The strict
grader put the two models 87.9 points apart. The permissive one put them 15.4
apart. Same outputs; the difference was entirely in what the grader was willing
to read. That's why parse-failure rate is printed on every comparison in this
repo, and why a gap above two points means the headline isn't trustworthy.

Open weights, the dataset, the frozen eval set, the harness and the baselines:

Model: https://huggingface.co/Anannya31/adaption_tool_use_action_decisions
Dataset: https://huggingface.co/datasets/Anannya31/adaption-tool-use-action-decisions

Built on Adaption's Invent a Dataset, AutoScientist and Visualize.

If you've measured over-asking on your own agent stack, I'd like to compare
notes. It's the number almost nobody publishes.

---

## Before posting

- Add the Kaggle and GitHub links once they exist, or leave them out — a post
  with a dead link can't be taken back, and editing suppresses reach.
- Open every link in a private window first. A repo looks fine to its owner and
  404s for everyone else.
