# LinkedIn drafts

Three, written now, while writing is easy. Pick the one the numbers support.
Do not write a fourth at 23:40.

`[LINK]` tokens get filled from `docs/MODEL_CARD.md`. **Post last**, after every
link has been opened in a private window.

---

## A — the gain holds up

> "Send 1,200 to my landlord for the rent."
>
> There is no account number in that sentence. A small tool-calling model will
> often produce one anyway — a perfectly formed call, valid against the schema,
> with an account number it invented.
>
> I spent the last stretch on that one failure, and the thing that surprised me
> is not that models do it. It is that nothing in the stack is looking for it.
> Every shipping guardrail model classifies *harm*. None of them classify
> *sufficiency*. A transfer with a hallucinated account number is not toxic,
> not illegal, not unsafe under any published taxonomy. It is just wrong, in
> the one way that moves money. The failure is silent by construction, because
> the output looks exactly like success.
>
> So: ToolGate-4B, a LoRA on Qwen3-4B that answers with one of four actions —
> call, clarify, refuse, or a plain reply that ends the turn. The load-bearing
> part is that `clarify` has to name the exact parameter from the tool's
> schema:
>
> `{"missing_field": "clinic_branch", "question": "Which branch should I book that at?"}`
>
> Not "I need more information." The literal schema key — so an agent loop can
> route it to one form field without parsing English.
>
> That detail is also the methodological point. Clarification quality is
> usually scored by asking a judge model whether the question was a good one,
> which is expensive and drifts. Requiring the schema key turns it into string
> equality. No judge. Anyone can recompute every number from the per-item CSV.
>
> Three things I would want a sceptical reader to know, so I will say them
> myself.
>
> **This is not new.** Abstention in tool use is published work, with open data
> and open fine-tunes at this exact parameter scale. What is mine is narrower:
> the judge-free slot-level metric, and evaluating on twin pairs — two requests
> identical except that one has a required value withheld, over tools sharing
> no name, no parameter and no domain with anything in training.
>
> **I measured the floor before I trained anything.** A deterministic
> rule-based policy with no learned parameters scores [FLOOR] on the headline
> metric. A model that cannot beat that has not earned its weights. I would
> rather know that than have a reader work it out.
>
> **It costs something.** Teaching a model to hesitate costs it accuracy when
> it should act. That number is in the headline table, not a footnote.
>
> The metric I care about most is not the headline — it is the over-asking
> rate. A model that asks a clarifying question about everything scores
> beautifully on missing-parameter detection and gets uninstalled in a week.
> Reporting one error direction without the other is how this capability gets
> oversold.
>
> One more thing worth saying out loud. While building the grader I tried a
> lenient variant and a strict one on the same fixed model outputs. The strict
> grader put the two models 87.9 points apart. The permissive one put them 15.4
> apart. Same outputs. The difference was entirely in what the grader was
> willing to read. That is why parse-failure rate is printed on every
> comparison in this repo, and why a gap above two points means the headline
> is not trustworthy.
>
> Open weights, the dataset with its full rejection funnel, and a one-command
> reproduction:
>
> Model: [LINK]
> Dataset: [LINK]
> Code and eval: [LINK]
>
> If you have measured over-asking on your own agent stack, I would like to
> compare notes. It is the number almost nobody publishes.

---

## B — the result is flat or the intervals overlap

Same opening three paragraphs as A, through "...looks exactly like success."
Then:

> The honest result: on a 120-item held-out set, [METRIC] moved from [BASE] to
> [TUNED]. The confidence intervals overlap. At this sample size the run does
> not establish an improvement, and I am not going to describe it as one.
>
> What it does establish is the measurement. A deterministic rule-based policy
> scores [FLOOR]. Always-calling and always-asking both score exactly 50 on the
> twin-pair metric, which is the property that tells you the metric is wired
> up correctly. Every number is recomputable from a per-item CSV with a 0/1 row
> per item.
>
> Why I think it came out flat, stated as a hypothesis rather than a finding:
> [DIAGNOSIS]. I did not have the budget tonight to test it. The generation
> config, the frozen eval set and the exact harness are released so that
> experiment is one command for anyone who wants it.
>
> I have read a lot of "+14% accuracy!" claims with n=40 and no interval. I
> would rather publish a flat result with a diagnosed cause and a working
> reproduction than a number I cannot defend. A result that cannot be checked
> is not a result.
>
> [LINKS]

---

## C — the fine-tune did not finish

> [Same opening, through the guardrail paragraph.]
>
> What I am releasing tonight is not the model I set out to release. The
> fine-tune did not finish inside the window. The log is in the repo.
>
> What did get built stands on its own, and honestly it is the part I would
> have wanted anyway:
>
> — A 120-item evaluation set, hand-written one request at a time, built as 45
> twin pairs: two requests identical except that one has a required value
> withheld. The tools share no name, no parameter and no domain with the
> training data, and a build-failing check enforces it.
>
> — A judge-free metric. `clarify` must name the exact schema parameter, so
> scoring is string equality rather than an LLM's opinion.
>
> — The floor, measured: always-calling and always-asking both score exactly
> 50, which is how you know the metric is sound. A deterministic rule-based
> policy with no learned parameters scores [FLOOR]. That is the bar.
>
> — A grader that reports its own failure rate, after I watched a strict
> variant and a permissive one put the same two models 87.9 and 15.4 points
> apart on identical outputs.
>
> A benchmark and a measured floor are a smaller contribution than a working
> model. They are also the part that is still useful to someone else next week.
>
> [LINKS]

---

## Notes

- No "first ever". Close prior art exists and is cited in the repo.
- No figure appears that is not in `results/`. Two commonly quoted base-model
  numbers for this gap are deliberately absent — one could not be relocated at
  its source.
- Keep the account-number example. It is concrete, it is the real failure, and
  it lands with people who have never fine-tuned anything.
