# Chapter 8: Evaluation: Model-Checking the Pipeline

> "Testing can show the presence of bugs, never their absence." — Dijkstra. Lamport's addendum, in spirit: *but a test derived from a specification at least knows what a bug is.*

Volume 1 ended on a claim that this chapter inherits whole: **tests are specifications that run.** Chapters 1–7 wrote contracts — five clauses for the system, then a contract per stage. An evaluation harness is those contracts, executed against reality on a schedule. Without it, every chunk-size change, model upgrade, and prompt tweak is a *rumor of improvement*: someone tried three queries, the answers "looked better," and the config shipped. RAG punishes this brutally, because its components are probabilistic and *non-locally coupled* — shrinking chunks sharpens embeddings (chapter 4) while starving context (chapter 3); raising k feeds the packer (chapter 7) while burying evidence in the middle (chapter 7 again). Effects cancel, reverse, and interact. The only way to know what a change did is to measure what it did.

## 8.1 Decompose before you measure

The cardinal error is evaluating only end to end — "rate the final answers" — which tells you *that* quality moved but never *which stage* moved it. The pipeline has joints; measure at the joints. The industry's standard decomposition (the "RAG triad") is just chapter 1's clauses sorted by stage:

| Question | Stage judged | Spec clause |
|---|---|---|
| **Context recall** — did the needed evidence reach the evidence set `E`? | Retrieval (ch. 3–6) | the enabling condition for everything |
| **Faithfulness** — is every claim in `A` entailed by `E`? | Generation (ch. 7) | S1 |
| **Answer relevance** — does `A` actually address `q`? | Generation | S3's cousin: answered the question asked |

The decomposition has a logical structure, not just a reporting one: **faithfulness conditions on retrieval.** An answer can be perfectly faithful to perfectly irrelevant evidence. So debug in order — retrieval first, generation second — because a generation fix cannot compensate for an evidence set that never contained the answer. (Chapter 9 turns this ordering into a bisection algorithm.)

## 8.2 Retrieval metrics, defined honestly

Retrieval evaluation needs ground truth: queries with labeled relevant chunks (the golden set, §8.3). Given that, for one query with relevant set `R` and returned list `r₁…r_k`:

```
recall@k    = |{r₁…r_k} ∩ R| / |R|          did the evidence make the pool?
precision@k = |{r₁…r_k} ∩ R| / k            how much of the pool is evidence?
MRR         = 1 / rank of the first relevant hit     (0 if none)
DCG@k       = Σᵢ relᵢ / log₂(i+1);   nDCG@k = DCG@k / ideal-DCG@k
```

A worked micro-example, because definitions without numbers are decoration. One query, `R = {c7, c12}`, system returns `[c3, c7, c9, c12, c5]` at k=5: recall@5 = 2/2 = **1.0**; precision@5 = 2/5 = **0.4**; MRR = 1/2 = **0.5** (first relevant at rank 2); and nDCG@5 with binary relevance = (1/log₂3 + 1/log₂5) / (1/log₂2 + 1/log₂3) ≈ **0.66** — penalizing the system for seating the evidence at ranks 2 and 4 instead of 1 and 2.

Which metric when — by *what consumes the ranking*: the packer (chapter 7) consumes the whole top-k, so **recall@k** at your real k is the headline number ("did the answer's raw material arrive at all"); **MRR** matters when one gold passage exists and position drives lost-in-the-middle; **nDCG** when relevance is graded, not binary; **precision@k** when context budget is tight and irrelevant filler actively harms (distraction is real — models quote plausible-looking irrelevancies). For two-stage systems, measure stage 1 at its own k ("recall@100: did the candidate make the *shortlist*") separately from post-rerank recall@5 — chapter 6's law was that stage 1 bounds everything, so stage 1 gets its own gauge.

The strategic fact that makes all this practical: **retrieval metrics need no LLM, no judge, no API key.** They are set arithmetic — deterministic, free, fast enough to run on every commit. Retrieval eval belongs in CI exactly as unit tests do. Most teams discover this in month six; you now know it in chapter 8.

## 8.3 The golden set: your evaluation's axiom system

Chapter 1 said the corpus is the axioms of the *answers*; the golden set is the axioms of the *evaluation* — every metric is relative to it, so its quality bounds the meaning of every number you will ever report. Construction discipline:

- **Source queries from reality, not imagination.** Engineers inventing test queries write queries the system handles; users write the other kind. Pull from logs, support tickets, search history — then label.
- **Stratify by query type**, because aggregates hide regressions: exact lookup ("what is the penalty rate?"), synthesis ("compare the 2023 and 2024 policies"), multi-hop ("does the Mumbai office policy differ from the one Rahul's team follows?"), and — non-negotiably — **unanswerable queries**, where the correct behavior is refusal (S3). A system's *false-answer rate on unanswerables* is its hallucination propensity measured at the cheapest possible point. A golden set without unanswerables cannot see the most dangerous failure mode at all.
- **Label at chunk-or-document level** (which passages suffice to answer), not just answer level — context recall needs those labels.
- **Size honestly:** 50–200 well-labeled, stratified queries is a working instrument; differences of a point or two on 50 queries are noise, and you should say so out loud when reporting. More golden data beats more metrics.
- **Version it and maintain it.** The golden set references corpus passages; the corpus churns (chapter 2); therefore golden sets *rot*. An eval pinned to deleted documents reports the health of a system that no longer exists — chapter 9 catalogs this as its own failure mode ("eval says fine, users say broken"). Treat the golden set like code: versioned, reviewed, refreshed on corpus migrations.

## 8.4 LLM-as-judge: a measuring instrument, not an oracle

Faithfulness and answer relevance resist set arithmetic — "is this claim entailed by that passage?" is a language judgment. At scale the industry uses an LLM judge: decompose the answer into claims, ask whether each is supported by the cited evidence, score the fraction. Used well it is genuinely useful; used naively it is a random-number generator with gravitas. Treat it as you would any instrument in a lab:

- **Calibrate before trusting:** run the judge on 50–100 human-labeled examples; report agreement; if humans and judge disagree on 30%, your faithfulness score has ±30% fog around it.
- **Pin its version** — judge model + judge prompt are part of the measurement apparatus (chapter 2's `f`-discipline, applied to eval). A silent judge upgrade is a silent re-zeroing of every dashboard.
- **Known biases:** position bias in pairwise comparisons (swap and re-ask), verbosity preference, self-preference when judging its own family's output. Mitigations exist; ignorance of them does not.
- **Spot-check forever.** A weekly hour of humans reading judge verdicts is the maintenance fee on the instrument. Nobody audits the auditor otherwise.

## 8.5 The harness as regression suite

The deliverable of this chapter is not a report; it is a *habit wired into CI*: every change to chunking, embedding, fusion weights, prompts, or k triggers the harness; the diff in metrics — per stratum, not just aggregate — is part of the code review. [`code/eval.py`](../code/eval.py) is the working miniature: a golden set over the toy corpus (including two unanswerables), retrieval metrics (`recall@k`, MRR), **end-to-end answer accuracy** against expected facts, refusal-correctness on the unanswerable stratum, and an **experiment loop** that sweeps chunk size across {120, 240, 480, 960} characters and prints the table that chapter 3 promised — the empirical answer to "what chunk size?", derived rather than quoted:

```
chunk_size   recall@k   mrr   answer_acc   refusal_ok
   120          ...     ...       ...          ...
   240          ...     ...       ...          ...
   480          ...     ...       ...          ...
   960          ...     ...       ...          ...
```

Online, the same contracts continue under weaker labels: thumbs-up rate, deflection (did the user stop asking?), follow-up-rephrase rate (a soft signal the first answer missed), refusal-rate trend (chapter 7's siren), and canary queries — a handful of golden queries replayed against *production* hourly, alarming on regression like any other probe. Offline eval certifies a build; online eval watches the build meet reality. You need both, and chapter 10 wires the second into the architecture.

## Predict → Run → Reconcile

`python code/eval.py` runs the full harness, then the chunk-size sweep. **Predict, in writing, before running:** which chunk size wins, and does *any* configuration falsely answer an unanswerable query? Most readers predict a monotonic curve (smaller chunks → sharper retrieval). Reconcile against what the table actually shows: on this corpus retrieval recall pins at 1.0 across the board — the corpus is too small for retrieval to fail — and the metric that *discriminates* turns out to be end-to-end answer accuracy, where the mid-sized configurations lose a point to a wonderfully subtle failure: the answer *"The penalty rate is defined in Schedule B."* — faithful, cited, and useless, a **deferral the corpus itself contains** that the extractor preferred over the number it was deferring to. Open the documents and explain that row; that narration is precisely the muscle this chapter exists to build — never report a metric you cannot narrate. Then change one separator in the chunker (`". "` → `"."`) and watch which strata move. That diff — config change in, per-stratum metric movement out, explanation demanded — is RAG engineering's inner loop, miniaturized.

## The one idea

Evaluation is the book's specifications made executable and scheduled: decompose at the joints (context recall / faithfulness / answer relevance — the spec's clauses sorted by stage), measure retrieval with free deterministic set-arithmetic on a reality-sourced, stratified, *rot-prone* golden set that must include unanswerables, treat LLM judges as instruments requiring calibration and version pins, and run all of it as CI — because in a probabilistic pipeline, an unmeasured change is indistinguishable from a regression.

## Interview lens

- **"How would you evaluate a RAG system?"** Structure beats vocabulary: the triad mapped to stages, golden set with strata *including unanswerables*, retrieval metrics in CI (no LLM needed — saying this earns instant practitioner credibility), LLM-judge with calibration caveats, online canaries. Close with the regression-suite habit.
- **"Define recall@k / MRR / nDCG; which matters most here?"** Give the one-line definitions, then the senior move: choose by *what consumes the ranking* — packer consumes top-k ⇒ recall@k at production k; position-sensitive generation ⇒ MRR; graded labels ⇒ nDCG. A worked two-line numeric example outclasses a memorized formula.
- **"How do you measure hallucination?"** Two instruments: faithfulness scoring (claim decomposition vs cited evidence, calibrated judge) and — the cheaper, sharper one — false-answer rate on a deliberately unanswerable stratum. Naming the second is rare and decisive.
- **"How do you evaluate without ground truth?"** Bootstrap: synthesize Q-from-passage pairs (generate a question a passage answers; the passage is the label), then graduate to log-mined, human-labeled gold; weak online signals (rephrase rate, deflection) bridge the gap. Acknowledge synthetic bias — questions generated from passages are suspiciously well-matched to passages.

---

*Next: [Chapter 9 — Failure Modes: Debugging by Invariant](09-failure-modes.md)*
