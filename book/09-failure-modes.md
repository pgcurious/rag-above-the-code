# Chapter 9: Failure Modes: Debugging by Invariant

> "The job of a specification is not to prevent failure. It is to make failure *mean something*." — this book's gloss on why chapters 1–8 existed

A user files the ticket every RAG team eventually receives: **"The bot gives wrong answers."** In an unspecified system this sentence is a dead end — seven probabilistic stages, no exceptions thrown, dashboards green, and a wrongness that could have been born anywhere. In the system this book built, the same sentence is the *start of a binary search*, because every stage now has a contract, and a wrong answer is proof that some specific contract was violated first. Debugging RAG is not art. It is **bisection over invariants**, and this chapter is the algorithm.

## 9.1 The prerequisite: a trace, or it didn't happen

You cannot bisect what you did not record. Machine Q (chapter 2) is a state machine; debugging requires the **state sequence** — and so the non-negotiable infrastructure of this chapter is the trace, one record per query:

```
trace = {query, user, timestamp,
         index_version, config_version,            ← which f built what was searched (ch.2)
         candidates: [(chunk_id, dense_score, bm25_score, fused_rank)],
         packed:    [chunk_id …],  dropped: [chunk_id …],     ← ch.7's ledger decisions
         prompt_hash, raw_answer, citations, refusal: bool}
```

Persist it for every production query. It is small (kilobytes), it joins to the index by version, and it converts every debugging session from a séance — re-running a query against an index that has since changed, hoping the failure reproduces — into a *replay of recorded state*. Teams that skip the trace do not debug less; they debug longer, blinder, and angrier. [`code/rag.py`](../code/rag.py)'s `answer()` returns exactly this object, because an executable specification should model the operability, not just the math.

## 9.2 The bisection: four questions, in order, never out of order

Given one failing query and its trace, ask four questions. Each *no* terminates the search and names the guilty machine, the violated invariant, and the fix family. Each *yes* moves the suspicion downstream. The discipline is refusing to skip ahead — the expensive anti-pattern is "the answer is wrong, let's tune the prompt," which is question 4 asked first because it is the easiest edit, not the likeliest cause.

> **Q1 — Is the evidence in the CORPUS?** Open the source documents and look, as a human.
> *No* ⇒ **axiom gap** (chapter 1's non-clause). No retrieval, embedding, or prompt change can fix this — the system is being asked to derive a theorem its axioms don't contain. Fix: corpus acquisition/curation. Also the *only* failure where "the bot is wrong" is really "the documents are wrong" — faithful-but-false, the sycophancy-to-a-bad-corpus case; the answer faithfully cites a document that is itself outdated or mistaken. The fix is editorial, and telling stakeholders so is part of the job.

> **Q2 — Is the evidence in the INDEX?** Search the index for the known-relevant chunk by id/content, and check `index_version` freshness.
> *No* ⇒ **Machine I violated the treaty** (`index ≠ f(corpus)`, chapter 2). Sub-causes, each with a different repair: **staleness** (document updated at `t`, index built before `t` — check the timestamps first, it is the most common production failure in the field); **coverage hole** (parser silently dropped the table/footer/scanned page — C1, chapter 3); **fragmentation** (the fact straddles a chunk boundary, no chunk contains it whole — C2); **ingestion filter** (file type skipped, permissions misread, document misclassified).

> **Q3 — Was the evidence RETRIEVED?** It is in the index; is it in the trace's candidate list at a survivable rank?
> *No* ⇒ retrieval-stage contract miss (chapters 4–6). Sub-causes, diagnosable from the trace's two score columns: **embedding contract miss** — query vocabulary outside the model's training territory: jargon, acronyms, IDs, negation (chapter 4's fine print; check whether BM25 ranked it well while dense did not — if yes, your fusion weights or missing hybrid is the bug); **k too small / lost at fusion** — present at dense-rank 7, ranked 60th after RRF because the other judge disagreed; **ANN recall decay** — present in exact search, missing in approximate (run the chapter-5 oracle comparison; recall rots silently as the corpus grows past the index's tuning); **filter starvation** — eligible but post-filtered (chapter 5's k-starvation; check `candidates` before vs after filters); **duplicate domination** — top-k spent on five copies of one popular paragraph (chapter 6's MMR absent).

> **Q4 — Was the evidence USED?** It was retrieved; did it survive packing, and did the generator honor it?
> Sub-causes, in trace order: **dropped at the door** — in `candidates`, in `dropped` (chapter 7's budget; raise budget, lower k, or rerank better); **lost in the middle** — packed at position 9 of 12 (reorder; bookend); **instruction failure** — packed and visible, but the answer freelances anyway: weak faithfulness clause, missing refusal format so the model guessed beyond the evidence, or contradictory chunks silently "reconciled" (chapter 7 §7.3; this is also where you *measure* with chapter 8's faithfulness instrument rather than eyeball); **citation theater** — claims with citations that do not entail them (S2 held syntactically, S1 violated; only claim-level checking catches it).

Four questions; the search space collapses from "anywhere in seven stages" to one stage, one invariant, one fix family, in four lookups against a recorded trace. That collapse — Lamport's whole gospel — is what the contracts were *for*.

## 9.3 The named-failure bestiary

For drill purposes (and chapter 12 turns these into interview scenarios), the recurring villains with their chapter-and-invariant addresses:

| # | Failure | Violated | Address |
|---|---------|----------|---------|
| 1 | Staleness — answers from the old policy | `index = f(corpus)` over time | ch. 2 |
| 2 | Mixed-model geometry — index half old-embeddings, half new | `f` versioning | ch. 2, 4 |
| 3 | Orphan pronoun — "It applies from…" retrieved alone | C2 self-containedness | ch. 3 |
| 4 | Coverage hole — tables/scans never ingested | C1 coverage | ch. 3 |
| 5 | Jargon/negation/ID miss — right doc, never ranked | embedding fine print | ch. 4 → repair ch. 6 |
| 6 | Silent recall rot — ANN tuned at 1M, corpus now 10M | TOP-K-APPROX's ρ | ch. 5 |
| 7 | k-starvation — ACL post-filter empties results | pre-filter rule | ch. 5 |
| 8 | Duplicate domination — five copies of one paragraph | MMR / dedup | ch. 3, 6 |
| 9 | Dropped at packing — retrieved rank 4, never in prompt | budget ledger | ch. 7 |
| 10 | Lost in the middle — packed, buried, ignored | position ≠ neutral | ch. 7 |
| 11 | Guessing on thin evidence — no refusal path | S3 as positive format | ch. 7 |
| 12 | Faithful-but-false — corpus itself wrong/stale | axiom non-clause | ch. 1 |
| 13 | Multi-hop miss — answer needs two documents joined | single-shot retrieval's limit | ch. 11 |
| 14 | Golden-set rot — eval green, users red | eval's own axioms stale | ch. 8 |

Failure 14 deserves its sting stated: when measurement and reality disagree, suspect the *measurement's axioms* with the same seriousness as the system — the golden set pinned to deleted documents, the judge model silently upgraded, the canaries testing last quarter's corpus. Instruments rot exactly like indexes, and for the same reason: they too are caches of a moving world.

## 9.4 A worked session

Ticket: *"Bot says the notice period is 30 days. HR updated it to 60 in March."* Trace in hand:

- **Q1:** current policy doc on the portal says 60. Evidence exists. ✅
- **Q2:** search the index for the policy chunk → found, but its text says 30; `index_version: 2026-02-11`. The update landed in March; the index predates it. ❌ — **staleness, failure #1.** Bisection complete in two questions; total time, four minutes.
- Fix: re-ingest; then the *engineering* fix — the update pipeline's `UPDATE` event for this doc type was never wired (chapter 2's churn operations, implemented for ADD only, as always).
- Regression guard: add "what is the notice period?" to the golden set *and* to the production canaries with the new expected answer; alarm if it regresses. A bug fixed without a guard is a bug scheduled for re-release.

Note what did **not** happen: nobody tuned the prompt, swapped the embedding model, or raised k — the three reflexive moves, all of which would have been question-4 edits applied to a question-2 disease, each capable of *appearing* to help on the demo query while the index stayed rotten underneath.

## Predict → Run → Reconcile

`python code/rag.py --demo debug` plants one failure from the bestiary into the toy pipeline (which one varies by a flag — read the code *after*, not before), runs a failing query, and prints the full trace. **Run the four questions yourself against the printed trace, on paper, and name the failure before the program reveals it.** Reconcile against the answer. Then re-run with `--fault` set to a different number and drill again. This is a debugging kata; the goal is that in the real incident, at 2 a.m., with a VP in the channel, your hands already know the order of the questions.

## The one idea

A wrong RAG answer is not a mystery; it is a violated contract with an address. Record the trace (the query machine's state sequence), then bisect in pipeline order — in the corpus? in the index? retrieved? used? — and refuse to apply downstream fixes to upstream diseases. The bestiary is finite; the questions are four; the prerequisite is the observability you built before you needed it.

## Interview lens

- **"Users say answers are bad. Walk me through your debugging."** This chapter *is* the answer, and structure is the entire signal: trace first, then the four questions in order, naming a concrete failure and fix at each branch. Candidates who jump to "I'd improve the prompt" or "try a better embedding model" fail this question in the first sentence; the bisection order is what's being graded.
- **"Retrieval metrics look fine, but answers are wrong."** Conditional logic: retrieval green ⇒ suspects live in Q4 (packing drops, position, instructions, citation theater) — or the metrics lie (golden-set rot, #14). Mentioning that the *instrument* can be the bug is a senior-only move.
- **"How do you detect staleness before users do?"** Freshness SLA as a measured quantity (corpus-timestamp vs index-version lag, alarmed), canary queries on recently-changed documents, and ingestion-pipeline health metrics — treat `Δ` like replication lag, because it is one (chapter 2's consequence 1, now operational).
- **"What observability does a RAG system need?"** The trace schema of §9.1, verbatim — per-query, versioned, joinable to the index build. Then the punchline: log `dropped` as faithfully as `packed`; the chunks that *almost* made it are where half the bestiary hides.

---

*Next: [Chapter 10 — Production: The Architect's View](10-production.md)*
