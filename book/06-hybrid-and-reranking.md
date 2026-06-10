# Chapter 6: Hybrid Search and Reranking

> "If you have one clock, you know what time it is. If you have two, you are never sure — unless you understand *why* they disagree." — distributed-systems folklore, about to become retrieval advice

Chapter 4 ended with a list of clauses the embedding contract never contained: exact identifiers, rare tokens, error codes, statute numbers. This chapter is the repair shop. The repair is not a better judge — no judge has every clause — but a *bench* of judges chosen so their blind spots fail to overlap, plus a protocol for merging their disagreeing verdicts, plus one expensive judge reserved for the finalists. None of this is a heuristic grab-bag; each piece falls out of a contract we can write down.

## 6.1 The second judge: BM25, specified

Before dense retrieval, search ran for decades on lexical ranking, and its mature form is BM25. For query terms `t` and document `d`:

```
score(q, d) = Σ_t  IDF(t) · TF(t,d)·(k₁+1) / (TF(t,d) + k₁·(1 − b + b·|d|/avgdl))
```

Three ideas, each visible in the formula. **IDF** — `log((N − df + 0.5)/(df + 0.5) + 1)` — pays rare terms more: "the" is worth nothing, `ORA-01555` is worth a fortune; rarity *is* information. **TF saturation** — the `k₁` machinery (`k₁ ≈ 1.2–2`) makes the 2nd occurrence of a term worth less than the 1st and the 20th worth almost nothing: relevance is sublinear in repetition, which is also why keyword-stuffing stopped working in 1999. **Length normalization** — `b ≈ 0.75` deflates long documents that match merely by being long.

Write BM25's contract in the chapter-4 style: *similarity tends to be higher when the **exact query terms** occur, weighted by rarity, with diminishing returns.* Now stack the two contracts side by side and the complementarity is almost embarrassing:

| Query needs | Dense (semantic) | BM25 (lexical) |
|---|---|---|
| Paraphrase: "reset password" → "recover account access" | ✅ trained for exactly this | ❌ zero term overlap |
| Exact token: `ORA-01555`, "section 14.3(b)", "Ekalavya" | ❌ blurred into the vector | ✅ IDF jackpot |
| Vocabulary mismatch, cross-lingual | ✅ | ❌ |
| Rare domain jargon the embedder never trained on | ❌ | ✅ |

One judge is a sommelier — tastes what things *mean*, fooled by labels it has never tasted. The other is a barcode scanner — matches symbols *exactly*, meaning be damned. You would not run a warehouse with only one of them, and a retrieval system is a warehouse. The empirical record agrees: on mixed real-world workloads, hybrid beats either retriever alone so consistently that it is the default posture of every serious deployment.

## 6.2 Fusion: merging verdicts you must not average

The two judges return *scores on incomparable scales* — BM25 is unbounded above, cosine lives in [−1, 1]. Averaging raw scores is a units crime, the retrieval equivalent of adding rupees to kelvins; whichever scale happens to run hotter silently wins every election. Two principled exits:

**Normalize-then-weight** — min-max each list, then `α·dense + (1−α)·lexical`. Workable, tunable, but brittle: normalization depends on each list's score *spread per query*, so `α` tuned on Tuesday drifts by Friday.

**Reciprocal Rank Fusion** — discard scores entirely; trust only *ranks*:

```
RRF(d) = Σ_judges 1 / (C + rank_judge(d))        C = 60, conventionally
```

A document ranked 1st by one judge and 40th by another beats a document ranked 12th by both — but not by much; the constant `C` damps the tyranny of single first places. Rank is scale-free, so RRF needs no normalization, no tuning, and survives judge replacement untouched — *the fusion layer is decoupled from the judges' score semantics*, which is why it is ten lines in [`code/rag.py`](../code/rag.py) and the robust default everywhere. Its cost: it discards score *magnitudes* (a 0.97-vs-0.31 blowout and a photo-finish look identical as ranks), which is part of why a reranker downstream still earns its keep.

## 6.3 The expensive judge: reranking

Recall chapter 4's forced architecture: the cross-encoder — joint attention over `(query, passage)` — is the only judge that actually *reads the pair together*, catching negation, conditionals, "applies only to contracts signed before 2023". It is also O(model-inference) per pair, so it can never search the corpus. The resolution is the **two-stage court**:

```
stage 1 (wide, cheap):  hybrid dense+BM25+RRF  →  top ~50–100 candidates   (ms, from millions)
stage 2 (narrow, rich): cross-encoder rescores those  →  top 3–8 survive   (tens of ms, from ~100)
```

An emergency room triages exactly this way: vitals for everyone at the door — thirty seconds, crude, misses subtleties; the specialist for the shortlisted few — expensive, thorough, cannot possibly see everyone. The deep property worth saying aloud: **stage 1 bounds recall, stage 2 shapes precision.** A document stage 1 missed is gone forever — no reranker resurrects an absent candidate. So you tune stage 1 *generous* (recall@100 as its metric — wait, that phrasing hides a subtlety: stage-1 recall here means "did the truly relevant doc make the candidate pool", chapter 8 makes the metrics precise) and let stage 2 be picky. Cost model: 100 cross-encoder pairs ≈ one extra LLM-call's-worth of latency budget; 2M pairs ≈ the heat death of your SLA.

## 6.4 Diversity: the bench should not seat clones

Top-k by pure relevance has a degenerate failure: the top five chunks are five paraphrases of the same paragraph (chapter 3's overlap bloat returning home to roost), spending the entire context budget saying one thing five times while the answer's second half sits at rank 6. The repair is **Maximal Marginal Relevance** — select greedily, charging each candidate for resembling what is already chosen:

```
next = argmax_d  λ·rel(d, q) − (1−λ)·max_{s ∈ chosen} sim(d, s)        λ ≈ 0.7
```

MMR is a specification statement: *the unit of value is new evidence, not evidence.* Its cheap cousin — drop any candidate overlapping a chosen chunk's span from the same document — handles the overlap-duplicate case in two lines and is in our `retrieve()`.

## 6.5 The code, and an honest confession

[`code/rag.py`](../code/rag.py): `BM25Index` (~40 lines — IDF, saturation, length norm), `rrf_fuse` (10 lines), `retrieve()` wiring dense + BM25 → RRF → dedup. A confession required by this book's rules: our "dense" judge is the chapter-4 `HashEmbedder` — character *trigrams*, i.e., **subword-lexical**, not semantic. So our two judges differ as *subword vs whole-word*: the trigram judge survives typos and morphology ("pasword", "installments" vs "installment") that word-exact BM25 fumbles; BM25's IDF nails rare exact tokens ("ORA-01555") that trigram hashing dilutes across buckets. Different judges, different failures, rank fusion across them — the *structure* is exactly production hybrid search; only the axis of complementarity is humbler. Swap `HashEmbedder` for a real model and the axis becomes semantic-vs-lexical with zero structural change. (That a 700-line stdlib system exhibits the same architecture as a nine-figure deployment is the entire thesis of specifying before wiring.)

## Predict → Run → Reconcile

`python code/rag.py --demo hybrid` runs three queries against dense-only, BM25-only, and hybrid-RRF: (1) `"ORA-01555 snapshot too old"` — exact rare token; (2) `"pasword"` — a typo, alone; (3) `"penalty for late payment"` — plain phrasing. **Predict the winner per query, in writing.** Run. Reconcile: on (1) the trigram judge is *actively fooled* — it ranks the snapshot-retention policy first, seduced by "snapshot too old", while BM25's IDF jackpot on the rare token puts the database runbook first, and the fused ranking follows BM25 to the right answer. Trigrams take (2) outright, because hashing never met a typo it couldn't partially match — word-exact BM25 returns *nothing at all*. Both tie on (3). And **hybrid finishes first or tied-first on every query** — which is the entire sales pitch of fusion: not brilliance, *insurance*. The bench's worst day is one judge's average day.

## The one idea

No single retriever holds every contract clause: dense judges meaning and fumbles exact symbols; BM25 judges symbols and fumbles meaning. Run both, fuse by rank (RRF) because their scores share no units, spend a cross-encoder only on the shortlist that survives, and charge candidates for redundancy (MMR). Wide-and-cheap proposes; narrow-and-expensive disposes; nobody averages rupees with kelvins.

## Interview lens

- **"Why hybrid search?"** Disjoint failure modes (paraphrase vs exact identifiers) — give one concrete pair of queries, one won by each judge. Concreteness here is the whole signal; "BM25 finds `ORA-01555`, dense finds 'snapshot error too old'" ends the discussion.
- **"Why RRF instead of combining scores?"** Incomparable scales; rank is scale-free; no normalization or weight to drift. Mention what RRF discards (score magnitude) and you have pre-answered the follow-up about why a reranker still helps.
- **"Explain the two-stage retrieval architecture."** Cost shapes from chapter 4: bi-encoder precomputable (search), cross-encoder joint-attention (judge a shortlist). Then the load-bearing sentence: *stage 1 bounds recall; nothing downstream recovers a missed candidate* — so stage 1 tunes generous, stage 2 tunes picky.
- **"Top-k results are near-duplicates — what do you do?"** MMR or span-dedup, and name the upstream cause (chunk overlap, ingestion double-loading) — fixing the symptom *and* citing the source is the operator's answer.

---

*Next: [Chapter 7 — The Prompt Is a Function](07-the-prompt-is-a-function.md)*
