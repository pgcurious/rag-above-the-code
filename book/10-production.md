# Chapter 10: Production: The Architect's View

> "Who builds a house without drawing blueprints?" — Lamport. This chapter is the part of the blueprint marked *load-bearing*.

Chapters 1–9 specified the system's *logic*. Production adds the system's *physics* — scale, money, failure, law — and the discipline does not change: every production concern below is one of the book's invariants meeting a constraint. Staleness is the treaty meeting time; access control is S4 meeting an org chart; the degradation ladder is the spec meeting a dead dependency. Architects who treat production as a separate, vibes-based skill end up rediscovering these clauses during incidents. We will simply continue reading them off the spec.

## 10.1 Ingestion as an event-driven system

Machine I at production scale is a standard event-driven pipeline, and every standard discipline applies:

```
sources (wiki, SharePoint, ticketing, DB CDC, file drops)
   │  events: CREATED / UPDATED / DELETED            ← ch.2's transitions, now on a queue
   ▼
queue ──▶ ingestion workers:  parse → chunk → embed → upsert (atomic per doc)
              │ idempotency: content-hash skip        │ retries + DLQ
              ▼                                       ▼
        parse failures → quarantine            index (versioned)
```

The non-obvious clauses: **idempotency by content hash** (replays and crashed-worker retries must not duplicate chunks — chapter 2's replace-not-append, enforced mechanically); **per-document atomicity** (the half-old/half-new index state from chapter 2 §2.4 is forbidden, so upsert all chunks of a doc in one transaction or tombstone-swap); **a dead-letter queue with an owner** — the PDF that crashes the parser is not an error log, it is a *coverage hole* (failure #4) silently violating C1 until someone drains the queue; and **two modes, both needed**: streaming deltas for churn, batch backfill for onboarding and rebuilds — same `f`, different scheduling.

**Freshness as an SLO.** Chapter 2 defined `Δ`; production assigns it *per source tier* — HR policies: ≤ 1 hour; incident runbooks: ≤ 5 minutes; archived contracts: nightly is fine — and then *measures* it: `max(corpus_modified_ts − index_version_ts)` per tier, on a dashboard, with an alarm. Staleness handled this way is replication lag, boring and bounded. Unmeasured, it is failure #1 waiting for the worst possible week.

## 10.2 Reindexing: changing `f` without an outage

The treaty says changing `f` — embedding model, chunking config, parser version — means rebuilding, not patching. At 2M+ documents a rebuild takes hours-to-days, during which queries must keep flowing. The pattern is **blue-green indexing**: keep serving *blue*; build *green* beside it with the new `f`; **shadow-compare** (replay the golden set and a slice of live traffic against green: recall overlap vs blue, latency, spot-checks — chapter 8's harness justifying its existence at the moment of maximum risk); **cut over atomically** behind an alias; keep blue warm for instant rollback. The anti-pattern — migrating vectors in place — recreates the mixed-geometry corruption of failure #2, now at scale and under traffic. Embedding cost makes rebuilds feel expensive; an **embedding cache** keyed by `(model_version, content_hash)` makes them cheap, since unchanged chunks (most of the corpus) are hits.

## 10.3 Security: the clauses with legal counsel

**The ACL invariant (S4), operationalized.** Three rules, none optional. *One:* identity flows end-to-end — the user's entitlements arrive at the retrieval layer as a **pre-filter** (chapter 5: invisible documents are never even scored; post-filtering ACLs is both the k-starvation bug and a latent leak). *Two:* permissions are themselves replicated state — when a document's ACL changes upstream, that change must propagate to index metadata, and **permission staleness is a security incident, not a quality bug**; give it its own `Δ`, tighter than content freshness, with revocations fast-pathed. *Three:* every cache is a second index with its own S4 obligation — a cached answer synthesized from confidential evidence must never be served to a user who couldn't have retrieved that evidence; cache keys therefore include the permission scope (or caching is restricted to public-corpus tiers).

**PII and the right to be forgotten.** Detect/redact PII at ingestion where policy demands. Deletion (chapter 2's hard operation) must cascade: chunks, vectors, caches, *and the observability trail* — the chapter-9 traces faithfully logging every prompt are themselves a PII store with a retention schedule. Auditors will ask; the architecture should already contain the answer.

## 10.4 The latency and cost ledgers

Write the end-to-end budget the way chapter 7 wrote the token budget — explicitly, per stage:

| Stage | Typical p50 | Notes |
|---|---|---|
| query embed | 5–30 ms | cacheable for repeated queries |
| dense + BM25 search | 10–50 ms | run the two judges **in parallel** |
| rerank top-100 | 30–150 ms | the knob you drop first under load |
| LLM generation | 500–3000 ms | **dominates everything** |

Generation owns ~80–90% of wall-clock, which yields two architect's conclusions: *stream the answer* (time-to-first-token is the UX metric; retrieval's 100 ms hides entirely inside it), and *optimizing retrieval latency below ~100 ms is vanity engineering* — spend that effort on retrieval *quality*, which you can afford precisely because generation gives you the time. The **cost ledger** mirrors it: per-query cost ≈ LLM tokens (evidence tokens dominate — chapter 7's packing discipline is literally cost control) + rerank inference + amortized embedding/storage (chapter 5's 12 GB, in RAM if HNSW, is a hardware line-item; quantization is the rent reduction). Caching attacks each line: embedding cache (safe, content-addressed), prompt-prefix cache (the stable system block — chapter 7's ordering tension, resolved in cash), and the **semantic cache** — serve a previous answer when a new query is "similar enough" — which deserves its warning label: it is a third index with *all three* classic obligations (a similarity threshold that can serve subtly wrong answers, staleness — invalidate on index version, and S4 scoping). Semantic caches repay their risk only on high-traffic, repetitive, public-ish workloads.

## 10.5 Failure: the degradation ladder

Lamport's posture toward failure (volume 1, chapter 9): failure is a *state in the specification*, not a surprise. Enumerate each dependency's death and specify the mode it leaves behind — at design time, in writing:

```
reranker down      → serve stage-1 hybrid order        (quality dip, invisible to most users)
vector DB down     → BM25-only retrieval               (the second judge IS the fallback — hybrid
                                                         search doubles as high availability)
LLM down/timeout   → extractive answer from evidence   (chapter 7's level-1 generator: provably
                                                         faithful, zero external dependencies —
                                                         the honest baseline is also the lifeboat)
ingestion stalled  → serve, with freshness banner      (degrade honesty, not availability —
                                                         "index current as of 09:40")
```

Circuit breakers between stages, timeouts shorter than the user's patience, and the principle over all of it: **a degraded specified answer beats an unspecified 500.** Notice the deep pattern — the architecture's redundancies were already lying in the book's structure: two judges (chapter 6) is an HA pair; the extractive baseline (chapter 7) is a disaster fallback; the trace (chapter 9) is the incident timeline. Specification-first design keeps paying dividends it never advertised.

## 10.6 Scale and tenancy

Sharding: by tenant or collection first (natural partition, smaller blast radius), by hash only when a single collection outgrows a node. Replicas buy QPS and survive node loss. **Multi-tenancy** is a cost/isolation dial: per-tenant collections (strong isolation, per-tenant `f` and reindex independence, higher overhead) versus shared index + mandatory tenant pre-filter (cheap, denser, one filter bug from a cross-tenant leak — if you choose this, the tenant filter belongs in the retrieval layer's *type signature*, not in callers' good intentions).

## 10.7 Choosing the stack, without religion

The honest decision tree, which interviewers reward far more than brand loyalty: **pgvector** when you already operate Postgres, vectors ≤ low millions, and you want metadata + vectors + transactions in one boring, backed-up place — operationally minimal, and "we don't need another database" is an architecture decision, not a cop-out. **A dedicated vector DB** when scale, filtered-ANN performance, or index tunability outgrow that. **OpenSearch/Elastic** when BM25 + vectors + facets in one engine matches a hybrid-heavy workload, or you already run it. **Managed RAG platforms** (Bedrock Knowledge Bases, Vertex AI Search, Azure AI Search) when time-to-ship and compliance posture outweigh control of `f` — knowing that chunking/embedding choices get made for you, and chapter 3 taught you exactly which lever you surrendered. In every case the spec is unchanged; you are choosing who operates the invariants, not whether they exist.

## Predict → Run → Reconcile

A paper exercise, architect-grade. Take the system you (or your team) run or plan: write its **three ledgers** — freshness (Δ per source tier, measured how?), latency (p50/p99 per stage, what dominates?), cost (per-query, what dominates?) — and its **degradation ladder** (each dependency dead: what, exactly, do users get?). **Predict before checking; then check against reality or design docs.** The reliable discovery: at least one dependency's failure mode turns out to be "unspecified — presumably a 500," and at least one Δ turns out to be "whenever someone re-runs the notebook." Those two findings are this chapter, located in your own house.

## The one idea

Production RAG is the book's invariants meeting physics and law: ingestion is an idempotent event-driven pipeline with freshness SLOs per source; changing `f` means blue-green reindexing behind an alias; S4 means pre-filtered ACLs whose own staleness is a security incident and whose caches inherit the obligation; latency and cost are ledgers dominated by generation; and failure is a specified ladder of degraded modes in which hybrid's second judge and the extractive baseline turn out to be the high-availability plan you already built.

## Interview lens

- **"Take your RAG design to production — what changes?"** Answer as ledgers and invariants: ingestion events + idempotency + DLQ, freshness SLO per tier, blue-green reindex, ACL pre-filter + permission propagation, latency budget with generation dominating (hence streaming), cost per query, degradation ladder, trace-based observability. That list, delivered in order, is a staff-level answer.
- **"How do you upgrade the embedding model with zero downtime?"** Blue-green: build green with new `f` (embedding cache makes it affordable), shadow-compare on the golden set + live replay, alias cutover, blue kept for rollback. Never mix vectors in place — name failure #2 as the reason.
- **"How do you secure RAG for multi-tenant / regulated data?"** Pre-filter ACLs at retrieval (never post), permission sync with its own tighter Δ, deletion cascading through chunks/vectors/caches/traces, PII redaction at ingestion, trace retention policy. The phrase "permission staleness is a security incident" tends to end the question.
- **"pgvector or a vector database?"** Decision factors, not brands: existing ops, vector count, filter complexity, QPS, who owns `f`. Recommending the boring option with reasons reads senior; recommending the famous option without numbers reads like a conference lanyard.

---

*Next: [Chapter 11 — Advanced Patterns as Spec Transformations](11-advanced-patterns.md)*
