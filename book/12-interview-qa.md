# Chapter 12: The Interview Chapter

> "Thinking doesn't guarantee that you won't make mistakes. But not thinking guarantees that you will." — Leslie Lamport

Everything before this page was engineering; this page is performance — and the two are closer than candidates believe, because what a strong interviewer grades is not vocabulary but *the order of your thoughts*. The book has been training that order all along: **spec before mechanism, invariant before tuning, measurement before claims, trade-off before recommendation, failure mode before victory lap.** That five-move kata answers every RAG question ever asked. This chapter demonstrates it: forty rapid-fire answers, four design scenarios, seven debugging drills, six argue-both-sides prompts.

A note on using it: do not memorize answers — interviewers detect recitation the way teachers detect plagiarism, by its suspicious smoothness. Instead, check each answer's *skeleton* (the bolded first sentence) against your own understanding; where the skeleton surprises you, reread the cited chapter. The skeleton is what survives under pressure.

---

## Part A — Rapid fire

*Format: the first sentence is the answer; the rest is the senior follow-through. Chapter references point back into the book.*

### Foundations

**A1. What is RAG, in one minute?**
An architecture that grounds LLM answers in retrieved evidence: an offline pipeline turns a document corpus into a searchable index; at query time the system retrieves the most relevant passages, packs them into the prompt, and instructs the model to answer *only* from them, with citations, refusing when evidence is insufficient. The contract it offers — faithful, cited, honest, authorized, fresh (ch. 1) — is exactly the set of guarantees a bare LLM cannot make.

**A2. Why does an LLM hallucinate, fundamentally?**
Because its real specification is *plausible continuation*, not *truth* — it samples from a learned distribution over next tokens, and fluent invention satisfies that spec perfectly (ch. 1). Hallucination is a gap between the contract we imagine and the one the model actually implements; RAG fixes the system around the model rather than the model.

**A3. RAG vs fine-tuning — when each?**
Fine-tuning teaches *form* — style, output structure, domain reasoning patterns; it is unreliable for *facts* and categorically cannot delete a fact, scope a fact per user, cite a source, or stay fresh without retraining (ch. 1). RAG owns knowledge: updatable, deletable, citable, permission-scoped. Real systems often do both — fine-tune for the domain's voice and task format, retrieve for the domain's facts.

**A4. What does RAG guarantee — does it eliminate hallucination?**
It guarantees faithfulness *to the corpus*, not truth (ch. 1's non-clause): the corpus is an axiom system, and a wrong document yields a perfectly cited wrong answer. It *reduces* unsupported claims, measurably (faithfulness eval, ch. 8), but the residual rate is empirical, not zero — and saying so is the credible version of the answer.

**A5. When is RAG the wrong tool?**
When failing queries need reasoning or computation rather than missing knowledge; when the corpus fits comfortably and permanently in the prompt; when latency cannot afford retrieval; when the real problem is corpus quality (garbage axioms) that retrieval will faithfully amplify (ch. 1, 9).

### Architecture

**A6. Walk me through the architecture.**
Two state machines on different clocks sharing one variable (ch. 2): an ingestion plane (parse → chunk → embed → index, event-driven, idempotent) and a query plane (encode → retrieve → assemble → generate-or-refuse, SLA-bound), meeting at a versioned index governed by one treaty — `index = f(corpus)` with `f` pure and pinned. Then name the freshness SLA and the trace. Two-plane phrasing instantly distinguishes operators from tutorial-readers.

**A7. How do you handle document updates and deletes?**
Update is *replace, not append* — tombstone all entries for the doc id, insert the new version atomically, or both versions remain retrievable and the generator picks one (ch. 2). Delete must cascade: chunks, vectors, caches, and logged traces (compliance lives there, ch. 10). Idempotency via content hash makes replays safe.

**A8. What happens when you change the embedding model?**
Full reindex — vectors from different models occupy unrelated geometries, and cosine across them is numerically computable nonsense (ch. 2, 4). Operationally: blue-green build with the new `f`, shadow-compare on the golden set, alias cutover, old index warm for rollback (ch. 10). An embedding cache keyed by (model_version, content_hash) keeps rebuild cost sane.

**A9. What is the staleness problem?**
The interval where `index ≠ f(corpus)` — the corpus changed, the index hasn't (ch. 2). Treat it like replication lag: define a freshness SLA per source tier, measure corpus-timestamp minus index-version, alarm on breach (ch. 10). It is the most common production RAG failure, and the first thing to check when "the bot quotes the old policy" (ch. 9).

### Chunking

**A10. How do you choose chunk size?**
Name the tension first: one vector must *mean* the chunk (small wins) while the chunk must be interpretable alone and feed the generator context (big wins) — coverage vs self-containedness, not fully co-satisfiable (ch. 3). Working ranges: 256–512 tokens for lookup workloads, 512–1024 for narrative, 10–20% overlap. Then the senior sentence: it is an eval-tuned parameter — describe the recall@k sweep you'd run (ch. 8), not a constant you'd quote.

**A11. What is chunk overlap actually for?**
Anaphora repair: prose refers backward ("It applies from…"), and any cut severs some references; repeating the trailing tokens lets references within the overlap window survive in the successor chunk (ch. 3). Cost: index bloat and near-duplicate hits — which is why retrieval needs dedup/MMR (ch. 6).

**A12. Explain parent-document (small-to-big) retrieval.**
Decouple the retrieval unit from the generation unit: embed and search small chunks (sharp vectors), but hand the generator the parent section (complete context) (ch. 3). It dissolves the chunk-size tension by letting each invariant bind a different object; costs a parent lookup and fatter prompts.

**A13. How do you chunk tables, code, PDFs?**
Parse structure first, cut within structure: never separate a table from its header row, chunk code by function/class, expand PDFs through layout-aware extraction before any splitting (ch. 3). Breadcrumb each chunk with its origin (`[Doc § Section]`) — the cheapest self-containedness repair there is.

### Embeddings

**A14. Cosine vs dot product vs Euclidean?**
On unit-normalized vectors they rank identically — `‖a−b‖² = 2−2a·b` — so the question dissolves: normalize at the door, use dot because it's cheapest (ch. 4). Unnormalized dot additionally rewards vector magnitude, which retrieval models rarely intend. Answering with the identity ends the question.

**A15. Bi-encoder vs cross-encoder?**
Bi-encoder embeds query and passage independently → corpus side precomputable offline → search at scale; cross-encoder attends over the pair jointly → far better judgment (negation, conditionals, exact terms) but nothing precomputable → can only re-judge a shortlist (ch. 4). The two-stage architecture is forced by these contract shapes, not chosen by fashion (ch. 6).

**A16. Where do embeddings fail?**
Negation ("approved" vs "not approved" — topic instruments barely move), exact identifiers and error codes, numeric comparisons, domain jargon outside training pairs, missing query/passage role prefixes, over-long inputs blurring to a centroid (ch. 4). Each failure has a named repair: hybrid search, reranking, breadcrumbs, fine-tuned embeddings (ch. 6, 11). Failure-plus-repair is the full-credit format.

**A17. Why normalize embeddings, and where do you enforce it?**
So cosine/dot/Euclidean agree, scores are comparable across the index, and magnitude stops being a hidden factor (ch. 4). Enforce as a stored-vector invariant at the index boundary — an index silently mixing normalized and unnormalized vectors produces plausible, meaningless rankings with no error message.

**A18. Embedding dimensions — higher is better?**
Higher dims buy representational capacity and cost linearly in storage, RAM, and bandwidth (2M chunks × 1536 × 4B ≈ 12 GB raw, before index overhead — ch. 5); past the model's trained sweet spot you pay without gaining. Matryoshka-trained models allow truncation for a graceful cost/quality slide (ch. 4). Answer with the cost ledger, not a preference.

### Retrieval and indexes

**A19. HNSW vs IVF — pick one.**
HNSW: layered proximity graph, no training step, incremental inserts, best recall-per-millisecond, RAM-hungry; dial = `efSearch`. IVF: k-means cells, needs training, memory/disk-friendly, suffers at cell borders; dial = `nprobe`; add PQ + full-precision refinement for billion scale (ch. 5). Then the move interviewers wait for: *below ~10⁵ vectors, brute force — exact, zero tuning, recall 1.0 — beats both.*

**A20. What is recall@k in the ANN sense?**
Conformance of the approximate index to the exact top-k specification: the fraction of true nearest neighbors actually returned (ch. 5). ANN is a deliberate, *measured* spec violation traded for sublinear latency; unmeasured, it is a silent one that decays as the corpus grows. Keep a brute-force oracle on a sample and trend it in CI.

**A21. Metadata filters with vector search — pre or post?**
Pre-filter, inside the traversal: the spec is top-k *of the eligible set*, not eligible-subset *of the top-k* (ch. 5). Post-filtering causes k-starvation (all k hits filtered → empty results amid plenty) and, for ACLs, scores documents the user must never touch — a leak waiting for a bug. At extreme filter selectivity, brute-force the filtered subset instead.

**A22. When would you not use a vector database at all?**
Small corpus (≤ ~100k chunks): exact in-process search is faster to build, simpler to operate, and *more correct* (recall 1.0) (ch. 5). Declining infrastructure you don't need is the strongest seniority signal available in this interview.

### Hybrid and reranking

**A23. Why hybrid search?**
Dense and lexical judges have nearly disjoint failure sets: embeddings fumble exact rare tokens (`ORA-01555`, "§14.3(b)") that BM25's IDF jackpots; BM25 scores zero on paraphrase ("reset password" vs "recover account access") that embeddings are trained for (ch. 6). Fusion is insurance: hybrid's worst day is one judge's average day.

**A24. Why RRF instead of averaging scores?**
BM25 and cosine share no units or scale — averaging them is adding rupees to kelvins; whichever scale runs hotter silently wins (ch. 6). RRF fuses *ranks* (`Σ 1/(60+rank)`): scale-free, tuning-free, robust to judge replacement. It discards score magnitude — one reason a reranker downstream still earns its seat.

**A25. Explain two-stage retrieval and its key law.**
Stage 1, wide and cheap (hybrid, top ~100); stage 2, narrow and expensive (cross-encoder rescores to top ~5) (ch. 6). The law: *stage 1 bounds recall — nothing downstream resurrects a candidate it missed* — so tune stage 1 generous and let stage 2 be picky. Cost math: 100 rerank pairs ≈ affordable; 2M ≈ impossible; that asymmetry is the whole design.

**A26. Your top-k results are near-duplicates — what then?**
Symptom of chunk overlap or double ingestion; fix at retrieval with MMR (charge candidates for similarity to already-selected) or span-dedup, and fix at the source (idempotent ingestion, ch. 10). Five copies of one paragraph spend the context budget saying one thing five times while the answer's second half sits at rank 6 (ch. 6).

### Generation

**A27. What is "lost in the middle"?**
Measured U-curve: models use evidence at the beginning and end of the context well, and sag on the middle (Liu et al., ch. 7). Consequences: order evidence best-first (or bookend), prefer fewer reranked chunks over more buried ones, and treat "retrieve more" as a way to manufacture middle. Mention the tension with prompt-prefix caching for the architect point.

**A28. How do you force and verify citations?**
Instruct per-claim citation markers (`[chunk_id]` after each factual claim — not a bibliography dump), then *verify mechanically*: every citation must resolve to a packed chunk (S2), and claim-level faithfulness checking tests entailment against the cited evidence (ch. 7, 8). Citations are hooks for verification, not UX garnish — "citation theater" (valid-looking citations, unentailed claims) is a named failure (ch. 9).

**A29. How do you make the system say "I don't know"?**
Specify refusal as a *positive output format* — exact sanctioned wording — triggered by instruction ("if evidence is insufficient…") and by retrieval-score thresholds (ch. 7). Then measure it: include unanswerable queries in the golden set; false-answer rate on them is your hallucination propensity at its cheapest measuring point (ch. 8). Track refusal rate in production — a rising trend is an early siren for upstream retrieval rot.

**A30. What temperature for RAG, and why?**
Low — to minimize sampling variance over factual claims and make evals reproducible; honestly noted, temperature 0 still isn't bit-deterministic (batching, floating point) (ch. 7). "Low temperature because creativity off" is folklore; "low variance over claims" is the real reason.

### Evaluation

**A31. How would you evaluate a RAG system?**
Decompose at the joints (ch. 8): context recall (did evidence reach the pool — retrieval's metric), faithfulness (claims entailed by evidence — generation vs S1), answer relevance. Golden set sourced from real queries, stratified (lookup / synthesis / multi-hop / *unanswerable*), labeled at chunk level, versioned because it rots. Retrieval metrics are free deterministic set-arithmetic — run them in CI on every change; LLM-judge for faithfulness, calibrated against human labels and version-pinned. Online: canary queries, refusal-rate trend, rephrase rate.

**A32. Define recall@k, MRR, nDCG — which matters most?**
recall@k: fraction of relevant items in the top k; MRR: reciprocal rank of the first relevant hit; nDCG: rank-discounted graded relevance vs ideal (ch. 8). Choose by what consumes the ranking: the packer eats the whole top-k ⇒ recall@k at production k headlines; position-sensitive generation ⇒ MRR; graded labels ⇒ nDCG. Two-stage systems measure stage-1 recall@100 separately — it bounds everything.

**A33. How do you measure hallucination rate?**
Two instruments (ch. 8): claim-decomposed faithfulness scoring against cited evidence (calibrated LLM judge), and — cheaper, sharper — false-answer rate on the deliberately-unanswerable stratum of the golden set. Naming the second is rare enough to be decisive.

**A34. LLM-as-judge — pitfalls?**
It is a measuring instrument, not an oracle: calibrate against human labels before trusting, pin judge model + prompt versions (a silent upgrade re-zeros every dashboard), counter position bias by swapping pairs, watch verbosity and self-preference bias, and keep a standing human spot-check (ch. 8).

### Advanced

**A35. Conversational RAG — what breaks and how do you fix it?**
Follow-ups are elliptical ("and for Mumbai?") and embed to nothing useful; condense query + history into a standalone query before retrieval, log both `q` and `q'` (the rewrite is now a debuggable stage) (ch. 11).

**A36. What is HyDE?**
Embed a hypothetical *answer* (model-drafted) instead of the question, exploiting the asymmetry clause — passages resemble passages more than questions do (ch. 4, 11). Works on terse queries over prose corpora; fails when the hypothesis hallucinates the wrong subdomain — you are steering retrieval with a guess.

**A37. Agentic RAG — when, and what must you specify?**
When queries are exploratory or multi-hop with unknown structure: the query plane becomes a controller loop — state (question, evidence-so-far), actions (search / read / answer / refuse) (ch. 11). Two specifications are non-negotiable: *liveness* (termination budget — steps, tokens, no-progress detection) and *safety over the trajectory* (every action still ACL-filtered; ten clever hops must not assemble what one forbidden read would have). Costs: multiplied latency, compounded retrieval errors, a state space demanding per-step tracing.

**A38. GraphRAG — when is it worth it?**
When failing queries are *joins or aggregations over entities* ("which vendor supplied the failing parts across these incidents?") — vector search fetches neighborhoods, it cannot join (ch. 11). Price: `f` now includes LLM entity/relation extraction (expensive, fallible — entity resolution is a new failure stratum) and you operate a second index with its own treaty. Audit the failing-query log before signing.

**A39. Long context windows — is RAG dead?**
Answer clause by clause (ch. 11): long context relaxes chunking pain and lets small corpora skip retrieval; it does not change per-query cost/latency economics, freshness (choosing what to load *is* retrieval), provenance granularity, ACL scoping, or corpus ≫ window. Conclusion: retrieval chooses, context holds; windows move the boundary (coarser retrieval units), not the architecture.

**A40. When do you fine-tune embeddings?**
When recall losses trace to domain vocabulary the base model never saw (legal, medical, banking jargon — ch. 4's fine print) and you have or can mine training pairs (query → clicked/cited chunk; synthetic Q-from-passage). Often the best recall-per-rupee in jargon domains; the bill is a new `f`: full blue-green reindex, pinned versions, golden-set shadow-compare (ch. 2, 10, 11).

---

## Part B — System design scenarios

*The reusable skeleton, which is itself the answer to "design any RAG system": (1) requirements & success criteria → (2) numbers → (3) ingestion plane → (4) index & retrieval → (5) query plane → (6) security → (7) evaluation & rollout → (8) operations. Spend your first five minutes on (1)–(2); weak candidates spend them naming databases.*

### B1. Design a policy assistant for a bank — 2M internal documents *(worked in full)*

**(1) Requirements.** Users: ~40k employees (ops, RMs, compliance). Queries: policy lookups, procedure how-tos, eligibility checks. Success: deflect L1 policy tickets; *zero tolerance for cross-entitlement leakage; wrong-policy answers are a regulatory risk* — so faithfulness and refusal outrank fluency. Non-functional: p95 ≤ 4s end-to-end (streaming), freshness ≤ 1h for circulars/rate changes, nightly for archives; full auditability of every answer (it's a bank — the trace is a compliance artifact, not just debugging).

**(2) Numbers.** 2M docs × ~8 chunks avg = ~16M chunks. 768-dim float32 → 16M × 3KB ≈ **49 GB** vectors (+ HNSW overhead ~1.5–2×) → sharded/quantized, or int8 (≈12 GB) with refinement. QPS: 40k users × a few queries/day ≈ 2–5 QPS average, ~20 peak — *retrieval scale is modest; the hard parts are security, freshness, and eval, and saying so out loud is the senior read of this problem.*

**(3) Ingestion plane.** Sources: document management system, policy portal, circular feeds → CDC/webhook events (CREATED/UPDATED/DELETED) → queue → workers: layout-aware parse (PDF hell budgeted explicitly), structure-respecting chunking (256–512 tokens, breadcrumbs `[Policy v• §•]`, tables kept whole), embed (pinned model version), atomic per-doc upsert. Idempotency by content hash; DLQ with an owner (a parse failure is a silent coverage hole — C1). Backfill mode for onboarding; delta mode for churn. Freshness SLO per tier, measured as corpus-ts − index-ts, alarmed.

**(4) Index & retrieval.** Hybrid from day one — banking vocabulary is exact-token-heavy (circular numbers, section refs, product codes ⇒ BM25) *and* paraphrase-heavy (employee phrasing vs policy legalese ⇒ dense): both judges, RRF fusion, cross-encoder rerank of top-100 → top-6, MMR dedup. Index: HNSW with **pre-filtered** search; metadata: business unit, geography, effective date, entitlement tags. Brute-force escape hatch for highly selective filters.

**(5) Query plane.** Conversational condensation (employees ask follow-ups) → parallel dense+BM25 → fuse → rerank → pack under explicit token ledger (whole chunks, best-first, output reserve) → generate with the enforcement block: answer only from evidence; per-claim citations to policy section level; refusal as sanctioned format ("not found in current policy — escalate to…"); contradictions surfaced, never reconciled silently (two circulars *will* conflict). Low temperature. Stream.

**(6) Security — the scenario's center of gravity.** Entitlements resolved from the bank's IAM at query time and applied as **pre-filters** (never post — k-starvation + leak risk); permission changes propagate with a tighter SLA than content (revocation fast-path; *permission staleness is a security incident*); caches keyed by entitlement scope or disabled beyond public tiers; deletion cascades chunks→vectors→caches→traces; traces themselves access-controlled and retention-scheduled (they contain customer-adjacent text); PII redaction at ingestion where policy requires.

**(7) Evaluation & rollout.** Golden set: 200+ queries mined from actual L1 tickets, stratified (lookup / cross-policy synthesis / *unanswerable* / recently-changed-policy), labeled to chunk level by the policy team — they own the axioms. Retrieval metrics in CI; faithfulness via calibrated judge + weekly human audit sampled from production. Rollout: shadow mode beside human agents → measure → assisted mode (agent sees draft + citations) → self-serve with visible citations and one-click escalation. Never big-bang an answer-machine at a regulator-supervised workforce.

**(8) Operations.** Dashboards: freshness lag per tier, recall canaries on recently-changed policies, refusal-rate trend, p95 per stage, cost/query. Degradation ladder: reranker down → stage-1 order; vector store down → BM25-only; LLM down → extractive evidence with citations (still useful to a banker — arguably *more* trusted). Blue-green for any `f` change. Quarterly golden-set refresh tied to policy-revision cycles.

### B2. Customer-support bot, freshness-critical *(delta from B1)*

What changes: corpus is smaller (≤100k articles — brute-force or modest HNSW; do not over-build) but **freshness dominates** — outage banners and pricing changes must reflect in minutes ⇒ streaming ingestion with priority lanes (incident docs jump the queue), freshness SLO in minutes, canaries on the latest-changed articles. External users ⇒ no entitlement maze but hard **scope control** (refuse anything off-corpus; prompt-injection via user text treated as data, never instructions) and a **semantic cache** finally earns its risk (high traffic, repetitive queries, public corpus — invalidate on index version). Success metric shifts to deflection rate without satisfaction collapse; escalation-to-human is a first-class specified output, not a failure.

### B3. Engineering/code assistant over a large codebase *(delta)*

Chunking by syntax (function/class via AST, signatures + docstrings kept with bodies); the corpus *executes*, so staleness is measured in commits ⇒ index per merge (CI step), `index_version = commit SHA — the treaty gets version control for free, and answers cite `file:line@sha`. Hybrid is non-negotiable: identifiers are exact tokens (BM25 territory: `getUserById`, `ORA-01555`) while "where do we throttle retries?" is semantic. Evidence units small, parent-document = enclosing file/module. Eval golden set mined from code-review questions and onboarding FAQs. The repo's ACLs (private modules) carry into retrieval filters.

### B4. Multi-tenant SaaS knowledge base *(delta)*

The defining invariant is **tenant isolation** — one leak is company-ending. Choice: per-tenant collections (strong isolation, independent reindex per tenant, cost overhead) vs shared index + mandatory tenant pre-filter (dense, cheap, one filter bug from catastrophe). Defensible default: shared index for small tenants with the tenant filter enforced *in the retrieval layer's type signature* (not caller discipline) + per-tenant collections for enterprise tier; noisy-neighbor QPS quotas; per-tenant golden sets and dashboards (tenant A's corpus rot is invisible in global averages); per-tenant embedding-model pinning if customization is sold. Every cache, trace, and eval artifact keyed by tenant.

---

## Part C — Debugging drills

*Run chapter 9's bisection out loud: corpus? → index? → retrieved? → used? Interviewers grade the order more than the answer.*

**C1. "The bot says the notice period is 30 days; HR changed it to 60 in March."**
Q1: portal doc says 60 — evidence exists. Q2: index entry says 30; `index_version` is February. **Staleness** (failure #1): the UPDATE event for this source was never wired (ADD-only ingestion, the classic). Fix re-ingest; engineering fix the update path; guard with a canary on recently-changed docs and a freshness-lag alarm. *Do not* touch the prompt, the model, or k — Q4 medicine for a Q2 disease.

**C2. "The right document exists but never shows up in answers."**
Q2: present in index, current. Q3: trace shows it at dense-rank ~400, BM25-rank 2 — query says "NPA write-off," document says "non-performing asset derecognition." **Embedding contract miss on domain jargon** (#5); the lexical judge already knew. Fix: ensure hybrid fusion is actually on and weighted sanely (the trace said BM25 was being ignored), add acronym expansion at ingestion, longer-term fine-tune embeddings (A40). Guard: add the query to the golden set's jargon stratum.

**C3. "Eval dashboard is green; users are furious."**
Suspect the *instrument* (failure #14): golden set built from launch-era queries pinned to since-rewritten docs; judge model silently upgraded last month; canaries testing last quarter's corpus. Diff golden-set doc ids against live corpus; re-mine queries from the last 30 days of real traffic; pin the judge. The meta-lesson stated out loud — *measurements rot exactly like indexes, being caches of a moving world* — is what the interviewer is fishing for.

**C4. "Some users get 'no results found' for questions with plentiful answers."**
Correlates with restrictive entitlements ⇒ **k-starvation via post-filtered ACLs** (#7): top-k retrieved globally, then permission-filtered to zero. Fix: push ACLs into the search as pre-filters; for highly selective entitlements, brute-force the eligible subset. Security bonus: note that the old path *scored* forbidden documents — a latent leak, not just a UX bug.

**C5. "Quality has slowly degraded since the corpus grew 5×."**
Nothing 'broke' — **silent ANN recall rot** (#6): index parameters tuned at 3M vectors, now serving 15M; per-cell density and graph connectivity no longer match. Diagnose with the brute-force oracle on a sample (recall@10 dropped from 0.97 to 0.81); fix by retuning/rebuilding (efSearch/nprobe up, or re-train IVF clustering at new scale); guard by trending oracle-recall in CI as the corpus grows.

**C6. "The bot confidently answers questions about products we discontinued — the docs were removed."**
DELETE didn't cascade (ch. 2's hard operation): tombstones missing in the index, or a **semantic cache serving pre-deletion answers** (caches are second indexes, #1 wearing a disguise). Verify with index lookup by old doc id; purge cache on index-version change; add deletion verification to the ingestion pipeline's contract tests. If traces still contain the deleted content, compliance wants a word — deletion cascades through observability too.

**C7. "Answers got worse the week we upgraded to the new embedding model."**
Q3 shows incoherent rankings. Check index metadata: half the corpus embedded with v1, half re-embedded with v2 as documents churned — **mixed-geometry corruption** (#2): in-place migration instead of blue-green. Cosine across model versions is meaningless; rebuild green from scratch with v2, shadow-compare, cut over. Guard: index records `f`'s full version; the upsert path *refuses* vectors whose model tag mismatches the index.

---

## Part D — Argue both sides, then commit

*Format demanded by good interviewers: steelman both, then take a position with a trigger condition for reversing it.*

**D1. RAG vs long-context stuffing.**
For stuffing: zero retrieval failures, whole-corpus reasoning, no pipeline to operate. For RAG: per-query cost/latency that doesn't recur with corpus size, provenance at passage grain, ACL scoping, freshness by choosing, corpora beyond any window. **Commit:** RAG for multi-user/large/permissioned corpora; stuffing for small static corpora under one user's eyes; revisit when window pricing drops ~100× — and even then retrieval survives as *choosing*, just coarser (ch. 11 §11.5).

**D2. pgvector vs dedicated vector database.**
For pgvector: one operational surface, transactions joining vectors+metadata, backups you already trust, no new failure domain — boring is a feature. For dedicated: filtered-ANN performance at scale, index tunability, memory management built for vectors. **Commit:** pgvector until ~5–10M vectors or until filtered-query p95 breaks SLA with tuning exhausted; the trigger is measured, not vibes. "We don't need another database yet" is an architecture decision.

**D3. Managed RAG platform vs self-built pipeline.**
For managed: weeks-to-ship, compliance posture inherited, no ingestion army. For self-built: you own `f` (chunking/embedding choices — ch. 3–4 taught what surrendering them costs), eval depth, cost control at scale, no platform ceilings. **Commit:** managed to prove value fast; *insist on exportability* (own your corpus + golden set, the two assets that transfer); rebuild the retrieval core in-house when query volume or quality ceilings make `f`-control pay its rent.

**D4. Fixed-size vs semantic chunking.**
For fixed/recursive: deterministic, free, debuggable, honestly good on structured docs. For semantic: respects topic boundaries on messy unstructured prose; costs embedding calls at ingestion and nondeterminism in `f`. **Commit:** recursive + structure + breadcrumbs as default; semantic only after an eval sweep shows the delta on *your* corpus exceeds its operational cost; on most well-authored corpora it won't (the author already chunked it — ch. 3).

**D5. Stage-1 k: retrieve wide vs narrow.**
Wide: recall is bounded here forever — misses are unrecoverable (ch. 6's law); rerankers exist precisely to clean a generous pool. Narrow: latency, cost, and lost-in-the-middle if you skip reranking; irrelevant context measurably distracts. **Commit:** wide into the reranker (k₁≈50–100), narrow out of it (k₂≈4–8); if you have no reranker, narrow-and-precise beats wide-and-buried — packing order is doing your precision's job (ch. 7).

**D6. Per-tenant indexes vs shared-with-filters.**
Per-tenant: isolation by construction, independent `f` and reindexing, blast radius one tenant; cost and ops multiply by tenant count. Shared: density and economics, one index to operate; correctness rests on a filter that must never be forgotten. **Commit:** shared + filter-in-the-type-signature for the long tail, dedicated collections for regulated/enterprise tiers — and the hybrid is itself the answer: isolation is a *spectrum priced per tenant tier*, not an ideology (B4).

---

## The closing kata

Strip the chapter to what your hands should remember under pressure. Any RAG question, from "what is chunk overlap" to "design it for a bank," yields to the same five moves, in order:

1. **Spec** — state what the component/system promises, precisely, before any mechanism. ("Top-k of the *eligible* set…")
2. **Invariant** — name what must stay true and what tension makes it hard. ("…coverage vs self-containedness can't both fully hold…")
3. **Measurement** — say how you'd know, with the cheapest honest instrument. ("…recall@k against a brute-force oracle, in CI…")
4. **Trade-off** — give both sides their best argument, then commit with a reversal trigger. ("…HNSW until RAM economics break, then IVF-PQ…")
5. **Failure mode** — volunteer how it breaks in production and the guard you'd leave behind. ("…and the canary that catches it regressing.")

Interviewers call the candidates who move in this order "structured." The book has been calling it something else for twelve chapters: *thinking above the code.* They were never different skills. Go get the offer.

---

*Back to the [table of contents](../README.md).*
