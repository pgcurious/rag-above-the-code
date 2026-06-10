# Chapter 11: Advanced Patterns as Spec Transformations

> "Abstraction, abstraction, abstraction — that's how you win." — Lamport, asked for the three most important words in specification

The literature of advanced RAG reads like a bestiary of acronyms — HyDE, CRAG, Self-RAG, GraphRAG — each arriving with a paper, a diagram, and an aura of novelty. Strip the aura and something calmer appears: **every one of these patterns is a small, local transformation of the base specification from chapters 1–2** — a rewrite on the query side, a relaxation of the retrieval unit, a loop added to Machine Q, a richer `f` in Machine I. Seeing them as spec-deltas, not inventions, does two things: it tells you immediately *which failure each one repairs* (so you can select by symptom rather than by fashion), and it tells you *what each one costs* (because every delta perturbs a ledger from chapter 10). That is this chapter: the bestiary, domesticated.

## 11.1 Query-side transformations: repairing the weak end of the contract

Chapter 4's similarity clause has two ends, and the corpus end got all the engineering — clean chunks, breadcrumbs, pinned models. The query end is written by a user in a hurry: fragments, typos, jargon, and conversational shrapnel like *"and for Mumbai?"* — which embeds to nothing useful because it *means* nothing without history. The repairs are all instances of one move — **transform the query before embedding it**:

- **Conversational condensation** — `rewrite(q, history) → standalone q'`. *"And for Mumbai?"* becomes *"What is the notice period for the Mumbai office?"* Near-mandatory for chat products; without it, retrieval quality decays with every conversational turn as queries grow more elliptical. Cost: one small-model call of latency before retrieval can begin.
- **Multi-query expansion** — generate 3–5 paraphrases/decompositions, retrieve for each *in parallel*, fuse with RRF (chapter 6's fusion machinery, reused verbatim — write once, reuse the invariant). Buys recall against vocabulary mismatch; costs k× retrieval fan-out and a dedup pass.
- **HyDE** — embed a *hypothetical answer* instead of the question: have a model draft what a relevant passage might say, embed that, search with it. This attacks chapter 4's **asymmetry clause** head-on: passages resemble passages more than questions resemble passages. It shines when queries are terse and the corpus is prose; it misfires when the hypothetical hallucinates the wrong subdomain — you are steering retrieval with a guess, and the guess inherits the model's biases. Cost: an LLM call, plus that risk.
- **Step-back prompting** — abstract first (*"What is the general penalty-interest policy?"*), retrieve the principles, then answer the specific case. Useful when corpora state rules generally but users ask specifically.

One paragraph of honesty about the whole family: every query transformation inserts a *generative* step **before** retrieval, which means chapter 9's bisection gains a new stage — *was the rewrite itself wrong?* — and the trace (§9.1) must log `q` and `q'` both. Patterns add power by adding states; states demand observability. No exceptions.

## 11.2 Retrieval-unit transformations

**Parent-document / small-to-big** (chapter 3's resolution, restated as a delta): retrieval unit ≠ generation unit; search the small, hand the generator the big. **Sentence-window** is the same idea at finer grain. The general principle deserves its name: *the index is allowed to contain things that are not what you show the model* — summaries searched, full text served; questions-this-passage-answers embedded (a chunk indexed by the queries it satisfies — synthetic Q→passage pairs, chapter 8's bootstrap turned into an indexing trick); tables indexed by their generated descriptions. Machine I's `f` grows an enrichment stage; the treaty (`index = f(corpus)`) holds with a richer `f`, and reindexing costs rise accordingly (chapter 10's embedding cache earns more rent).

## 11.3 Control-flow transformations: Machine Q grows a loop

The base query machine is a straight line: encode → retrieve → assemble → generate. Three escalating deltas bend it:

**Corrective retrieval (CRAG-style).** Insert a cheap **evaluator** after retrieval: score the evidence set's adequacy; if weak → rewrite and re-retrieve, broaden (raise k, relax filters), or escalate to a fallback source (web search, a second corpus); if empty after repair → refuse (S3, now with a documented effort trail). This is nothing more exotic than *runtime checking of the retrieval contract with a repair path* — chapter 8's evaluation, moved inline, paid for in latency.

**Multi-hop decomposition.** Failure #13: *"Does the vendor that supplied the failed component have other active contracts?"* No single chunk contains this; it is a **join**. Decompose into hops — find the vendor (hop 1), then query *using hop 1's answer* (hop 2) — sequential retrievals where later queries are functions of earlier evidence. The straight line becomes a short chain; latency multiplies by hop count; and errors **compound**: a wrong hop 1 poisons hop 2 with confidently retrieved irrelevance. Hop-level tracing is the only way to debug it (the bisection now recurses per hop).

**Agentic RAG.** The full generalization: a controller LLM holds state `(question, evidence-so-far, scratchpad)` and chooses **actions** — `search(q')`, `read(doc)`, `answer`, `refuse` — observing results and iterating. Machine Q has become a state machine with a loop, and the moment a state machine acquires a loop, Lamport's two great questions arrive with it: **safety** (chapter 1's clauses S1–S4 must hold over the *whole trajectory* — every search is still pre-filtered by the user's ACL; the agent must not, across ten clever hops, assemble a conclusion from documents the user couldn't read individually) and **liveness** — *does it stop?* Termination is a liveness property; specify it (step budget, token budget, no-progress detector) or you have built a system whose halting you will be debugging empirically, query by query, forever. Agentic retrieval buys genuine power on exploratory and multi-hop work, and pays in multiplied latency, multiplied cost, compounded error, and a state space that demands the chapter-9 trace at every step. It is the right tool noticeably less often than it is the exciting tool.

## 11.4 Index-side transformations

**GraphRAG.** Some questions are not *about passages* at all — *"which themes recur across this quarter's incident reports?"*, *"who approved the vendor that supplied the failing part?"* — they are **aggregations and joins over entities**. Vector retrieval cannot join; it can only fetch neighborhoods. GraphRAG changes `f` itself: at ingestion, extract entities and relations (LLM-powered — `f` is now expensive and itself fallible; entity-resolution errors become a new failure stratum), build a graph alongside the chunks, optionally pre-summarize communities; at query time, retrieve subgraphs or community summaries instead of (or alongside) chunks. It is the right delta when your failing queries are relational or corpus-global, and a spectacular over-engineering when they are lookups — audit the failing-query log *before* signing up to operate a knowledge graph, because you now own ontology drift, extraction QA, and a second index obeying its own treaty.

**Fine-tuned embeddings.** Chapter 4's fine print — jargon, acronyms, asymmetry — repaired *at the source*: contrastively fine-tune the embedding model on domain pairs (mined from logs: queries → clicked/cited chunks; or synthesized via chapter 8's bootstrap). Often the highest recall-per-rupee improvement available in jargon-heavy domains (legal, medical, banking). The bill is operational, and chapter 2 already wrote it: a new model is a new `f` — full blue-green reindex, version pinned, golden-set shadow-compare. (Notice how often "advanced pattern" decompresses to "a chapter-2 obligation, paid again.")

## 11.5 "Is RAG dead?" — long context, answered with arithmetic

The recurring obituary: context windows reach millions of tokens, so just load everything. Take it seriously, because parts of it are right. What long context genuinely changes: small corpora (a handbook, one codebase's docs) can skip retrieval entirely — pin the corpus in the prompt and enjoy zero retrieval failures; and where retrieval remains, the unit can coarsen — retrieve whole documents, not surgical chunks, and chapter 3's C2 anxieties relax substantially.

What long context does **not** change, clause by clause: **cost/latency** — attention over a million tokens, *per query, every query*, versus retrieval's amortized index (the economics are not close, and they recur at every query forever); **freshness (S5)** — the window holds what you *choose to load*; choosing is retrieval, whatever you call it; **provenance (S2)** — "somewhere in these 800 pages" is not a citation; **authorization (S4)** — loading the whole corpus into the prompt of every user is a compliance incident with excellent recall; and **scale** — 2M documents exceed any window by orders of magnitude. The convergent architecture was always the honest answer: **retrieval chooses; the context holds.** Growing windows move the boundary (coarser retrieval units, more generous packing, fewer chunking sins) without abolishing the choice. RAG's components get simpler; the specification — all five clauses of it — does not go anywhere.

## 11.6 Selection, by symptom

| Failing symptom (ch. 9 language) | Reach for |
|---|---|
| Conversational follow-ups retrieve garbage | condensation rewrite |
| Vocabulary mismatch, terse queries | multi-query, HyDE, fine-tuned embeddings |
| Q4-style misses on specific-vs-general phrasing | step-back |
| C2 tension: precise retrieval vs starved context | parent-document / small-to-big |
| Joins across documents; "across the corpus" questions | multi-hop; GraphRAG if recurring |
| Weak evidence answered anyway | corrective gate + refusal path |
| Exploratory research tasks, unknown hop count | agentic RAG (with termination + ACL invariants in writing) |
| Domain jargon sinks recall | fine-tuned embeddings (+ hybrid, ch. 6) |

The table's quiet message is the chapter's: **patterns are repairs, and repairs are selected by diagnosis.** A team that adopts HyDE because a benchmark blog adored it is prescribing before examining; the failing-query log, stratified chapter-8 style, is the examination.

## The one idea

Advanced RAG is the base specification under local transformation: rewrite the query side of the similarity contract, decouple what you index from what you show, add evaluative and iterative control flow to Machine Q (paying liveness and safety their fees), or enrich `f` into graphs and fine-tuned geometry — each delta selected by which named failure it repairs and priced by which ledger it perturbs. Long context relocates the boundary between choosing and holding; it does not repeal a single clause of the spec.

## Interview lens

- **"How do you handle follow-up questions in conversational RAG?"** Condensation rewrite before embedding, with history; log `q` and `q'`; note the new debugging stage it introduces. Concrete elliptical example ("and for Mumbai?") makes the answer land.
- **"What is HyDE / why would it work?"** Chapter 4's asymmetry clause: passages resemble passages; embed a hypothetical passage instead of the question. Then the caveat (steering by a guess) — pattern + mechanism + failure mode is the full-credit format.
- **"When would you use agentic RAG / GraphRAG?"** By symptom, not enthusiasm: multi-hop joins and corpus-global aggregation respectively; then volunteer the costs (latency/error compounding + termination spec; ingestion complexity + extraction QA). Interviewers probe these patterns precisely to see whether you reach for them reluctantly.
- **"Does long context kill RAG?"** The clause-by-clause answer of §11.5, ending with "retrieval chooses, context holds." It demonstrates spec-thinking on a question most candidates answer with a hot take.

---

*Next: [Chapter 12 — The Interview Chapter](12-interview-qa.md)*
