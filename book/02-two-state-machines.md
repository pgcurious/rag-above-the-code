# Chapter 2: Two State Machines

> "Every system is a state machine. The question is only whether you know its states." — the working motto of volume 1, distilled from Lamport's *Computation and State Machines*

Ask an engineer to draw their RAG system and you get the famous horizontal pipeline: document → chunks → embeddings → vector DB → retrieval → prompt → LLM → answer. One arrow, left to right. The diagram is not wrong; it is worse than wrong — it is *misleading at the exact point where production systems die*. It draws as one process what is actually **two processes running on different clocks, sharing one variable.** Lamport spent a career teaching us what happens when two processes share a variable and nobody writes down the rules. Let us write down the rules.

## 2.1 The ingestion machine and the query machine

**Machine I (ingestion)** runs *offline*, on the corpus's clock — it wakes when documents are born, edited, or deleted.

```
state:  (corpus_version, index)

ADD(d):     index ← index ∪ embed(chunk(d))
UPDATE(d):  index ← (index ∖ entries(d)) ∪ embed(chunk(d))
DELETE(d):  index ← index ∖ entries(d)
```

**Machine Q (query)** runs *online*, on the user's clock, under an SLA measured in milliseconds. Each query is one run through five states:

```
RECEIVED(q, u)
  ──embed──▶ ENCODED(v)
  ──search──▶ RETRIEVED(E)          E = top-k evidence, filtered by visible(K, u)
  ──assemble──▶ ASSEMBLED(prompt)   evidence packed under a token budget
  ──generate──▶ ANSWERED(A, citations) | REFUSED(reason)
```

Note that `REFUSED` is a terminal state of the machine, drawn on the diagram with the same ink as `ANSWERED`. Systems that never drew it never implement it — that is S3 (honest refusal) dying at the whiteboard stage, before a line of code was written. What is not in the state machine will not be in the product.

A kitchen that cooks to order does not also butcher to order. Every working restaurant since the invention of the restaurant has split itself into *mise en place* — the morning hours of chopping, stock-making, portioning — and *service*, when orders arrive and plates must leave in twelve minutes. The two phases run on different clocks, tolerate different failures (a ruined morning stock is an annoyance; a stalled service is a catastrophe), and meet only through the prepared shelf. Machine I is mise en place. Machine Q is service. The index is the shelf — and almost everything that goes wrong in production RAG is, in kitchen terms, *the shelf not holding what the menu promises*.

## 2.2 The treaty: `index = f(corpus)`

The two machines are strangers — different code, different deploy cadence, different teams, different clocks. They cooperate only through the index. So the entire integrity of the system reduces to one invariant, which deserves a box:

> **INDEX-CONSISTENCY.** At all times, `index = f(corpus)`, where `f = embed ∘ chunk` is a *pure, deterministic function* fixed by configuration: chunking parameters, embedding model identity and version, normalization choices.

Read it the way Lamport reads invariants — as a statement that must survive *every* transition, not a wish. Three consequences fall out immediately, and each one is a production incident you will eventually meet:

**Consequence 1 — staleness is a quantity, not a feeling.** The corpus changes at time `t`; the index reflects it at `t + δ`. During `δ`, the invariant is violated and the system can faithfully cite a document that no longer says that. Define `Δ = max acceptable δ` and you have converted "the bot is sometimes out of date" into an engineering parameter — a **freshness SLA** — which clause S5 demanded all along. (How to buy small `Δ`, and what it costs: chapter 10.)

**Consequence 2 — `f` is versioned, and mixing versions is corruption.** The embedding model is *part of `f`*. Upgrade it — even a "minor" version — and vectors from the new model live in a different geometry than vectors from the old. Cosine similarity between vectors of two different models is **numerically computable and semantically meaningless**: search returns garbage with full confidence, no errors thrown. The discipline: the index must record the version of `f` that built it; changing `f` means rebuilding, not patching. This single sentence prevents a famous genre of outage.

**Consequence 3 — determinism is your debugging license.** If `f` is pure, then `build(corpus)` twice yields the same index, and a retrieval bug can be *reproduced*. Every nondeterminism that creeps into `f` — an embedding API that returns slightly different floats across calls, ingestion order leaking into chunk IDs, a race in parallel chunking — silently revokes that license. You cannot bisect what you cannot reproduce.

## 2.3 UPDATE is not ADD, and DELETE is the hard one

Tutorials implement `ADD` and stop, because demos only ever add. Production corpora *churn*, and the churn operations carry the invariant's real weight.

`UPDATE` must be **replace, not append**: remove every index entry derived from the old version, then insert the new. Implementations that only append leave both versions retrievable — the system then cites the 2021 policy and the 2024 policy with equal confidence, and the generator, given contradictory evidence, picks one. (Predict which. Reconcile: you cannot, and that is the point — you have left correctness to a sampler.) The standard mechanics: every index entry carries its source `doc_id` + content hash; an update tombstones-or-deletes by `doc_id` before inserting.

`DELETE` is where S4 (authorization) and the law arrive. When a document is deleted — an employee exits, a contract expires, a GDPR request lands — every derived artifact must die with it: chunks, vectors, *and cached answers that quoted it* (the cache, chapter 10, is a second index with its own staleness). Note the asymmetry with fine-tuning from chapter 1: here deletion is *possible*, merely easy to forget. In weights it was impossible. This operational difference is most of why RAG owns enterprise knowledge.

## 2.4 Two machines, Lamport's questions

The moment you see two processes sharing a variable, every question from *Time, Clocks, and the Ordering of Events* applies — not by analogy, but literally:

- **Visibility:** after Machine I commits an update, *when* does a query on Machine Q first see it? (Answer: after the index's own replication/refresh lag — vector DBs are eventually consistent systems wearing a search costume.)
- **Ordering:** if document v2 arrives while a query is mid-flight holding v1 chunks, what does the user get? (Answer: a consistent-as-of-retrieval-time answer. Decide whether that is acceptable and *write it down*; that is a consistency model, chosen rather than suffered.)
- **Atomicity:** a 40-chunk document updated non-atomically can be retrieved *half old, half new* — a state of the index corresponding to **no state of the corpus that ever existed**. The invariant demands per-document atomic swaps.

You do not need Paxos to run a vector database. You need Paxos's *posture*: name the shared state, name the legal transitions, and treat every "it's probably fine" as a theorem you have not proved.

## 2.5 The code

From [`code/rag.py`](../code/rag.py) — the two machines as two functions, the treaty visible in the signature:

```python
def build_index(corpus: list[Document], cfg: Config) -> Index:
    """Machine I, batch form. Pure: same corpus + same cfg ⇒ same index."""

def answer(query: str, index: Index, cfg: Config, user: str = "*") -> Answer:
    """Machine Q. One run: encode → retrieve → assemble → generate|refuse."""
```

And the treaty as an executable test (the full suite is [`code/test_invariants.py`](../code/test_invariants.py)):

```python
def test_index_is_a_pure_function_of_corpus():
    a = build_index(CORPUS, CFG)
    b = build_index(CORPUS, CFG)
    assert a.fingerprint() == b.fingerprint()   # determinism: same f, same input, same index

def test_update_is_replace_not_append():
    idx = build_index(CORPUS, CFG)
    idx.upsert(updated_doc)
    assert not idx.contains_stale_entries(updated_doc.doc_id)
```

## Predict → Run → Reconcile

Run `python code/rag.py` twice and diff the printed index fingerprints. **Predict first:** identical or not? (In our stdlib system: identical — `f` is honestly pure.) Now the transfer question, on paper: list every component in *your* production stack that sits inside `f`, and mark which ones can silently change underneath you — an embedding API model alias (`text-embedding-latest`…), a tokenizer upgrade, a chunker library bump. Each unpinned element is a way for the treaty to break with no diff in your repo. Reconcile that list against your deployment configs. This exercise has found real bugs in real systems the week it was assigned.

## The one idea

RAG is not a pipeline; it is two state machines on different clocks — ingestion and query — cooperating through one shared variable, governed by one treaty: `index = f(corpus)`, with `f` pure and versioned. Staleness, mixed-model corruption, half-updated documents, and unreproducible bugs are not separate mysteries; they are the four ways the treaty breaks.

## Interview lens

- **"Walk me through a RAG architecture."** Do not recite the horizontal pipeline. Say "two planes": an offline ingestion plane and an online query plane meeting at the index — then name the invariant between them and the freshness SLA. You will sound like someone who has operated one, because only operators ever meet the second machine.
- **"How do you handle document updates and deletes?"** Replace-not-append, per-document atomicity, tombstones, cache invalidation as part of delete, and *deletion as a compliance requirement* (the thing fine-tuning could never do).
- **"What happens when you upgrade your embedding model?"** Full reindex — vectors from different models share no geometry. Senior follow-through: blue-green dual index, backfill, shadow-compare retrieval quality, atomic cutover (the mechanics arrive in chapter 10).

---

*Next: [Chapter 3 — Chunking: The Partition Contract](03-chunking.md)*
