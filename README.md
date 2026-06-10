# RAG Above the Code

*A book about Retrieval-Augmented Generation in the spirit of Leslie Lamport: specify the system before you wire it.*

> "Coding is to programming what typing is to writing." — Leslie Lamport

Most RAG tutorials are wiring courses. Import this framework, call that loader, chain these objects — plumbing, presented as if plumbing were the subject. Then the system ships, answers confidently from a stale index, misses documents that are sitting right there in the corpus, and nobody can say *which part* failed, because nobody ever said what each part was supposed to do.

This book teaches RAG the way Lamport teaches everything: **write down what the system is supposed to do, precisely, before touching the machinery.** Every chapter states a contract first — what chunking must preserve, what an embedding actually guarantees, what "the right documents" means mathematically — and only then shows the code. The code is one dependency-free Python file you can read in an evening (~800 lines, a third of which is a toy corpus and runnable chapter demos): not a framework, an *executable specification*. When you later meet LangChain or LlamaIndex or a vector database, you will recognize every component, because you will have specified and built each one.

It is the second volume of a series. The first, [Python Above the Code](https://github.com/pgcurious/python-above-the-code), taught Python as state machines, specifications, and invariants. This volume assumes you can read Python and applies the same three instruments to a system that is currently being built badly, at scale, across the entire industry.

## The premise

Three Lamport ideas organize the whole book:

1. **RAG is two state machines sharing one variable.** An offline machine turns a corpus into an index; an online machine turns a question into a grounded answer. The shared variable is the index, and the single most important invariant in the field — `index = f(corpus)` — is a statement about how the two machines stay consistent. Staleness, the most common production failure, is precisely the violation of that invariant.

2. **Every component is a contract, and most RAG bugs are unread contracts.** An embedding model does not promise to understand negation. Approximate search does not promise to return the true top-k. A chunker cannot promise both coverage and self-containedness. None of this is hidden — it just is not written down in the tutorials. We write it down.

3. **You cannot debug what you never specified.** "The bot gives bad answers" is not a bug report; it is a confession that no one defined *good*. Once each stage has a contract, debugging becomes bisection: find the first stage whose output violates its contract. Chapter 9 turns this into an algorithm, and chapter 12 turns it into interview answers.

## Who this is for

You can read Python and you have called an LLM API. Perhaps you have even shipped a RAG prototype that demoed beautifully and then embarrassed you in production. You suspect — correctly — that `pip install langchain` did not make you a retrieval engineer, the same way owning a piano does not make you a pianist.

It is also, deliberately, for engineers preparing for **AI system design interviews**. Every chapter ends with an *Interview lens* — the two or three questions interviewers actually derive from that chapter's material — and chapter 12 is a full interview playbook: rapid-fire conceptual questions, four design scenarios worked end to end, debugging drills, and trade-off arguments, all answered in the vocabulary the book builds.

## Contents

| # | Chapter | The one idea |
|---|---------|--------------|
| 0 | [Preface: Wiring Is Not Engineering](book/00-preface.md) | Why RAG needs blueprints, not better plumbing |
| 1 | [The Problem, Specified](book/01-the-problem-specified.md) | What RAG promises precisely — and why an LLM alone cannot keep that promise |
| 2 | [Two State Machines](book/02-two-state-machines.md) | Ingestion and query are separate machines; `index = f(corpus)` is the treaty between them |
| 3 | [Chunking: The Partition Contract](book/03-chunking.md) | Coverage and self-containedness — two invariants no chunker fully satisfies at once |
| 4 | [Embeddings: Meaning as Geometry](book/04-embeddings.md) | The similarity contract — what it guarantees, and what it silently does not |
| 5 | [Retrieval: Top-k and Its Approximations](book/05-retrieval.md) | ANN is a deliberate spec violation, and recall is the measure of the sin |
| 6 | [Hybrid Search and Reranking](book/06-hybrid-and-reranking.md) | Two judges that fail differently, then an expensive judge for the shortlist |
| 7 | [The Prompt Is a Function](book/07-the-prompt-is-a-function.md) | Augmentation as deterministic assembly under a token budget, with citations as proof obligations |
| 8 | [Evaluation: Model-Checking the Pipeline](book/08-evaluation.md) | Recall@k, MRR, faithfulness — you cannot test what you never specified |
| 9 | [Failure Modes: Debugging by Invariant](book/09-failure-modes.md) | Every production RAG bug is a named invariant, violated; debugging is bisection |
| 10 | [Production: The Architect's View](book/10-production.md) | Freshness SLAs, the ACL invariant, blue-green reindexing, and the price of consistency |
| 11 | [Advanced Patterns as Spec Transformations](book/11-advanced-patterns.md) | Query rewriting, parent-document, agentic RAG, GraphRAG — deltas on the base spec, not magic |
| 12 | [The Interview Chapter](book/12-interview-qa.md) | The whole book, compressed into the answers interviewers are listening for |

## The code

One small library, built chapter by chapter, standard library only — no API keys, no downloads, runs anywhere Python 3.10+ runs:

- [`code/rag.py`](code/rag.py) — the executable specification: chunker, embedder, exact and approximate indexes, BM25, reciprocal-rank fusion, prompt builder, and an extractive answerer that is *provably* faithful (and chapter 7 explains why your LLM is not).
- [`code/eval.py`](code/eval.py) — a miniature evaluation harness: recall@k, MRR, a golden set, and an experiment loop that measures what a chunk-size change actually does.
- [`code/test_invariants.py`](code/test_invariants.py) — the book's invariants as pytest tests. The chunker's coverage invariant, the index's spec-compliance, the prompt builder's budget — each one executable.

```
python code/rag.py        # run the full pipeline end to end on a tiny corpus
python code/eval.py       # run the evaluation harness and an A/B chunking experiment
pip install -r requirements-dev.txt && pytest code/   # run the invariants
```

The embedder inside is deliberately primitive — hashed character n-grams, no neural network — and the book is honest about exactly which contract it satisfies and which it fakes. That gap *is* chapter 4. Swapping in a real embedding model changes one class and zero invariants; that is the point of specifying.

## How to read this book: Predict → Run → Reconcile

The method of volume 1, unchanged, because it works:

1. **Predict.** Before running any code, write down what you expect — which chunk will rank first, what recall will be, which invariant will fail.
2. **Run.** Execute it.
3. **Reconcile.** When reality disagrees with you, that gap is the lesson. A wrong prediction about an embedding's behavior teaches you more about embeddings than ten blog posts, because it is *your* model of the system that just failed, not a stranger's.

A prediction costs thirty seconds. Skipping it costs the chapter.

## Sources and inspiration

The method is Leslie Lamport's — 2013 Turing Award laureate, author of LaTeX, TLA+, Paxos, and the happens-before relation. Start here when you outgrow this book:

- *Who Builds a House Without Drawing Blueprints?* — Lamport, CACM, 2015
- *Thinking Above the Code* — Lamport, talk, 2014
- *Computation and State Machines* — Lamport, 2008
- *Time, Clocks, and the Ordering of Events in a Distributed System* — Lamport, 1978 — read it, then reread chapter 2 of this book
- On the RAG side: Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020); Robertson & Zaragoza on BM25; Malkov & Yashunin on HNSW; Liu et al., *Lost in the Middle* (2023)

This is an independent work, not affiliated with or endorsed by Leslie Lamport.

## License

Text: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Code: MIT. See [LICENSE](LICENSE).

---

*Written by Pradipta Gure. Volume 2 of the "Above the Code" series — built on the conviction that thinking is a teachable skill.*
