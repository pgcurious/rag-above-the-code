# Chapter 1: The Problem, Specified

> "Writing is nature's way of letting you know how sloppy your thinking is." — Dick Guindon, quoted endlessly and approvingly by Leslie Lamport

Before we retrieve a single document, we owe ourselves an answer to a question almost no RAG tutorial asks: **what, precisely, is broken about a plain LLM, and what, precisely, are we promising to fix?** Until we write that down, we cannot know whether RAG is the right fix, whether our system works, or what "works" even means. You cannot be wrong until you say what right means — which also means you cannot be *right* until then, except by accident.

## 1.1 The closed-book exam

A large language model answering from its parameters is a brilliant student in a **closed-book exam**. Everything it knows was compressed into its weights during training — a long, expensive cramming session that ended on a fixed date. Inside the exam hall it has no shelf, no notes, no way to check. It has only what survived the compression.

State that honestly and three failure classes follow *by logical necessity*, not by experiment:

1. **Private knowledge.** Your bank's loan-approval policy, your company's leave rules, your codebase. These were never in the training data. The student cannot recall what it never studied. No amount of model quality fixes this — it is an information-theoretic impossibility, not a capability gap.

2. **Fresh knowledge.** The cramming ended at the knowledge cutoff. Yesterday's RBI circular, this morning's incident postmortem — the student was already sealed in the exam hall when they were published.

3. **Long-tail knowledge.** Compression is lossy, and it is lossy *non-uniformly*: facts seen millions of times survive; facts seen twice blur. Ask about Einstein and recall is sharp; ask about clause 14.3(b) of a 2019 vendor contract and the student reconstructs something *plausible* from the residue.

That word — plausible — deserves a full stop. ⏹

## 1.2 Hallucination is not a bug in the model

Here is the reframe this chapter exists to deliver: **a hallucinating LLM is not malfunctioning.** The model is a sampler from a probability distribution over next tokens, conditioned on context. Its specification — the real one, the one it was trained against — is *produce a continuation that resembles continuations seen in training*. It satisfies that specification flawlessly when it invents a convincing-but-nonexistent policy clause. Fluent invention **is the specified behavior**.

The bug is in the specification *you* wrote in your head: you specified "the model states facts," when the actual contract is "the model states likelihoods." Lamport's whole career is a warning about exactly this — the most expensive bugs live in the gap between the system's real specification and the one you assumed. Hallucination is that gap, industrialized.

So the engineering problem is not "make the model stop lying" — you do not have access to its weights, and even its makers cannot fully specify its behavior. The problem is: **change the system around the model so that the model's real contract becomes sufficient.** If the model is good at fluent continuation of provided text, then provide the text.

This is the open-book exam. The student's job collapses from *recall the world* to *read these three pages and synthesize an answer* — a task LLMs are spectacularly good at, because conditioning on context is the one thing the architecture actually does.

## 1.3 The alternatives, dismissed precisely

Three other fixes are routinely proposed. Each fails a specific clause of the spec we are about to write — which is *why* the spec must be written: it is the instrument that dismisses them.

**Retraining** moves the cutoff but does not remove it; knowledge freshness becomes a function of training cadence (months) and cost (immense). Fails freshness and private-knowledge economics.

**Fine-tuning** is the perennial interview trap. Fine-tuning reliably teaches *form* — style, vocabulary, output structure, domain reasoning patterns. It unreliably teaches *facts*: new facts are smeared into weights, compete with old ones, and emerge without provenance. Worse, three operational clauses are unsatisfiable in principle: you cannot **delete** a fact from weights (right-to-be-forgotten, leaked PII), you cannot **restrict** a fact to authorized users (the weights answer everyone), and you cannot **cite** a weight. Fine-tuning is a legitimate tool — chapter 12 gives the "when fine-tuning, when RAG, when both" answer in interview form — but it is not a knowledge store.

**Long context** ("just paste the whole corpus") fails arithmetic. Two million documents do not fit; even one thousand fit but cost per-query money and latency, and the model demonstrably does not attend uniformly to a million tokens (chapter 7's *lost in the middle*). And it still answers everyone everything: no access control. Long context is a genuine force — chapter 11 treats the "is RAG dead?" question with respect — but it changes *how much* you retrieve, not *whether* you retrieve.

## 1.4 The specification

Now we write the contract. This is the most important page in the book; every later chapter is the engineering of one clause, and every production failure you will ever debug is the violation of one clause.

**Given:** a corpus `K` of documents (each with content, metadata, permissions, and a modification history); a user `u`; a query `q`; a staleness bound `Δ`.

**The system shall produce an answer `A` and evidence set `E` such that:**

| Clause | Name | Statement |
|--------|------|-----------|
| **S1** | Faithfulness | Every factual claim in `A` is entailed by `E`. |
| **S2** | Provenance | Every claim in `A` carries a citation resolving to a member of `E`, and every member of `E` resolves to a live location in `K`. |
| **S3** | Honest refusal | If `K` contains insufficient evidence to answer `q`, then `A` says so. Refusal is a *correct output*, not an error state. |
| **S4** | Authorization | `E ⊆ visible(K, u)`. The system must not leak, through retrieval, a document `u` cannot open — nor through an answer synthesized from it. |
| **S5** | Freshness | `E` reflects the state of `K` as of no more than `Δ` ago. |

And one clause about what the spec deliberately does **not** say:

> **Non-clause.** The specification does not say "`A` is true." It says `A` is faithful *to the corpus*. RAG converts the unanswerable question "is the model telling the truth?" into the engineerable question "is the answer entailed by these documents — and are these documents right?" The corpus becomes an **axiom system**: the system reasons soundly *from* it, never *about* it. Feed it a wrong policy document and you will receive a beautifully cited, perfectly faithful, wrong answer. Euclid built two thousand years of correct geometry on five axioms; change the fifth, and the same sound reasoning yields a different geometry. Corpus curation is choosing your axioms — which is why chapter 10 treats it as a first-class production concern, not a data-cleaning chore.

A court stenographer, not a witness: that is the posture S1 demands from the generator. The stenographer's transcript is judged by fidelity to what was said in the room — *was it said?* — never by whether the witness was honest. Keep the two judgments separate in your head; conflating them is the root of half of all RAG confusion.

## 1.5 The shape of the solution

The spec mentions no architecture, and that is proper — a specification says *what*, never *how*. But the clauses force the architecture's outline. S5 (freshness) with a corpus too large to scan per-query forces **precomputation**: an index built ahead of time. S1+S2 force a **selection step**: evidence must be identified before generation so it can be cited. S4 forces selection to be **permission-aware**. What remains is two cooperating processes:

```
offline:  corpus  ──chunk──▶ pieces ──embed──▶ vectors ──▶ INDEX
online:   query ──embed──▶ search(INDEX) ──▶ evidence ──assemble──▶ LLM ──▶ answer + citations
```

Two machines, one shared variable. That structure — and the treaty that keeps the two machines honest with each other — is chapter 2.

## Predict → Run → Reconcile

No code yet; the instrument this time is a chatbot. Take any LLM chat *without* retrieval enabled. Ask it three questions: (a) one stable public fact ("what is the Paxos algorithm?"), (b) one post-cutoff fact ("who won yesterday's match?"), (c) one private fact ("what is my company's notice-period policy?"). **Predict, in writing, not whether it fails — but *how*:** refusal, hedge, or confident confabulation. Most engineers predict refusal for (c). Run it. Reconcile: what you usually get is a fluent, generic, plausible HR policy — the closed-book student reconstructing from residue. That texture of failure — *confident, fluent, generic* — is what S1–S3 exist to abolish, and you should learn to recognize it on sight, because you will be hunting it in production for years.

## The one idea

An LLM's real contract is *plausible continuation*, not *truth*; hallucination is your spec bug, not its malfunction. RAG re-architects the system so the model's real contract suffices: five clauses — faithful, cited, honest, authorized, fresh — against a corpus that serves as the axiom set.

## Interview lens

- **"What is RAG and why use it over fine-tuning?"** Strong answers run on clauses, not vibes: fine-tuning cannot delete facts, cannot scope facts per-user (S4), cannot cite (S2), and goes stale (S5); it teaches form, not facts. Then the senior move — say when fine-tuning *is* right (style, domain reasoning, structured output), and that real systems often do both.
- **"What does RAG actually guarantee?"** Faithfulness to the corpus, not truth. Saying "RAG prevents hallucination" is junior; "RAG reduces unsupported claims to corpus-entailed claims, and shifts the trust problem to corpus quality" is the answer of someone who has been burned.
- **"When is RAG the wrong tool?"** When the failing queries need reasoning or computation rather than knowledge; when the corpus is small and static enough to pin in the prompt; when latency budgets cannot afford retrieval. A spec exists to tell you when *not* to build the system.

---

*Next: [Chapter 2 — Two State Machines](02-two-state-machines.md)*
