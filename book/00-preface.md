# Preface: Wiring Is Not Engineering

Every engineer who has shipped a RAG system tells the same story, and it has the same shape as a horror film. The demo was magnificent. Ten documents, a vector database from a quickstart guide, a prompt that said *answer using the context below* — and it worked. Leadership saw it answer three questions correctly and approved the rollout. Then production arrived: two million documents instead of ten, questions phrased by people who had never read the documentation, a corpus that changed nightly. The system kept running — no exceptions, no error logs, dashboards green — and it kept being *wrong*. Confidently, fluently, citation-free wrong. And when someone finally asked "which part is broken?", the room went quiet, because the system had seven parts and nobody had ever said what any of them was supposed to do.

Leslie Lamport has a question he asks rooms full of professional engineers:

> "Who builds a house without drawing blueprints?"

Nobody raises a hand. Then he asks how many wrote down what their system was supposed to do before building it. Silence. Volume 1 of this series applied that discipline to Python programs. This volume applies it to the most blueprint-starved corner of modern software: Retrieval-Augmented Generation.

## Why RAG, specifically, punishes the unspecified

In ordinary software, an unspecified system at least has the decency to crash. A null pointer throws; a stack trace points somewhere; the failure announces itself and names a suspect. RAG offers no such courtesy. A RAG pipeline is a composition of *probabilistic* components — a chunker that guesses where meaning ends, an embedding model that guesses what similarity means, a search that guesses which neighbors matter, a language model that guesses the next word. When a guess goes wrong, nothing throws. The pipeline completes successfully and hands the user a wrong answer with perfect grammar.

This means the discipline that keeps deterministic software honest — let it crash, read the trace, fix the line — is structurally unavailable to you. The failure does not localize itself, so *you* must build the localization, and you can only do that one way: by writing down, for every stage, what that stage is supposed to do — its contract — and then measuring whether it did. Lamport again:

> "Thinking doesn't guarantee that you won't make mistakes. But not thinking guarantees that you will."

The entire modern apparatus of RAG evaluation — recall@k, faithfulness scores, golden datasets — is nothing more than this old idea wearing new clothes: **specifications, made executable.** That is the thesis of this book. Wiring is to RAG engineering what typing is to writing: necessary, trivial, and not the subject.

## What this book is

Each chapter takes one stage of the pipeline and does three things in a fixed order. First, it states the **contract** — what this stage promises, in precise but ordinary language, occasionally with a little mathematics. Second, it states the **invariants** — what must remain true, and (more interesting) which desirable properties are *impossible* to satisfy simultaneously, because RAG is full of honest trade-offs that tutorials present as settings. Third, it shows **code**: a small, dependency-free Python implementation you can run, break, and instrument. The code accumulates across chapters into [`code/rag.py`](../code/rag.py) — about eight hundred lines, a third of them a toy corpus and runnable chapter demos, that constitute a complete, working, *legible* RAG system. Not a framework. An executable specification.

The embedding model inside it is a deliberate fraud, and the book says so loudly: it is a hashed n-gram vectorizer, satisfying the *interface* of a real embedding model while honoring a much weaker contract. Chapter 4 is largely about that gap — about reading the fine print of contracts you have been assuming. Swapping in a real model changes one class and zero invariants. That is what specifying buys you.

## What this book is not

It is not a framework tutorial; the frameworks rename their abstractions more often than this book will be revised. It is not a survey of papers. It is not neutral about quality: it takes positions (pre-filter, never post-filter; refusal is a feature; eval before scale) and argues them. And it is not a substitute for volume 1's foundations — state machines, specifications, invariants — though it re-derives what it needs.

## For the interview reader

A confession: this book has a second audience, and it is openly acknowledged. The questions asked in AI system design interviews — *why not just fine-tune? how do you pick chunk size? what is recall@k? your retrieval looks fine but answers are bad: debug it* — are, almost verbatim, the contracts and invariants of chapters 1 through 11. So every chapter ends with an **Interview lens**: the questions interviewers derive from that chapter's material, and the shape of a strong answer. Chapter 12 assembles the whole apparatus into a playbook — forty rapid-fire questions, four design scenarios worked end to end, debugging drills, trade-off arguments. If you are interviewing next week, read chapters 1, 2, 9, and 12. If you are interviewing next month, read the book.

## How to work: Predict, Run, Reconcile

The method of volume 1, unchanged:

1. **Predict** — before running any code, write down what you expect: which chunk ranks first, what recall@5 will be, which test fails.
2. **Run** — execute it.
3. **Reconcile** — when reality disagrees, stop. The gap between your prediction and the system's behavior is a precise map of the gap in your mental model of retrieval. Close it before moving on.

This matters *more* here than it did in volume 1, because RAG components are probabilistic and your intuitions about them are almost certainly miscalibrated. Everyone's are. You believe embeddings understand negation. You believe approximate search is basically exact. You believe the model reads the whole context window with uniform attention. Each belief is false, each falsehood costs real systems real failures, and each is best corrected the same way: make a confident prediction, watch it die, and perform the autopsy. Curiosity is not a personality trait; it is what happens when a confident prediction fails. We will manufacture that collision on purpose, chapter after chapter.

You need Python 3.10+, a terminal, an editor, and paper. If you are thinking without writing, you only think you're thinking.

Onward.

---

*Next: [Chapter 1 — The Problem, Specified](01-the-problem-specified.md)*
