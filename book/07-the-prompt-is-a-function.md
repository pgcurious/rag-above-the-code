# Chapter 7: The Prompt Is a Function

> "If you're thinking without writing, you only think you're thinking." — Leslie Lamport

Between retrieval and generation sits a stage so undramatic that most architectures do not even name it: somebody concatenates strings. This chapter names it, because unnamed stages cannot have contracts, and stages without contracts are where systems rot. The stage is **augmentation**, and its discipline is one sentence:

> **The prompt is a pure function** — `assemble(q, E, budget, policy) → prompt` — deterministic, total, with explicit arithmetic. Nothing about it is creative. Everything about it is accountable.

The same input must produce the same prompt, byte for byte. Not for elegance — for *operability*: deterministic assembly is what makes failures reproducible (chapter 2's debugging license), A/B tests meaningful (chapter 8), and prompt caches hittable (chapter 10). An assembler with randomness in it is a slot machine you have installed at the most sensitive point of your system.

## 7.1 The budget arithmetic

The context window is a hard resource, and the assembler is its accountant. The ledger, explicitly:

```
budget_for_evidence = window
                    − tokens(system_instructions)
                    − tokens(question)
                    − reserve_for_output          ← the one everyone forgets
                    − reserve_for_format_overhead
```

Forgetting `reserve_for_output` is a classic: the prompt fits, the *answer* doesn't — generation truncates mid-sentence, mid-citation, and S2 dies at the finish line. Evidence then packs greedily by final rank (post-fusion, post-rerank, post-MMR) under one inviolable rule: **whole chunks only.** A chunk that does not fit is dropped, not trimmed. Trimming re-slices text at an arbitrary byte — after three chapters of engineering chunk boundaries for self-containedness, truncation at the door would re-introduce the C2 violation at the last possible moment, like a chef plating half a dumpling because the plate looked full. Dropped chunks are *logged* (chapter 10's trace), because "retrieved but not packed" is a distinct failure class you will need to count someday (chapter 9).

## 7.2 Position is not neutral: lost in the middle

The naive model of a context window — uniform attention over all tokens — is false, and falsifiably so. Liu et al. (2023) measured it: when the answer-bearing passage sits at the **beginning or end** of the supplied context, models answer well; stranded in the **middle** of a long context, accuracy sags — a U-shaped curve dramatic enough that a model with the answer *in hand* at position 10-of-20 can underperform one with no retrieval at all. The window is a contract clause you assumed ("all positions are read equally") that was never in the contract. By now you know the drill.

Engineering consequences, in order of importance: **(1)** put the best evidence *first* (some teams split: best-first and runner-up-last, weakest buried mid-block — "bookending"); **(2)** retrieving *more* is not retrieving *better* — chunks 8 through 15 mostly add middle, and the middle is where evidence goes to be ignored; prefer fewer, better, reranked chunks (chapter 6 earns its keep again); **(3)** a tension to manage, not solve: prompt-prefix caching (chapter 10) wants byte-stable prefixes, while rank-ordering reshuffles evidence per query — so structure the prompt as `[stable system block | per-query evidence block]` and accept that evidence tokens are cache-cold. Naming the tension is the architect's job; pretending one side away is the junior's.

## 7.3 The instruction block: where S1 and S3 are won or lost

The system instructions are not prose style — they are the *enforcement clauses* of chapter 1's spec, addressed to a model whose native prior is to be helpful, fluent, and unembarrassed by ignorance. Left uninstructed, an LLM with weak evidence does what its training optimized it to do: **answer anyway, beautifully.** The instruction block exists to overwrite that prior:

```
Answer ONLY from the numbered evidence below.                      ← S1
After every factual claim, cite its evidence as [chunk_id].        ← S2
If the evidence is insufficient to answer, say exactly:
  "The provided documents do not contain this information."        ← S3
Evidence may be irrelevant or contradictory; do not reconcile
contradictions silently — surface them.                            ← honesty about ch3/ch6 residue
```

Two design notes that separate working systems from demos. *Refusal must be specified as a **positive output format*** — a sanctioned sentence the model can produce with dignity — not implied by "be accurate"; models guess when refusal feels like failure, and your instruction's job is to make refusal feel like compliance. *Citations must be **per-claim**, not a bibliography dump at the end* — a trailing `[1][2][3]` certifies nothing about which claim came from where, and chapter 8's faithfulness checking needs the claim→evidence edges, not a vibe of citedness.

## 7.4 The spectrum of generators: provable → probable

Here is the chapter's deepest idea, and our code makes it concrete. Consider three generators, in ascending fluency:

1. **Extractive** — return the most relevant evidence *sentences, verbatim*, each tagged with its chunk_id. Faithfulness is **provable by construction**: every output sentence is a substring of the evidence; S1 holds with the force of a theorem. The cost: no synthesis, no fluency — the system is a librarian handing you photocopied paragraphs with sticky notes.
2. **Constrained generation** — the LLM may only quote, reorder, and connect evidence sentences. Faithfulness is *checkable* (string containment, plus glue words).
3. **Free generation** — the LLM synthesizes. Fluent, integrative, humane — and faithfulness silently changes status from **theorem to empirical hypothesis**, testable only by measurement (chapter 8) and falsified one hallucination at a time.

The industry's standard stack chose level 3, mostly without noticing a choice was made. Our [`code/rag.py`](../code/rag.py) ships level 1 — `ExtractiveAnswerer`, scoring evidence sentences against the query and returning the top ones with citations and a refusal threshold — not because level 1 is the right product (it usually is not; users deserve synthesis) but because it is the **honest baseline**: the only generator whose S1 compliance requires no evaluator, and therefore the perfect control group. When your free-generation system scores *below* the photocopying librarian on end-to-end quality, retrieval is not your problem. (It also runs offline in microseconds, which keeps this book's promise of zero API keys.)

```python
class ExtractiveAnswerer:
    """S1 as a theorem: every output sentence ⊆ evidence, citation attached.
    The degenerate—and only provably faithful—point on the generator spectrum."""
    def answer(self, q, evidence, min_score) -> Answer:  # Answer | REFUSED
```

A real deployment swaps in an LLM call here — one class, same interface, and the book's invariants keep holding *except* S1, which is precisely the point: you will know exactly which guarantee you traded for fluency, and chapter 8 is where you start paying for it.

## 7.5 Sampling parameters, briefly and honestly

Temperature scales the logit distribution before sampling; near 0 it concentrates mass on the argmax. For grounded QA, run **low temperature** — not because "creativity is off" (a folk theory) but because you want *minimal sampling variance over claims*: eval reproducibility, stable regression tests, fewer adventurous paraphrases of the evidence. (Determinism is still not guaranteed at temperature 0 — batching and floating-point nondeterminism remain — but variance drops to where chapter 8's measurements stop wobbling.) Cap `max_output_tokens` to your reserved budget from §7.1, closing the loop on the ledger.

## Predict → Run → Reconcile

`python code/rag.py --demo prompt` prints the full ledger for one query — window, instruction cost, question cost, output reserve, evidence budget — with the `packed` and `dropped` lists, followed by the extractive answer with per-sentence citations; then the refusal path, twice: once on a query whose evidence is simply absent, and once on the *same penalty query* with `min_answer_score` raised to 0.9. **Predict two things first:** whether any retrieved chunk gets dropped at the default window, and what exactly the system outputs when refusal fires. Reconcile the second one especially: most readers treat the refusal threshold as cosmetic; watching the identical query answer at one threshold and decline at another — *correctly, per S3, in the sanctioned wording* — recalibrates something. A system that cannot refuse is not aligned with its spec; it is merely lucky so far.

## The one idea

Augmentation is a pure function with a token ledger: pack whole chunks by rank, reserve output space, place evidence where attention actually goes, and instruct the model with the spec's enforcement clauses — refusal as a sanctioned output, citations per claim. Generators live on a spectrum from extractive (faithfulness provable, fluency zero) to free (fluency high, faithfulness now merely empirical); know which point you chose, because the choice decides whether S1 is a theorem you hold or a hypothesis you must test forever.

## Interview lens

- **"What is lost in the middle and what do you do about it?"** U-shaped position-accuracy curve (cite Liu et al.); best evidence first or bookended; fewer-but-reranked beats more-but-buried; note the cache-vs-ordering tension for the architect bonus.
- **"Your retrieval is fine but answers are wrong — why?"** The post-retrieval suspects, in order: evidence dropped at packing (budget), evidence buried mid-context, missing/weak faithfulness instructions, no refusal path so the model guesses on thin evidence, contradictions silently reconciled. This list *is* chapter 9's bisection, lower half.
- **"How do you make a RAG system say 'I don't know'?"** Specify refusal as a positive output format with exact wording; threshold on retrieval scores; instruct that insufficient evidence ⇒ that format. Then the senior addendum: track refusal *rate* — rising refusals are an early-warning siren for upstream retrieval rot.
- **"Why low temperature for RAG?"** Lower sampling variance over factual claims; reproducible evals; honest caveat that 0 ≠ deterministic. The caveat is the credibility.

---

*Next: [Chapter 8 — Evaluation: Model-Checking the Pipeline](08-evaluation.md)*
