# Chapter 3: Chunking: The Partition Contract

> "The hardest part of specifying a system is deciding what to leave out." — Lamport's abstraction discipline, which this chapter applies to the humble act of cutting text

Chunking has a reputation as the boring stage — string-splitting, a chore before the glamorous vector mathematics. The reputation is exactly backwards. Chunking is where your system *decides what a retrievable thought is*. Get it wrong and nothing downstream can recover: the embedding model faithfully embeds fragments of meaning, the index faithfully retrieves the fragments, the generator faithfully synthesizes from fragments — a flawless pipeline, faithful all the way down, built on rubble. In the experience of nearly everyone who has tuned a production RAG system, chunking changes answer quality more than swapping vector databases ever does, and it costs nothing. So we will specify it properly.

## 3.1 Why chunk at all

Two hard constraints force chunking into existence; it is not a stylistic choice.

**The embedding constraint.** Chapter 4's embedding maps a text to a *single* vector — one point summarizing the whole input. Hand it a 60-page credit policy and you get one point that is the centroid of sixty pages: a summary so lossy it matches everything weakly and nothing well. An embedding is a thumbnail; you cannot read a novel from its thumbnail. Retrieval needs inputs small enough that one vector can *mean* them.

**The budget constraint.** Chapter 7's prompt has a token budget. Evidence must arrive in pieces small enough that several can share the context window — you want the five most relevant *passages*, not one barely-relevant *book*.

So: documents must be cut. The only question is the contract the cutting must honor.

## 3.2 The two invariants — and the theorem that you can't have both

A chunker is a function `chunks: Document → [Chunk]`. Two properties make its output *retrievable knowledge* rather than confetti:

> **C1 — Coverage.** Every retrievable fact in the document appears in at least one chunk. Nothing falls between the cuts. (Formally: the union of chunk contents, minus boilerplate, reconstructs the document's assertions.)
>
> **C2 — Self-containedness.** Each chunk is interpretable *alone*. A chunk is retrieved alone, embedded alone, judged alone; whatever context it needs, it must carry.

Now the uncomfortable theorem, which tutorials never state but every practitioner has bled on: **for any bounded chunk size, C1 and C2 cannot both be fully satisfied on real prose.** The proof is one sentence of English: *"He then resigned."* Human text is woven with anaphora — pronouns, "as defined above", "the aforementioned penalty", "in such cases" — threads that refer backward beyond any cut you make. Slice anywhere and some chunk begins mid-thought, its meaning mortgaged to a sentence now living in a different chunk. Make chunks bigger to capture the threads and you erode the embedding constraint (the thumbnail blurs); make them smaller for sharp embeddings and you sever more threads. **Chunking is not a setting; it is a negotiated trade-off between two invariants with a theorem standing between them.** Every "best chunk size?" debate is this negotiation, usually conducted by people who don't know they're negotiating.

## 3.3 The strategies, read as negotiation positions

**Fixed-size with overlap** — cut every `n` tokens, repeat the trailing `o` tokens at the head of the next chunk. The overlap is a *patch on C2*: a severed backward reference within `o` tokens of the cut survives in the successor. Crude, fast, and the right baseline. Overlap buys C2 with index bloat (10–20% duplicate storage) and a new nuisance: near-duplicate chunks competing in the same top-k (deduplication at retrieval, chapter 6).

**Recursive / structure-respecting** — cut at the largest natural boundary that fits: section, then paragraph, then sentence, only then mid-sentence. The insight: *the author already chunked the document*. Headings, paragraphs, list items are the writer's own assertions of where thoughts begin and end; respecting them is free C2. This is the workhorse — our implementation below.

**Format-aware** — markdown headers, HTML sections, code by function/class, tables kept whole (a table sliced horizontally is data destroyed: row 40 means nothing without the header row — C2 again). PDF is its own circle of hell: layout, columns, headers/footers interleaving into the text stream. The rule: parse structure first, chunk within structure.

**Semantic chunking** — embed sentences, cut where consecutive-sentence similarity drops below a threshold; let topic shifts choose the boundaries. Elegant, costlier (embedding calls during *ingestion*), and its win over good recursive chunking is modest on well-structured text — measure on your corpus (chapter 8 builds the harness) before paying for it.

**Contextual enrichment** — prepend to each chunk a breadcrumb of its origin: `[Credit Policy v4 § 7.2 — Penalty Interest]`. Cheap, dramatic C2 repair: the chunk now carries its own context. The LLM-generated variant ("contextual retrieval" — a model writes one situating sentence per chunk) is the same idea with a bigger ingestion bill.

**Parent-document (small-to-big)** — the one genuinely structural move, and a pure specification insight: *the unit of retrieval and the unit of generation never had to be the same object.* C2's tension came from forcing one chunk to serve two masters — be small for sharp embedding, be large for complete context. So split the roles: embed and search **small** chunks (precise matching), but hand the generator each hit's **parent** — the surrounding section (complete context). C1 and C2 stop fighting because each invariant now binds a different object. Cost: a parent-lookup table and fatter prompts. When people say chunking is solved, they usually mean they adopted this.

## 3.4 The numbers everyone asks for

Interviewers and teammates will demand a number. Give them the honest structure instead, then the number. Typical working ranges: **256–512 tokens** for precise-lookup workloads over structured docs (policies, FAQs, API references) and **512–1024** when answers need narrative context (reports, postmortems, design docs) — with overlap **10–20%** of chunk size, structure-respecting cuts, breadcrumbs on, and parent-document retrieval when infrastructure allows. But the senior answer is always the same sentence: *chunk size is an eval-tuned parameter, not a constant* — chapter 8 runs exactly this experiment ([`code/eval.py`](../code/eval.py) sweeps chunk size and prints recall@k per setting), and on your corpus the curve, not a blog post, decides. Memorize ranges for the interview; rerun the sweep for production.

## 3.5 The code

From [`code/rag.py`](../code/rag.py) — recursive, structure-respecting, overlap-patched, breadcrumb-enriched, and *asserting its own invariant*:

```python
SEPARATORS = ["\n\n", "\n", ". "]          # author's boundaries, largest first

def chunk_document(doc: Document, cfg: Config) -> list[Chunk]:
    pieces = _split_recursive(doc.text, cfg.chunk_size, SEPARATORS)
    pieces = _apply_overlap(pieces, cfg.overlap)
    chunks = [
        Chunk(
            doc_id=doc.doc_id,
            chunk_id=f"{doc.doc_id}#{i}",
            text=f"[{doc.title}] {p}" if cfg.breadcrumbs else p,   # C2 repair
            seq=i,
        )
        for i, p in enumerate(pieces)
    ]
    _assert_coverage(doc.text, chunks)      # C1, enforced — not hoped for
    return chunks
```

`_assert_coverage` recomposes the chunks (minus overlap and breadcrumbs) and verifies no document text was dropped — the C1 invariant as a runtime check. It costs microseconds and it has caught real off-by-one splitting bugs in this very codebase; an invariant you do not check is a wish, not an invariant ([`code/test_invariants.py`](../code/test_invariants.py) drives it across edge cases: empty docs, docs shorter than one chunk, docs with no separators at all).

## Predict → Run → Reconcile

The corpus in `rag.py` includes a policy document whose section 7 reads, in part: *"The penalty rate is defined in Schedule B. **It applies from the first missed installment.**"* **Predict:** at `chunk_size=70` with no overlap, what does the chunk holding the bolded sentence contain — and could a retriever or generator, seeing that chunk alone, tell what "It" is? Run `python code/rag.py --demo chunking`. **Reconcile:** the demo prints that chunk under two configurations. Naked, it is the lone sentence `It applies from the first missed installment.` — a fact orphaned from its subject, useless to any reader, human or model, who meets it alone. With `overlap=50` and breadcrumbs on, the same chunk arrives as `'[Retail Loan Policy v4] The penalty rate is defined in Schedule B. It applies from the first missed installment.'` — the antecedent carried across the cut by overlap, the document context carried by the breadcrumb. C2 violated, then repaired twice, in two screenfuls. Thirty seconds; permanent intuition.

## The one idea

Chunking decides what a retrievable thought is, under two invariants — coverage and self-containedness — that bounded chunks cannot both fully satisfy on real prose. Every strategy is a negotiation tactic: overlap patches severed references, structure borrows the author's own boundaries, breadcrumbs make chunks carry their context, and parent-document retrieval dissolves the conflict by letting the retrieval unit and the generation unit be different objects.

## Interview lens

- **"How do you choose chunk size?"** Name the tension first (embedding sharpness vs. context completeness — C1/C2), give working ranges (256–512 lookup, 512–1024 narrative, 10–20% overlap), then land the senior sentence: it is an eval-tuned parameter; describe the sweep you would run. Quoting a single magic number is the junior tell.
- **"What is overlap for?"** Not "safety margin" — say *anaphora repair*: backward references within `o` tokens of a cut survive in the successor chunk. Naming the mechanism is what separates understanding from folklore.
- **"What is parent-document / small-to-big retrieval?"** Decouple retrieval unit from generation unit: search small for precision, generate from big for context. Mention the cost (lookup table, larger prompts) — costs are how interviewers detect practitioners.
- **"How do you chunk tables / code / PDFs?"** Structure first, cut within structure, never slice a table from its header. PDF: extract layout before text. One war story here is worth three definitions.

---

*Next: [Chapter 4 — Embeddings: Meaning as Geometry](04-embeddings.md)*
