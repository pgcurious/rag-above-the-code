# Chapter 4: Embeddings: Meaning as Geometry

> "Mathematics is nature's way of letting you know how sloppy your writing is." — Lamport, extending Guindon

Everything in retrieval rests on one audacious act: **representing the meaning of a text as a point in space**, so that "find documents about X" becomes "find points near this point." Before trusting a system built on that act, a Lamport-trained engineer asks the only question that ever matters about a component: *what, exactly, is the contract?* Not how the neural network works — what it **promises**. Because the costliest bugs in RAG live in clauses you assumed were in this contract and never were.

## 4.1 The contract, written honestly

An embedding model is a function `E: text → ℝᵈ` with, typically, these hard guarantees: fixed dimension `d`; determinism (same text, same vector — modulo provider sloppiness, see §4.5); and unit normalization (‖E(t)‖ = 1) for most modern retrieval models. Then the load-bearing clause, and note its verb:

> **The similarity clause.** `cos(E(a), E(b))` **tends to be** higher when `a` and `b` are related in ways the model's *training pairs* were related.

Not "is higher." Not "if and only if." *Tends to be* — a statistical contract, learned from data, valid in the territory the data covered. Embedding models are trained contrastively: millions of (query, relevant-passage) pairs pulled together, mismatched pairs pushed apart. The geometry is a fossil of that training distribution. Inside the distribution — paraphrase, topic relatedness, question-to-answer affinity — the clause holds remarkably. Outside it, the clause says *nothing*, while the function, being total, cheerfully returns a number anyway. A similarity score never refuses; that is what makes the fine print dangerous.

## 4.2 The geometry, in one box

For unit vectors, three classical measures collapse into one. With ‖a‖ = ‖b‖ = 1:

```
cosine(a,b) = a·b                      (cosine IS the dot product on the unit sphere)
‖a − b‖² = 2 − 2(a·b)                  (euclidean rank-order = cosine rank-order)
```

So: **normalize at the door** — embed, then divide by the norm, then store — and the cosine/dot/euclidean interview question dissolves into "they rank identically on the unit sphere; dot is the cheapest to compute; unnormalized dot additionally rewards vector magnitude, which retrieval models generally don't intend." Our index enforces normalization as an invariant rather than trusting callers; [`code/test_invariants.py`](../code/test_invariants.py) checks ‖v‖ = 1 for every stored vector, because an index quietly mixing normalized and unnormalized vectors produces rankings that are *plausible and meaningless* — the worst combination, and by now you recognize the family: it is the same disease as mixing embedding-model versions (chapter 2), another geometry crime with no error message.

## 4.3 The fine print: clauses you assumed and never had

Each item below is a *real production failure class*, not a curiosity. The similarity clause says nothing about:

- **Negation.** "The loan was approved" and "the loan was **not** approved" share topic, vocabulary, and — to most embedding models, which are topic instruments — a disquietingly high similarity. Retrieval finds the *subject*, not the *polarity*. If your corpus contains both "eligible" and "ineligible" passages, both will arrive, and polarity becomes the generator's problem (chapter 7) and the evaluator's problem (chapter 8).
- **Exact tokens.** Error codes, invoice numbers, statute references, `ORA-01555`. Dense vectors blur exactly what these require to stay sharp. This single missing clause is *why hybrid search exists* — chapter 6 is the repair.
- **Numbers and comparisons.** "revenue above ₹10 crore" vs "revenue of ₹9.4 crore" — geometrically adjacent, semantically opposite sides of a threshold. Comparisons are reasoning, not similarity.
- **Domain vocabulary.** To a general-purpose model, "NPA" (non-performing asset) might sit nearer to "NPA, the American trade association" than to "stressed loan." The training pairs were the open web, not your bank. Repairs, in ascending cost: breadcrumbs and acronym expansion at chunking time; hybrid search; fine-tuned embeddings (chapter 11).
- **Asymmetry.** A *question* and its *answer* are different species of text — "What is the notice period?" does not resemble "Employees shall provide 60 days' written notice" lexically or syntactically. Retrieval-trained models handle this *because their training pairs were (query, passage)*; many also require role prefixes (`query: …`, `passage: …`) — read your model's card; omitting them silently degrades the only clause you were relying on.
- **Long inputs.** One vector per text, regardless of length: the thumbnail principle from chapter 3. Past a few hundred tokens, the vector drifts toward a topical centroid — *which is why chunk size is an embedding parameter, not just a prompt parameter.*

## 4.4 Bi-encoders, cross-encoders, and why the architecture is forced

A **bi-encoder** embeds query and passage *independently*: `s = cos(E(q), E(p))`. Independence is everything — corpus vectors can be computed *offline by Machine I* and searched by geometry alone. The entire two-machine architecture of chapter 2 is downstream of this one property.

A **cross-encoder** reads `(q, p)` *jointly* — full attention across both texts — and emits a relevance score. It sees interactions the bi-encoder structurally cannot (negation, exact matches, conditionals), so it judges far better. The price: nothing precomputable. Scoring is O(model-inference) per pair, so it cannot search two million chunks; it can only *re-judge a shortlist* someone cheaper found first. There is the two-stage architecture of chapter 6, derived from contract shapes rather than fashion: **wide-and-cheap proposes, narrow-and-expensive disposes.**

## 4.5 Operational clauses

The model is **part of `f`** (chapter 2): pin its exact version; an alias like `-latest` is a time bomb in your treaty; any change ⇒ full reindex. **Dimensions** are a cost dial: `d` ∈ {384 … 3072}; storage and bandwidth scale linearly (2M chunks × 1536 dims × 4 bytes ≈ 12 GB of raw float32 before any index overhead), and Matryoshka-trained models let you truncate dimensions for a graceful cost/quality slide. **Determinism**: some hosted APIs return slightly different floats across calls; if bit-stability matters to your fingerprinting (it did in chapter 2), embed once, store, never re-embed casually.

## 4.6 Our embedder is a fraud, and the book says so

[`code/rag.py`](../code/rag.py) ships `HashEmbedder`: every character trigram of the text is hashed into one of `d` buckets, counts accumulate, the vector is L2-normalized. Twenty lines, stdlib only, no downloads:

```python
class HashEmbedder:
    """Satisfies the embedding INTERFACE with a weaker contract:
    similarity ≈ shared character n-grams (lexical), NOT meaning (semantic).
    The gap between this and a trained model is the subject of chapter 4."""
    def embed(self, text: str) -> Vector:
        v = [0.0] * self.dim
        for gram in ngrams(normalize(text), n=3):
            v[hash_bucket(gram, self.dim)] += 1.0
        return l2_normalize(v)
```

It honors fixed-dimension, determinism, and unit-norm honestly. The similarity clause it honors is *lexical overlap* — it is BM25's cousin in a trench coat, not a semantic model. The book keeps it for three reasons: the entire system stays runnable offline in milliseconds; every invariant in the book is contract-level and survives the swap to a real model (change one class, change zero tests — that is what specifying buys); and its *failures are pedagogically perfect*, as you are about to see.

## Predict → Run → Reconcile

`python code/rag.py --demo embedding` prints a similarity matrix over five sentence pairs, including: (1) "How do I reset my password?" vs "Steps to recover account access" — pure paraphrase, near-zero shared trigrams; (2) "The loan was approved" vs "The loan was not approved" — opposite meanings, near-total lexical overlap. **Predict the two scores first; write them down.** Run. Reconcile: the toy scores (1) low and (2) high. Now the uncomfortable half of the lesson: a *real* embedding model fixes (1) — that is precisely what contrastive training buys — but largely **shares the failure on (2)**, because semantic models are topic instruments and negation barely moves the topic. One demo, both morals: paraphrase blindness is the toy's fraud; negation blindness is the industry's.

## The one idea

An embedding is a statistical contract — *similarity tends to track the relations in the training pairs* — not a logical one. Engineering retrieval means knowing the clauses you actually hold (paraphrase, topicality, query→passage affinity), the clauses you never had (negation, exact tokens, numbers, your domain's jargon), and the operational clauses (normalize, pin the version, mind the dimension bill) that keep the geometry meaningful at all.

## Interview lens

- **"Cosine vs dot product vs Euclidean?"** On unit-normalized vectors they produce identical rankings (‖a−b‖² = 2−2a·b); dot is cheapest; unnormalized dot also rewards magnitude, which retrieval models rarely intend. Answering with the identity, not a memorized preference, ends the question.
- **"Bi-encoder vs cross-encoder?"** Independence vs joint attention; precomputable vs not; search vs re-judging a shortlist; therefore stage 1 vs stage 2. Derive the two-stage architecture from the contracts and you have also answered the next question before it is asked.
- **"Where do embeddings fail?"** Negation, exact identifiers, numbers/comparisons, domain jargon, missing query/passage prefixes, over-long inputs. Then name the repairs: hybrid search, reranking, breadcrumbs, fine-tuning. Failure-plus-repair is the senior format.
- **"Why normalize embeddings?"** To make cosine/dot/Euclidean agree, scores comparable across the index, and magnitude a non-factor — then mention enforcing it as a stored-vector invariant, which signals you have operated an index, not just queried one.

---

*Next: [Chapter 5 — Retrieval: Top-k and Its Approximations](05-retrieval.md)*
