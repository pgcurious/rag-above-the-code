# Chapter 5: Retrieval: Top-k and Its Approximations

> "You may relax a specification for the sake of performance. What you may not do is relax it silently." — the chapter's thesis, and the most Lamportian sentence in the book

Retrieval finally sounds easy to specify, and for once it is:

> **TOP-K.** Given query vector `q`, index entries `V`, similarity `s`, and visibility filter `φ` (the S4 clause from chapter 1): return the `k` entries of `{v ∈ V : φ(v)}` with the largest `s(q, v)`, in descending order.

One line. Exact. And the implementation is just as honest: score everything, sort, take `k` — *brute force is the specification, executed literally.* The entire intellectual content of this chapter is what happens when that literal execution becomes too expensive, because the industry's answer — approximate nearest neighbor search — is the cleanest example in all of RAG of a discipline Lamport spent decades teaching: **how to deviate from a specification without lying about it.**

## 5.1 First, the arithmetic that creates the problem

2M chunks × 1536 dims × 4-byte floats ≈ **12 GB** of raw vectors; one query = 2M dot products ≈ **3 billion multiply-adds**. A tuned CPU BLAS does this in a few hundred milliseconds single-threaded — fine for one analyst, fatal for 200 QPS against a 50 ms retrieval budget. The spec's cost is *linear in the corpus*; production traffic is not. Something must give.

But run the arithmetic the other direction first, because almost nobody does: at **100k chunks** (×384 dims ≈ 150 MB), brute force answers in single-digit milliseconds with *recall = 1.0 by construction, zero index build time, zero tuning parameters*. A large fraction of real RAG systems live below this line forever. **Exact search is not the naive option; it is the correct option until the arithmetic says otherwise.** Reaching for HNSW at 40k vectors is cargo cult — you are paying recall, memory, and operational complexity to solve a problem you do not have. (Interviewers adore this point, because it separates engineers who think from engineers who install.)

## 5.2 The honest sin: ANN and recall

When the corpus does outgrow brute force, we trade exactness for speed:

> **TOP-K-APPROX.** Return `k` entries such that the expected overlap with TOP-K's answer is at least `ρ·k`, with query cost sublinear in `|V|`.

`ρ` is **recall@k** — *the fraction of the true top-k the approximation actually returned*. Hold this framing: recall is not a quality metric floating in space; it is a **conformance measure between implementation and specification**. `recall@10 = 0.95` is the precise, quantified confession: "one of every ten neighbors I return is, on average, not truly among the ten nearest." The sin is real; the virtue is that it is *measured* — and tunable at runtime. Every ANN family exposes a knob that buys recall with latency. An unmeasured recall is a silent spec violation; a measured one is engineering.

## 5.3 The two great families

**HNSW — a skip list made of graphs.** Every vector is a node with edges to ~`M` near neighbors; sparse upper layers are express lanes, descending into dense local streets. Search enters at the top, greedily walks toward the query, drops a layer, repeats; at the bottom it explores a candidate frontier of width **`efSearch`** — *the recall dial*. Properties: logarithmic-ish latency, superb recall-per-millisecond, fully incremental inserts (no training step), but **memory-resident and hungry** — the graph adds substantial overhead per vector on top of the 12 GB of floats. Build-time `M` and `efConstruction` set the ceiling; runtime `efSearch` chooses where beneath it you operate, per query if you like.

**IVF — cluster, then probe.** Offline, k-means partitions vectors into `nlist` cells; each vector lives in its cell's posting list. A query is compared to the `nlist` centroids (cheap), then scored only against the **`nprobe`** nearest cells — *the recall dial*. Properties: simple, memory-lean, disk-friendly, but it needs a representative **training step** (a clustering gone stale as the corpus drifts is a slow silent recall leak — re-train on re-index, chapter 10), and it fumbles queries that land near cell borders, which is exactly what raising `nprobe` repairs.

**Quantization — shrink the vectors themselves.** Scalar (float32→int8, 4×), product quantization (segments→codebook codes, 8–64×), binary (1 bit/dim, 32×). Compression corrupts distances, so serious deployments **refine**: search coarsely over compressed vectors, then re-rank the shortlist with full-precision vectors — the cheap-wide/expensive-narrow shape again, one level down the stack. IVF-PQ + refinement is how billion-vector search fits in commodity RAM. (Notice what quantization really is: *a third specification relaxation — of `s` itself — stacked on the other two. Specs compose; so do sins; so must the measuring.*)

Mumbai's dabbawalas route two hundred thousand lunchboxes a day with a few painted symbols — region, station, street, building — and no addresses. The genius is *coarse routing first, fine resolution last*: no dabbawala ever scans every box in the city. IVF is the same shape (centroids route, cells resolve), HNSW's layers are the same shape (highways, then streets), and so is the pre-filter you are about to meet. Sublinear search, in every culture, is the art of refusing to look at almost everything.

## 5.4 Filtered search, and the bug every team ships once

Real queries carry predicates: *department = "credit-risk", effective_date ≥ 2024, user-visible (S4)*. Two ways to combine a predicate with top-k, and they are **not symmetric**:

**Post-filter:** retrieve top-k by geometry, then drop entries failing `φ`. The failure mode is **k-starvation**: ask for `k=10`, all ten happen to be documents this user cannot see, the filter deletes everything — *empty result while the corpus holds hundreds of valid answers*. Patching by over-fetching (`k×10`, filter, hope) is a probabilistic apology, not a fix — and for S4 it is worse: invisible documents *were scored and ranked*, their existence one bug away from leaking.

**Pre-filter:** push `φ` *into* the search — only eligible entries are scored at all. The spec said so, read it again: top-k *of the visible set*, not visible-subset *of the top-k*. The two expressions differ exactly when it matters. Modern engines implement filtered HNSW/IVF natively (skip non-matching nodes during traversal, at some recall/latency cost when filters are highly selective — at extreme selectivity, brute force over the filtered subset wins again; the arithmetic of §5.1 never stops applying). The rule worth tattooing: **for correctness filters, and always for security filters, pre-filter.** Post-filtering is acceptable only for cosmetic preferences.

## 5.5 The code

[`code/rag.py`](../code/rag.py) ships both the spec and a sinner, so they can be compared:

```python
class ExactIndex:
    """TOP-K as written: score all visible entries, sort, take k. The oracle."""
    def search(self, q: Vector, k: int, allow: Filter = ANY) -> list[Hit]: ...

class LSHIndex:
    """TOP-K-APPROX: random-hyperplane buckets; probe Hamming-nearest buckets.
    `probes` is the recall dial — our 60-line stand-in for efSearch/nprobe."""
    def search(self, q, k, allow=ANY, probes: int = 1) -> list[Hit]: ...

def recall_at_k(approx: Index, exact: Index, queries, k=5) -> float:
    """Conformance of implementation to specification, as a number."""
```

`LSHIndex` hashes each vector by the signs of `h` random projections into 2^h buckets and probes buckets in Hamming order — IVF's logic with hyperplanes for centroids, stdlib only. It is not a production index; it is the *shape* of one, small enough to read whole, honest enough to lose measurably.

## Predict → Run → Reconcile

`python code/rag.py --demo retrieval` runs the same query set through `ExactIndex` and `LSHIndex` at `probes = 1, 2, 4, 8` — then `256`, which probes every bucket and is therefore the spec again. **Predict the recall curve before running — write the four numbers down.** Reconcile the lesson the printout forces: recall climbs toward 1.0 *only as scored-entries climbs toward brute force* — the dial trades one for the other, and there is no free setting. (On this toy index, `probes=1` manages recall@5 of about 0.1 — a production index tuned that carelessly would still demo fine on cherry-picked queries and starve silently under real ones, which is the whole argument for measuring.) Then the transfer question, on paper: which knob in *your* stack is `probes` (efSearch? nprobe?), what is it set to, and — the embarrassing one — *who measured the recall at that setting, on your corpus, with your filters on?* Filters interact with ANN recall; the measurement must include them.

## The one idea

Top-k retrieval has a one-line exact specification, and brute force *is* that spec — correct and even optimal below ~10⁵ vectors. At scale, ANN deliberately violates the spec for sublinear latency, and recall@k is the violation, measured; every index family is a different geometry of refusing-to-look-at-almost-everything, every one exposes a recall dial, and the only professional posture is to *set the dial by measurement*. Filters belong inside the search, not after it — for security filters, non-negotiably.

## Interview lens

- **"HNSW vs IVF?"** HNSW: graph layers, no training, incremental inserts, best recall/latency, RAM-hungry. IVF: clustering, training step, disk- and memory-friendly, simpler ops, border effects. Name both dials (`efSearch`, `nprobe`) — naming the *runtime* knob is the practitioner tell. Add quantization+refinement for billion-scale and the answer is complete.
- **"What is recall@k and why care?"** Conformance of approximate search to the exact-top-k spec; every missed true neighbor is evidence the generator never sees. Senior move: "I'd hold a brute-force oracle on a sample and trend recall in CI — it drifts as the corpus grows."
- **"How do you combine metadata filters / ACLs with vector search?"** Pre-filter inside the traversal; explain k-starvation and why over-fetch-then-filter is a probabilistic apology; for ACLs cite S4 — invisible documents must not even be scored. Mention the extreme-selectivity escape hatch (brute-force the filtered subset).
- **"When would you NOT use a vector database?"** Below ~10⁵ chunks: exact in-process search wins on every axis including recall (= 1.0). The willingness to *not* deploy infrastructure is, reliably, the most senior signal in the loop.

---

*Next: [Chapter 6 — Hybrid Search and Reranking](06-hybrid-and-reranking.md)*
