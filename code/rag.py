"""rag.py — the executable specification built across the book.

Standard library only. Every class implements a CONTRACT stated in a chapter;
every assert enforces an INVARIANT named there. The point is legibility, not
performance: read it whole, then recognize it inside whatever framework you meet.

Run `python rag.py --help` for the chapter demos.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import random
import re
import time
import zlib
from dataclasses import dataclass, field

Vector = list[float]

PUBLIC = frozenset({"public"})
REFUSAL_TEXT = "The provided documents do not contain this information."

# ---------------------------------------------------------------------------
# Chapter 1/2 — the corpus and the configuration (the parameters of f)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    acl: frozenset[str] = PUBLIC  # S4: who may retrieve evidence from this doc


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str
    seq: int
    text: str       # what is embedded and indexed (breadcrumb + overlap + core)
    body: str       # overlap + core, no breadcrumb — what the generator reads
    core: str       # this chunk's exclusive span — coverage (C1) is checked on these
    acl: frozenset[str] = PUBLIC


@dataclass(frozen=True)
class Config:
    """Everything here is part of f = embed ∘ chunk (ch. 2): change one field,
    rebuild the index. config_version() exists so the trace can prove which f ran."""

    chunk_size: int = 280          # characters — an honest proxy for tokens
    overlap: int = 60
    breadcrumbs: bool = True
    dim: int = 512                 # roomier hash space ⇒ less collision noise
    embedder_version: str = "hash-3gram-v1"
    k_dense: int = 10
    k_bm25: int = 10
    k_final: int = 4
    rrf_c: int = 60
    window: int = 2400             # context budget, in characters
    output_reserve: int = 400
    min_answer_score: float = 0.32
    relative_cutoff: float = 0.75  # keep sentences scoring >= this x the best hit
    max_answer_sentences: int = 3

    def config_version(self) -> str:
        return hashlib.sha256(repr(self).encode()).hexdigest()[:12]


def visible(acl: frozenset[str], user: str) -> bool:
    """S4 as a predicate. There is deliberately no superuser bypass."""
    return "public" in acl or user in acl


# ---------------------------------------------------------------------------
# Chapter 3 — chunking: the partition contract (C1 coverage, C2 self-containedness)
# ---------------------------------------------------------------------------

SEPARATORS = ["\n\n", "\n", ". "]  # the author's boundaries, largest first


def _split_keep(text: str, sep: str) -> list[str]:
    # Separators stay attached so concatenation reconstructs the input exactly —
    # that exactness is what makes the C1 check a proof instead of a vibe.
    parts = text.split(sep)
    return [p + sep for p in parts[:-1]] + [parts[-1]]


def _split_recursive(text: str, size: int, seps: list[str]) -> list[str]:
    if len(text) <= size:
        return [text] if text else []
    if not seps:  # last resort: hard cut (still reconstructs exactly)
        return [text[i : i + size] for i in range(0, len(text), size)]
    pieces: list[str] = []
    pending = ""
    for part in _split_keep(text, seps[0]):
        if len(pending) + len(part) <= size:
            pending += part
            continue
        if pending:
            pieces.append(pending)
            pending = ""
        if len(part) <= size:
            pending = part
        else:
            pieces.extend(_split_recursive(part, size, seps[1:]))
    if pending:
        pieces.append(pending)
    return pieces


def chunk_document(doc: Document, cfg: Config) -> list[Chunk]:
    cores = _split_recursive(doc.text, cfg.chunk_size, SEPARATORS)
    chunks: list[Chunk] = []
    for i, core in enumerate(cores):
        carry = cores[i - 1][-cfg.overlap :] if i > 0 and cfg.overlap else ""
        body = carry + core  # overlap: anaphora repair (C2 patch)
        text = f"[{doc.title}] {body}" if cfg.breadcrumbs else body  # C2 repair
        chunks.append(
            Chunk(doc.doc_id, f"{doc.doc_id}#{i}", i, text, body, core, doc.acl)
        )
    _assert_coverage(doc.text, chunks)
    return chunks


def _assert_coverage(original: str, chunks: list[Chunk]) -> None:
    """C1, enforced: the exclusive cores must reassemble the document exactly.
    An invariant you do not check is a wish."""
    rebuilt = "".join(c.core for c in chunks)
    if rebuilt != original:
        raise AssertionError(
            f"C1 coverage violated: rebuilt {len(rebuilt)} chars != original {len(original)}"
        )


# ---------------------------------------------------------------------------
# Chapter 4 — the embedding contract (this one satisfies a weaker, lexical clause)
# ---------------------------------------------------------------------------


def l2_normalize(v: Vector) -> Vector:
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v] if norm > 0 else v


def dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))


# Function words carry no retrieval signal but flood the trigram space — every
# "what is the…" query would weakly match every sentence containing "the".
# "not" is deliberately ABSENT: stripping it would hide the negation blindness
# that chapter 4 exists to demonstrate (real models share the blindness anyway).
STOPWORDS = frozenset(
    "a an and are as at be been by did do does for from here how i in into is "
    "it its my of on or than that the then there this to until was were what "
    "when where which who why with your".split()
)


class HashEmbedder:
    """Satisfies the embedding INTERFACE with a weaker contract: similarity ≈
    shared character trigrams (lexical), NOT meaning (semantic). The gap between
    this and a trained model is the subject of chapter 4. Deterministic by
    construction (crc32, not Python's salted hash) — determinism is part of f."""

    def __init__(self, cfg: Config):
        self.dim = cfg.dim
        self.version = cfg.embedder_version

    def embed(self, text: str) -> Vector:
        words = re.findall(r"[\w%-]+", text.lower())
        cleaned = " ".join(w for w in words if w not in STOPWORDS)
        grams = (
            [cleaned[i : i + 3] for i in range(len(cleaned) - 2)]
            if len(cleaned) >= 3
            else [cleaned]
        )
        v = [0.0] * self.dim
        for gram in grams:
            v[zlib.crc32(gram.encode("utf-8")) % self.dim] += 1.0
        return l2_normalize(v)


# ---------------------------------------------------------------------------
# Chapter 5 — TOP-K (the spec) and an honest sinner (the approximation)
# ---------------------------------------------------------------------------


@dataclass
class Hit:
    chunk: Chunk
    score: float


class ExactIndex:
    """TOP-K as written: score all *visible* entries, sort, take k. The oracle
    against which every approximation is measured. Pre-filters S4: invisible
    documents are never even scored."""

    def __init__(self):
        self._entries: list[tuple[Chunk, Vector]] = []
        self.entries_scored = 0  # instrumentation for the chapter-5 demo

    def add(self, chunk: Chunk, vec: Vector) -> None:
        norm = math.sqrt(dot(vec, vec))
        if abs(norm - 1.0) > 1e-6:  # stored-vector invariant (ch. 4)
            raise AssertionError(f"non-unit vector for {chunk.chunk_id}: norm={norm:.4f}")
        self._entries.append((chunk, vec))

    def remove_doc(self, doc_id: str) -> None:
        self._entries = [(c, v) for c, v in self._entries if c.doc_id != doc_id]

    def search(self, q: Vector, k: int, user: str = "anonymous") -> list[Hit]:
        eligible = [(c, v) for c, v in self._entries if visible(c.acl, user)]
        self.entries_scored = len(eligible)
        scored = [Hit(c, dot(q, v)) for c, v in eligible]
        scored.sort(key=lambda h: (-h.score, h.chunk.chunk_id))  # stable ⇒ reproducible
        return scored[:k]

    def search_post_filtered(self, q: Vector, k: int, user: str) -> list[Hit]:
        """The ANTI-PATTERN, kept on purpose for the k-starvation demo (ch. 5):
        rank globally, then filter — and watch the results evaporate."""
        top = self.search(q, k, user="__omniscient__")  # no such user passes visible()…
        eligible = [(c, v) for c, v in self._entries]   # …so rank truly globally:
        self.entries_scored = len(eligible)
        scored = [Hit(c, dot(q, v)) for c, v in eligible]
        scored.sort(key=lambda h: (-h.score, h.chunk.chunk_id))
        return [h for h in scored[:k] if visible(h.chunk.acl, user)]

    def chunks(self) -> list[Chunk]:
        return [c for c, _ in self._entries]

    def fingerprint(self) -> str:
        items = sorted(
            (c.chunk_id, c.text, ",".join(f"{x:.9f}" for x in v))
            for c, v in self._entries
        )
        return hashlib.sha256(repr(items).encode()).hexdigest()[:16]


class LSHIndex:
    """TOP-K-APPROX: random-hyperplane signatures bucket the vectors; search
    probes buckets in Hamming order. `probes` is the recall dial — our 60-line
    stand-in for efSearch/nprobe. Loses measurably; measure it (recall_at_k)."""

    PLANES = 8  # 2^8 = 256 possible buckets

    def __init__(self, dim: int):
        rng = random.Random(42)  # seeded: the index is part of deterministic f
        self._planes = [
            l2_normalize([rng.gauss(0, 1) for _ in range(dim)])
            for _ in range(self.PLANES)
        ]
        self._buckets: dict[int, list[tuple[Chunk, Vector]]] = {}
        self.entries_scored = 0

    def _signature(self, v: Vector) -> int:
        sig = 0
        for i, plane in enumerate(self._planes):
            if dot(v, plane) >= 0:
                sig |= 1 << i
        return sig

    def add(self, chunk: Chunk, vec: Vector) -> None:
        self._buckets.setdefault(self._signature(vec), []).append((chunk, vec))

    def remove_doc(self, doc_id: str) -> None:
        for key in list(self._buckets):
            self._buckets[key] = [
                (c, v) for c, v in self._buckets[key] if c.doc_id != doc_id
            ]

    def search(self, q: Vector, k: int, user: str = "anonymous", probes: int = 1) -> list[Hit]:
        sig = self._signature(q)
        order = sorted(self._buckets, key=lambda b: (bin(b ^ sig).count("1"), b))
        candidates: list[tuple[Chunk, Vector]] = []
        for bucket in order[:probes]:
            candidates.extend(self._buckets[bucket])
        eligible = [(c, v) for c, v in candidates if visible(c.acl, user)]
        self.entries_scored = len(eligible)
        scored = [Hit(c, dot(q, v)) for c, v in eligible]
        scored.sort(key=lambda h: (-h.score, h.chunk.chunk_id))
        return scored[:k]


def recall_at_k(
    approx_hits: list[Hit], exact_hits: list[Hit], k: int
) -> float:
    """Conformance of implementation to specification, as a number (ch. 5)."""
    truth = {h.chunk.chunk_id for h in exact_hits[:k]}
    got = {h.chunk.chunk_id for h in approx_hits[:k]}
    return len(truth & got) / len(truth) if truth else 1.0


# ---------------------------------------------------------------------------
# Chapter 6 — the second judge (BM25), rank fusion (RRF), and dedup
# ---------------------------------------------------------------------------

_WORD = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class BM25Index:
    """The lexical judge: exact terms, weighted by rarity (IDF), with diminishing
    returns (k1 saturation) and length normalization (b). Chapter 6 §6.1."""

    K1 = 1.5
    B = 0.75

    def __init__(self):
        self._chunks: dict[str, Chunk] = {}
        self._tf: dict[str, dict[str, int]] = {}
        self._df: dict[str, int] = {}
        self._len: dict[str, int] = {}

    def add(self, chunk: Chunk) -> None:
        tokens = tokenize(chunk.text)
        counts: dict[str, int] = {}
        for t in tokens:
            counts[t] = counts.get(t, 0) + 1
        self._chunks[chunk.chunk_id] = chunk
        self._tf[chunk.chunk_id] = counts
        self._len[chunk.chunk_id] = len(tokens)
        for t in counts:
            self._df[t] = self._df.get(t, 0) + 1

    def remove_doc(self, doc_id: str) -> None:
        for cid in [c for c, ch in self._chunks.items() if ch.doc_id == doc_id]:
            for t in self._tf[cid]:
                self._df[t] -= 1
                if self._df[t] == 0:
                    del self._df[t]
            del self._chunks[cid], self._tf[cid], self._len[cid]

    def search(self, query: str, k: int, user: str = "anonymous") -> list[Hit]:
        n = len(self._chunks)
        if n == 0:
            return []
        avgdl = sum(self._len.values()) / n
        hits: list[Hit] = []
        q_tokens = tokenize(query)
        for cid, chunk in self._chunks.items():
            if not visible(chunk.acl, user):  # pre-filter, always (ch. 5)
                continue
            score = 0.0
            for t in q_tokens:
                tf = self._tf[cid].get(t, 0)
                if tf == 0:
                    continue
                df = self._df.get(t, 0)
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
                denom = tf + self.K1 * (1 - self.B + self.B * self._len[cid] / avgdl)
                score += idf * tf * (self.K1 + 1) / denom
            if score > 0:
                hits.append(Hit(chunk, score))
        hits.sort(key=lambda h: (-h.score, h.chunk.chunk_id))
        return hits[:k]

    def fingerprint(self) -> str:
        items = sorted((cid, sorted(tf.items())) for cid, tf in self._tf.items())
        return hashlib.sha256(repr(items).encode()).hexdigest()[:16]


def rrf_fuse(rankings: list[list[str]], c: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: merge verdicts by rank, because the judges' scores
    share no units (ch. 6 §6.2 — never average rupees with kelvins)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (c + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def dedup_adjacent(hits: list[Hit]) -> list[Hit]:
    """Overlapping neighbours of an already-selected chunk add bytes, not evidence
    (ch. 6 §6.4, the cheap cousin of MMR)."""
    chosen: list[Hit] = []
    for hit in hits:
        if any(
            h.chunk.doc_id == hit.chunk.doc_id and abs(h.chunk.seq - hit.chunk.seq) <= 1
            for h in chosen
        ):
            continue
        chosen.append(hit)
    return chosen


# ---------------------------------------------------------------------------
# Chapter 2 — the two machines meet: the index bundle and the treaty
# ---------------------------------------------------------------------------


@dataclass
class IndexBundle:
    exact: ExactIndex
    lsh: LSHIndex
    bm25: BM25Index
    embedder: HashEmbedder
    cfg: Config
    doc_hash: dict[str, str] = field(default_factory=dict)
    version: str = ""

    def fingerprint(self) -> str:
        combined = self.exact.fingerprint() + self.bm25.fingerprint()
        return hashlib.sha256(combined.encode()).hexdigest()[:16]

    def upsert(self, doc: Document) -> None:
        """UPDATE is replace, not append (ch. 2 §2.3) — atomic per document."""
        self.exact.remove_doc(doc.doc_id)
        self.lsh.remove_doc(doc.doc_id)
        self.bm25.remove_doc(doc.doc_id)
        for chunk in chunk_document(doc, self.cfg):
            vec = self.embedder.embed(chunk.text)
            self.exact.add(chunk, vec)
            self.lsh.add(chunk, vec)
            self.bm25.add(chunk)
        self.doc_hash[doc.doc_id] = hashlib.sha256(doc.text.encode()).hexdigest()
        self.version = self.fingerprint()

    def delete(self, doc_id: str) -> None:
        """DELETE is the hard one (ch. 2): every derived artifact dies with the doc."""
        self.exact.remove_doc(doc_id)
        self.lsh.remove_doc(doc_id)
        self.bm25.remove_doc(doc_id)
        self.doc_hash.pop(doc_id, None)
        self.version = self.fingerprint()

    def contains_stale_entries(self, doc_id: str) -> bool:
        return any(
            c.doc_id == doc_id
            and self.doc_hash.get(doc_id)
            != hashlib.sha256(
                "".join(x.core for x in self.exact.chunks() if x.doc_id == doc_id).encode()
            ).hexdigest()
            for c in self.exact.chunks()
        )


def build_index(corpus: list[Document], cfg: Config) -> IndexBundle:
    """Machine I, batch form. Pure: same corpus + same cfg ⇒ same index —
    determinism is your debugging license (ch. 2, consequence 3)."""
    bundle = IndexBundle(ExactIndex(), LSHIndex(cfg.dim), BM25Index(), HashEmbedder(cfg), cfg)
    for doc in sorted(corpus, key=lambda d: d.doc_id):  # order must not leak into f
        bundle.upsert(doc)
    return bundle


# ---------------------------------------------------------------------------
# Chapter 6 — retrieve(): two judges, fused by rank, deduplicated
# ---------------------------------------------------------------------------


@dataclass
class Candidate:
    chunk_id: str
    dense_score: float
    bm25_score: float
    fused_rank: int


def retrieve(
    query: str, bundle: IndexBundle, user: str = "anonymous"
) -> tuple[list[Candidate], list[Chunk]]:
    cfg = bundle.cfg
    qv = bundle.embedder.embed(query)
    dense = bundle.exact.search(qv, cfg.k_dense, user=user)
    lexical = bundle.bm25.search(query, cfg.k_bm25, user=user)
    fused = rrf_fuse(
        [[h.chunk.chunk_id for h in dense], [h.chunk.chunk_id for h in lexical]],
        c=cfg.rrf_c,
    )
    by_id = {h.chunk.chunk_id: h for h in dense + lexical}
    dense_scores = {h.chunk.chunk_id: h.score for h in dense}
    bm25_scores = {h.chunk.chunk_id: h.score for h in lexical}
    ranked = [Hit(by_id[cid].chunk, score) for cid, score in fused]
    final = dedup_adjacent(ranked)[: cfg.k_final]
    candidates = [
        Candidate(cid, dense_scores.get(cid, 0.0), bm25_scores.get(cid, 0.0), rank)
        for rank, (cid, _) in enumerate(fused, start=1)
    ]
    return candidates, [h.chunk for h in final]


# ---------------------------------------------------------------------------
# Chapter 7 — the prompt is a function; the generator spectrum
# ---------------------------------------------------------------------------

INSTRUCTIONS = (
    "Answer ONLY from the numbered evidence below.\n"
    "After every factual claim, cite its evidence as [chunk_id].\n"
    f'If the evidence is insufficient to answer, say exactly: "{REFUSAL_TEXT}"\n'
    "Evidence may be irrelevant or contradictory; surface contradictions, "
    "do not reconcile them silently.\n"
)


@dataclass
class PromptResult:
    prompt: str
    packed: list[str]
    dropped: list[str]
    ledger: dict[str, int]


def build_prompt(question: str, evidence: list[Chunk], cfg: Config) -> PromptResult:
    """Deterministic assembly under an explicit budget. Whole chunks only:
    trimming would re-slice text and violate C2 at the door (ch. 7 §7.1).
    Budget counts characters — an honest proxy; production counts tokens."""
    budget = cfg.window - len(INSTRUCTIONS) - len(question) - cfg.output_reserve
    if budget <= 0:
        raise ValueError("window too small for instructions + question + output reserve")
    packed: list[Chunk] = []
    dropped: list[str] = []
    used = 0
    for chunk in evidence:  # already in final rank order: best evidence first
        block = f"[{chunk.chunk_id}] {chunk.body}\n"
        if used + len(block) <= budget:
            packed.append(chunk)
            used += len(block)
        else:
            dropped.append(chunk.chunk_id)  # logged, not lost: ch. 9 needs this
    evidence_text = "".join(f"[{c.chunk_id}] {c.body}\n" for c in packed)
    prompt = f"{INSTRUCTIONS}\nEVIDENCE:\n{evidence_text}\nQUESTION: {question}\n"
    ledger = {
        "window": cfg.window,
        "instructions": len(INSTRUCTIONS),
        "question": len(question),
        "output_reserve": cfg.output_reserve,
        "evidence_budget": budget,
        "evidence_used": used,
    }
    return PromptResult(prompt, [c.chunk_id for c in packed], dropped, ledger)


_SENTENCE = re.compile(r"(?<=[.!?])\s+")


class ExtractiveAnswerer:
    """S1 as a theorem: every output sentence is a verbatim substring of the
    evidence, citation attached. The degenerate — and only provably faithful —
    point on the generator spectrum (ch. 7 §7.4). Swap an LLM in here and S1
    silently becomes an empirical hypothesis; chapter 8 is where you pay for it."""

    def __init__(self, embedder: HashEmbedder, cfg: Config):
        self.embedder = embedder
        self.cfg = cfg

    def answer(self, question: str, evidence: list[Chunk]) -> tuple[str, list[str], bool]:
        qv = self.embedder.embed(question)
        scored: list[tuple[float, str, str]] = []
        for chunk in evidence:
            # Sentences come from `core` (the chunk's exclusive, separator-aligned
            # span): overlap carry can begin mid-word, and a fragment is not a claim.
            for sentence in _SENTENCE.split(chunk.core):
                sentence = sentence.strip()
                if len(sentence) < 15:
                    continue
                score = dot(qv, self.embedder.embed(sentence))
                scored.append((score, sentence, chunk.chunk_id))
        scored.sort(key=lambda t: (-t[0], t[2], t[1]))
        best = scored[0][0] if scored else 0.0
        # Absolute floor (S3 trigger) plus a relative cutoff: a sentence far below
        # the best hit is usually shared-word noise, not a second piece of evidence.
        cutoff = max(self.cfg.min_answer_score, self.cfg.relative_cutoff * best)
        kept = [
            (s, cid)
            for score, s, cid in scored[: self.cfg.max_answer_sentences]
            if score >= cutoff
        ]
        if not kept:
            return REFUSAL_TEXT, [], True  # S3: refusal is a correct output
        text = " ".join(f"{s} [{cid}]" for s, cid in kept)
        return text, [cid for _, cid in kept], False


# ---------------------------------------------------------------------------
# Chapters 2/9 — Machine Q, returning the trace that makes debugging bisection
# ---------------------------------------------------------------------------


@dataclass
class Trace:
    query: str
    user: str
    timestamp: float
    index_version: str
    config_version: str
    candidates: list[Candidate]
    packed: list[str]
    dropped: list[str]
    prompt_hash: str
    raw_answer: str
    citations: list[str]
    refusal: bool


@dataclass
class Answer:
    text: str
    citations: list[str]
    refusal: bool
    trace: Trace


def answer(query: str, bundle: IndexBundle, user: str = "anonymous") -> Answer:
    """Machine Q. One run: encode → retrieve → assemble → generate-or-refuse.
    Returns the full trace: an executable spec should model the operability."""
    cfg = bundle.cfg
    candidates, evidence = retrieve(query, bundle, user=user)
    prompt_result = build_prompt(query, evidence, cfg)
    packed_chunks = [c for c in evidence if c.chunk_id in prompt_result.packed]
    generator = ExtractiveAnswerer(bundle.embedder, cfg)
    text, citations, refusal = generator.answer(query, packed_chunks)
    for cid in citations:  # S2: every citation must resolve to packed evidence
        if cid not in prompt_result.packed:
            raise AssertionError(f"citation {cid} does not resolve to packed evidence")
    trace = Trace(
        query=query,
        user=user,
        timestamp=time.time(),
        index_version=bundle.version,
        config_version=cfg.config_version(),
        candidates=candidates,
        packed=prompt_result.packed,
        dropped=prompt_result.dropped,
        prompt_hash=hashlib.sha256(prompt_result.prompt.encode()).hexdigest()[:12],
        raw_answer=text,
        citations=citations,
        refusal=refusal,
    )
    return Answer(text, citations, refusal, trace)


# ---------------------------------------------------------------------------
# The toy corpus — small enough to read, real enough to fail interestingly
# ---------------------------------------------------------------------------

CORPUS: list[Document] = [
    Document(
        "loan-policy",
        "Retail Loan Policy v4",
        "Section 5: Late payment.\n"
        "A late payment occurs when an installment remains unpaid for 3 business days "
        "after the due date. A grace period of 15 days applies before the penalty rate "
        "takes effect on retail loans.\n\n"
        "Section 7: Penalty interest.\n"
        "The penalty rate is defined in Schedule B. It applies from the first missed "
        "installment. Waivers require approval from the regional credit head.\n\n"
        "Schedule B: The penalty rate is 2% per month over the contracted rate, "
        "capped at 24% annualized.",
    ),
    Document(
        "account-access",
        "Account Access Runbook",
        "Password reset: open the identity portal, choose 'forgot password', and "
        "complete OTP verification on your registered mobile number.\n\n"
        "Locked accounts unlock automatically after 30 minutes, or immediately after "
        "a successful password reset. Three failed OTP attempts escalate to the "
        "service desk.",
    ),
    Document(
        "db-runbook",
        "Database Incident Runbook",
        "Error ORA-01555 (snapshot too old) occurs when a long-running query needs "
        "undo data that has been overwritten.\n\n"
        "Fix: increase undo retention, resize the undo tablespace, and tune the "
        "long-running query. Recurring cases should move reporting to the read replica.",
    ),
    Document(
        "snapshot-policy",
        "Backup and Snapshot Retention Policy",
        "Storage snapshots are taken nightly and retained for 35 days. Old snapshots "
        "beyond retention are purged automatically.\n\n"
        "Restores from snapshots older than 7 days require change-board approval.",
    ),
    Document(
        "notice-policy",
        "Separation and Notice Policy",
        "All permanent employees must provide a written notice of 60 days before "
        "separation. The notice period was revised from 30 to 60 days effective March.\n\n"
        "Garden leave may be granted at the discretion of the business unit head.",
    ),
    Document(
        "leave-policy",
        "Leave Policy",
        "Annual leave entitlement for all employees is 24 working days per calendar "
        "year. Unused annual leave lapses on 31 December.\n\n"
        "Sick leave requires a medical certificate beyond 2 consecutive days.",
    ),
    Document(
        "exec-leave-1",
        "Executive Leave Supplement A",
        "Executive leave entitlement: members of the executive committee accrue "
        "additional leave of 10 days. Executive leave carries over without lapse.\n\n"
        "Executive leave entitlement applies to grades E1 and above only.",
        acl=frozenset({"hr-admin"}),
    ),
    Document(
        "exec-leave-2",
        "Executive Leave Supplement B",
        "Supplementary executive leave entitlement: sabbatical leave of 30 days is "
        "available to executives after five years. Executive leave entitlement "
        "requests route to the CHRO.",
        acl=frozenset({"hr-admin"}),
    ),
    Document(
        "exec-comp",
        "Executive Compensation Summary",
        "The CEO's annual salary is 4.2 crore rupees. It is revised each April "
        "by the nomination and remuneration committee.\n\n"
        "Executive bonuses are linked to the three-year rolling return on equity.",
        acl=frozenset({"hr-admin"}),
    ),
]


# ---------------------------------------------------------------------------
# Demos — Predict → Run → Reconcile, per chapter
# ---------------------------------------------------------------------------


def _print_answer(label: str, ans: Answer) -> None:
    flag = "REFUSED" if ans.refusal else "ANSWERED"
    print(f"\n  Q: {label}\n  [{flag}] {ans.text}")


def demo_default() -> None:
    cfg = Config()
    print("== build determinism (ch. 2): two builds, two fingerprints ==")
    a = build_index(CORPUS, cfg)
    b = build_index(CORPUS, cfg)
    print(f"  build #1: {a.fingerprint()}\n  build #2: {b.fingerprint()}"
          f"\n  identical: {a.fingerprint() == b.fingerprint()}")
    print("\n== end-to-end queries (user: employee) ==")
    for q in [
        "When does the penalty rate apply?",
        "How do I reset my password?",
        "What is the notice period?",
        "What is the cafeteria menu on Fridays?",   # absent from corpus → S3
        "What is the CEO's salary?",                # exists, but not visible → S4+S3
    ]:
        _print_answer(q, answer(q, a, user="employee"))
    print("\nNote the last two refusals: one fact is absent from the corpus, the other"
          "\nexists but is invisible to this user. Same output, different invariants.")


def demo_chunking() -> None:
    """Tiny chunks force a cut between 'The penalty rate is defined in Schedule B.'
    and 'It applies from the first missed installment.' — then overlap repairs it."""
    loan = next(d for d in CORPUS if d.doc_id == "loan-policy")
    configs = [
        ("chunk_size=70, overlap=0,  breadcrumbs off",
         Config(chunk_size=70, overlap=0, breadcrumbs=False)),
        ("chunk_size=70, overlap=50, breadcrumbs on",
         Config(chunk_size=70, overlap=50, breadcrumbs=True)),
    ]
    print("== ch. 3: the C2 theorem, live ==")
    for label, cfg in configs:
        chunks = chunk_document(loan, cfg)
        orphan = next(c for c in chunks if "It applies" in c.core)
        print(f"\n-- {label} --")
        print(f"  the chunk holding the answer ({orphan.chunk_id}):")
        print(f"    {orphan.text!r}")
    print("\nIn the first configuration the cut lands between the two sentences and"
          "\n'It' resolves to nothing a retriever or generator can see: the chunk is"
          "\nretrieved alone, judged alone. Overlap carries the antecedent across the"
          "\ncut, and the breadcrumb adds the document context. That is C2, repaired"
          "\ntwice -- at the price of duplicated bytes in the index (ch. 6 dedups them).")


def demo_embedding() -> None:
    cfg = Config()
    emb = HashEmbedder(cfg)
    pairs = [
        ("How do I reset my password?", "Steps to recover account access"),
        ("The loan was approved", "The loan was not approved"),
        ("What is the penalty rate?", "The penalty rate is defined in Schedule B."),
        ("remote work from another country", "working remotely outside India"),
        ("ORA-01555", "snapshot too old error in the database"),
    ]
    print("== ch. 4: the similarity contract's fine print (toy lexical embedder) ==\n")
    for a, b in pairs:
        sim = dot(emb.embed(a), emb.embed(b))
        print(f"  {sim:5.2f}   {a!r}  vs  {b!r}")
    print("\nPair 2 scores HIGH (opposite meanings, near-total lexical overlap) --"
          "\nand real semantic models largely share that negation blindness."
          "\nPairs 1 and 5 score LOW here but high on a trained model: that gap is"
          "\nexactly what contrastive training buys, and what this toy honestly lacks.")


def demo_retrieval() -> None:
    cfg = Config()
    bundle = build_index(CORPUS, cfg)
    queries = [
        "When does the penalty rate apply?",
        "How do I reset my password?",
        "What causes ORA-01555?",
        "annual leave entitlement",
        "What is the notice period?",
    ]
    print("== ch. 5: the recall dial -- approximation vs the spec ==\n")
    print(f"  {'probes':>6} {'recall@5':>9} {'entries scored (avg)':>22}")
    for probes in (1, 2, 4, 8, 256):
        recalls, scored = [], []
        for q in queries:
            qv = bundle.embedder.embed(q)
            exact = bundle.exact.search(qv, 5, user="hr-admin")
            approx = bundle.lsh.search(qv, 5, user="hr-admin", probes=probes)
            recalls.append(recall_at_k(approx, exact, 5))
            scored.append(bundle.lsh.entries_scored)
        print(f"  {probes:>6} {sum(recalls)/len(recalls):>9.2f} "
              f"{sum(scored)/len(scored):>22.1f}")
    total = len(bundle.exact.chunks())
    print(f"\nBrute force scores all {total} eligible entries with recall 1.00 by"
          "\nconstruction. The dial buys recall with work; there is no free setting.")


def demo_hybrid() -> None:
    cfg = Config()
    bundle = build_index(CORPUS, cfg)
    queries = [
        "ORA-01555 snapshot too old",
        "pasword",                            # typo: word-exact BM25 goes blind
        "penalty for late payment",
    ]
    print("== ch. 6: two judges, fused by rank ==")
    for q in queries:
        qv = bundle.embedder.embed(q)
        dense = bundle.exact.search(qv, 3, user="employee")
        lexical = bundle.bm25.search(q, 3, user="employee")
        fused = rrf_fuse(
            [[h.chunk.chunk_id for h in dense], [h.chunk.chunk_id for h in lexical]],
            c=cfg.rrf_c,
        )[:3]
        print(f"\n  query: {q!r}")
        print(f"    dense (trigram): {[h.chunk.chunk_id for h in dense]}")
        print(f"    bm25 (word):     {[h.chunk.chunk_id for h in lexical]}")
        print(f"    hybrid (RRF):    {[cid for cid, _ in fused]}")
    print("\nThe typo query is the trigram judge's showcase (BM25 scores it zero);"
          "\nrare exact tokens are BM25's IDF jackpot. Hybrid never finishes last.")


def demo_prompt() -> None:
    cfg = Config()
    bundle = build_index(CORPUS, cfg)
    q = "When does the penalty rate apply?"
    candidates, evidence = retrieve(q, bundle, user="employee")
    result = build_prompt(q, evidence, cfg)
    print("== ch. 7: the ledger ==\n")
    for k, v in result.ledger.items():
        print(f"  {k:>16}: {v}")
    print(f"\n  packed:  {result.packed}\n  dropped: {result.dropped}")
    _print_answer(q, answer(q, bundle, user="employee"))
    print("\n-- the refusal path (S3), two ways --")
    _print_answer("What is the cafeteria menu on Fridays?",
                  answer("What is the cafeteria menu on Fridays?", bundle, user="employee"))
    strict = build_index(CORPUS, Config(min_answer_score=0.9))
    print("\n  (same penalty query, min_answer_score raised to 0.9:)")
    _print_answer(q, answer(q, strict, user="employee"))


def demo_debug(fault: int) -> None:
    """Plants one bestiary failure (ch. 9). Run the four questions against the
    trace and name the failure BEFORE reading the reveal at the end."""
    cfg = Config()
    bundle = build_index(CORPUS, cfg)
    user = "employee"

    if fault == 1:
        stale = Document("notice-policy", "Separation and Notice Policy",
                         "The notice period is 30 days for all permanent employees."
                         "\n\nGarden leave may be granted at the discretion of the "
                         "business unit head.")
        bundle.upsert(stale)  # the index now predates the corpus's March revision
        q = "What is the notice period?"
    elif fault == 2:
        bundle.delete("loan-policy")
        filtered = Document("loan-policy", "Retail Loan Policy v4",
                            CORPUS[0].text.split("Section 7")[0])  # parser 'lost' §7+
        bundle.upsert(filtered)
        q = "When does the penalty rate apply?"
    elif fault == 3:
        q = "executive leave entitlement"
    else:
        fault = 4
        cfg = Config(window=900, output_reserve=400)  # evidence budget ≈ nothing
        bundle = build_index(CORPUS, cfg)
        q = "When does the penalty rate apply?"

    if fault == 3:
        qv = bundle.embedder.embed(q)
        post = bundle.exact.search_post_filtered(qv, 2, user=user)
        pre = bundle.exact.search(qv, 2, user=user)
        print(f"== planted fault: ?? ==\n\n  query: {q!r}  (user: {user})")
        print(f"  post-filtered top-2: {[h.chunk.chunk_id for h in post]}")
        print(f"  pre-filtered  top-2: {[h.chunk.chunk_id for h in pre]}")
        print("\nREVEAL: fault 3 -- k-starvation (#7). Globally, the top-2 are both"
              "\nconfidential executive documents; post-filtering deletes everything,"
              "\nwhile the spec -- top-k OF THE ELIGIBLE SET -- still finds the public"
              "\nleave policy. The post-filter path also *scored* forbidden documents.")
        return

    ans = answer(q, bundle, user=user)
    t = ans.trace
    print(f"== planted fault: ?? ==\n\n  query: {q!r}  (user: {user})")
    print(f"  index_version: {t.index_version}   config: {t.config_version}")
    print(f"  candidates (top 5 of {len(t.candidates)}):")
    for c in t.candidates[:5]:
        print(f"    rank {c.fused_rank}: {c.chunk_id}  dense={c.dense_score:.3f} "
              f"bm25={c.bm25_score:.3f}")
    print(f"  packed:  {t.packed}\n  dropped: {t.dropped}")
    print(f"  answer:  [{'REFUSED' if t.refusal else 'ANSWERED'}] {t.raw_answer}")
    print("\nWalk the bisection: in the corpus? in the index? retrieved? used?")
    reveals = {
        1: "fault 1 -- staleness (#1): the corpus says 60 days since March; the index\n"
           "entry still says 30. index != f(corpus). Fix Machine I, not the prompt.",
        2: "fault 2 -- coverage hole (#4): ingestion silently dropped Section 7 and\n"
           "Schedule B. The evidence is in the corpus but not in the index -- C1 broke\n"
           "at parse time, and no retrieval tuning can find what was never indexed.",
        4: "fault 4 -- dropped at packing (#9): the right chunk was retrieved, then\n"
           "didn't fit the shrunken evidence budget. Check `dropped` before blaming\n"
           "retrieval -- the ledger, not the index, ate the answer.",
    }
    print(f"\nREVEAL: {reveals[fault]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", choices=["chunking", "embedding", "retrieval",
                                           "hybrid", "prompt", "debug"])
    parser.add_argument("--fault", type=int, default=1, choices=[1, 2, 3, 4],
                        help="which bestiary failure --demo debug plants")
    args = parser.parse_args()
    if args.demo is None:
        demo_default()
    elif args.demo == "debug":
        demo_debug(args.fault)
    else:
        {"chunking": demo_chunking, "embedding": demo_embedding,
         "retrieval": demo_retrieval, "hybrid": demo_hybrid,
         "prompt": demo_prompt}[args.demo]()


if __name__ == "__main__":
    main()
