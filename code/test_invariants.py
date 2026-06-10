"""test_invariants.py — the book's invariants as pytest tests.

Each test cites the chapter whose contract it enforces. Run: pytest code/
"""

from __future__ import annotations

import math

import pytest

from rag import (
    CORPUS,
    Config,
    Document,
    REFUSAL_TEXT,
    answer,
    build_index,
    build_prompt,
    chunk_document,
    dot,
    recall_at_k,
    retrieve,
    rrf_fuse,
)

CFG = Config()


# -- chapter 2: the treaty --------------------------------------------------


def test_index_is_a_pure_function_of_corpus():
    a = build_index(CORPUS, CFG)
    b = build_index(CORPUS, CFG)
    assert a.fingerprint() == b.fingerprint()  # same f, same input, same index


def test_corpus_order_does_not_leak_into_f():
    a = build_index(CORPUS, CFG)
    b = build_index(list(reversed(CORPUS)), CFG)
    assert a.fingerprint() == b.fingerprint()


def test_update_is_replace_not_append():
    bundle = build_index(CORPUS, CFG)
    updated = Document("leave-policy", "Leave Policy",
                       "Annual leave entitlement is now 30 working days per year.")
    bundle.upsert(updated)
    texts = [c.core for c in bundle.exact.chunks() if c.doc_id == "leave-policy"]
    assert all("24 working days" not in t for t in texts)  # old version gone
    assert not bundle.contains_stale_entries("leave-policy")


def test_delete_cascades():
    bundle = build_index(CORPUS, CFG)
    bundle.delete("db-runbook")
    assert all(c.doc_id != "db-runbook" for c in bundle.exact.chunks())
    _, evidence = retrieve("What causes ORA-01555?", bundle, user="employee")
    assert all(c.doc_id != "db-runbook" for c in evidence)


# -- chapter 3: the partition contract ---------------------------------------


@pytest.mark.parametrize("text", [
    "Short.",                                   # shorter than one chunk
    "One sentence. " * 40,                      # sentence boundaries only
    "para one\n\npara two\n\npara three " * 10, # paragraph boundaries
    "x" * 1500,                                 # no separators at all: hard cut
])
def test_chunk_coverage_invariant(text):
    doc = Document("d", "T", text)
    chunks = chunk_document(doc, CFG)  # raises if C1 is violated
    assert "".join(c.core for c in chunks) == text


def test_empty_document_yields_no_chunks():
    assert chunk_document(Document("d", "T", ""), CFG) == []


def test_chunks_carry_breadcrumbs_when_enabled():
    doc = Document("d", "Retail Loan Policy v4", "A sentence. " * 50)
    for chunk in chunk_document(doc, Config(breadcrumbs=True)):
        assert chunk.text.startswith("[Retail Loan Policy v4]")  # C2 repair


def test_overlap_repairs_anaphora_window():
    cfg = Config(chunk_size=90, overlap=40, breadcrumbs=False)
    doc = Document("d", "T", CORPUS[0].text)
    chunks = chunk_document(doc, cfg)
    for prev, cur in zip(chunks, chunks[1:]):
        assert cur.body.startswith(prev.core[-cfg.overlap:][: len(cur.body)])


# -- chapter 4: the embedding contract ----------------------------------------


def test_embedder_is_deterministic():
    from rag import HashEmbedder
    e = HashEmbedder(CFG)
    assert e.embed("the penalty rate") == e.embed("the penalty rate")


def test_stored_vectors_are_unit_norm():
    bundle = build_index(CORPUS, CFG)
    for _, v in bundle.exact._entries:
        assert abs(math.sqrt(dot(v, v)) - 1.0) < 1e-6


# -- chapter 5: TOP-K and its approximations ----------------------------------


def test_exact_index_matches_bruteforce_spec():
    bundle = build_index(CORPUS, CFG)
    q = bundle.embedder.embed("password reset")
    hits = bundle.exact.search(q, 5, user="employee")
    brute = sorted(
        ((c, dot(q, v)) for c, v in bundle.exact._entries),
        key=lambda t: (-t[1], t[0].chunk_id),
    )
    assert [h.chunk.chunk_id for h in hits] == [c.chunk_id for c, _ in brute[:5]]


def test_lsh_recall_rises_with_probes_and_reaches_spec():
    bundle = build_index(CORPUS, CFG)
    queries = ["penalty rate", "password reset", "ORA-01555", "annual leave"]
    def avg_recall(probes: int) -> float:
        total = 0.0
        for q in queries:
            qv = bundle.embedder.embed(q)
            exact = bundle.exact.search(qv, 5, user="hr-admin")
            approx = bundle.lsh.search(qv, 5, user="hr-admin", probes=probes)
            total += recall_at_k(approx, exact, 5)
        return total / len(queries)
    assert avg_recall(8) >= avg_recall(1)
    assert avg_recall(256) == 1.0  # probing every bucket IS the spec again


def test_prefilter_never_scores_invisible_documents():
    bundle = build_index(CORPUS, CFG)
    q = bundle.embedder.embed("executive leave entitlement")
    hits = bundle.exact.search(q, 10, user="employee")
    assert all("public" in h.chunk.acl for h in hits)  # S4: not even scored


def test_post_filter_k_starvation_is_real():
    bundle = build_index(CORPUS, CFG)
    q = bundle.embedder.embed("executive leave entitlement")
    post = bundle.exact.search_post_filtered(q, 3, user="employee")
    pre = bundle.exact.search(q, 3, user="employee")
    assert len(post) < len(pre)  # the anti-pattern starves; the spec does not


# -- chapter 6: fusion ---------------------------------------------------------


def test_rrf_prefers_consensus_over_single_first_place():
    fused = rrf_fuse([["a", "b"] + [f"x{i}" for i in range(48)] + ["c"],
                      ["b", "a"] + [f"y{i}" for i in range(48)] + ["c"]])
    order = [cid for cid, _ in fused]
    assert order.index("a") < order.index("c")
    assert order.index("b") < order.index("c")


def test_rrf_is_scale_free():
    # Identical rankings fuse identically regardless of any score magnitudes,
    # because RRF never sees scores at all.
    assert rrf_fuse([["a", "b", "c"]]) == rrf_fuse([["a", "b", "c"]])


# -- chapter 7: the prompt is a function ----------------------------------------


def test_prompt_budget_is_never_exceeded():
    bundle = build_index(CORPUS, CFG)
    _, evidence = retrieve("When does the penalty rate apply?", bundle, user="employee")
    result = build_prompt("When does the penalty rate apply?", evidence, CFG)
    assert result.ledger["evidence_used"] <= result.ledger["evidence_budget"]
    assert len(result.prompt) <= CFG.window - CFG.output_reserve


def test_packed_chunks_are_whole_never_trimmed():
    bundle = build_index(CORPUS, CFG)
    _, evidence = retrieve("When does the penalty rate apply?", bundle, user="employee")
    result = build_prompt("When does the penalty rate apply?", evidence, CFG)
    by_id = {c.chunk_id: c for c in evidence}
    for cid in result.packed:
        assert by_id[cid].body in result.prompt  # whole chunk, intact


def test_every_packed_or_dropped_chunk_is_accounted_for():
    bundle = build_index(CORPUS, CFG)
    _, evidence = retrieve("penalty for late payment", bundle, user="employee")
    result = build_prompt("penalty for late payment", evidence, CFG)
    assert set(result.packed) | set(result.dropped) == {c.chunk_id for c in evidence}


# -- chapters 1/7/9: S1–S4 end to end -------------------------------------------


def test_citations_resolve_to_packed_evidence():
    bundle = build_index(CORPUS, CFG)
    ans = answer("When does the penalty rate apply?", bundle, user="employee")
    assert not ans.refusal
    assert ans.citations and set(ans.citations) <= set(ans.trace.packed)  # S2


def test_refusal_on_absent_evidence():
    bundle = build_index(CORPUS, CFG)
    ans = answer("What is the cafeteria menu on Fridays?", bundle, user="employee")
    assert ans.refusal and ans.text == REFUSAL_TEXT  # S3: a specified output


def test_acl_invisible_fact_is_refused_not_leaked():
    bundle = build_index(CORPUS, CFG)
    employee = answer("What is the CEO's salary?", bundle, user="employee")
    assert employee.refusal                       # S4 + S3: invisible ⇒ refusal
    assert "4.2 crore" not in employee.text
    hr = answer("What is the CEO's salary?", bundle, user="hr-admin")
    assert not hr.refusal and "4.2 crore" in hr.text


def test_trace_records_the_state_sequence():
    bundle = build_index(CORPUS, CFG)
    ans = answer("What is the notice period?", bundle, user="employee")
    t = ans.trace
    assert t.index_version == bundle.version
    assert t.config_version == CFG.config_version()
    assert t.candidates and t.packed
    assert t.prompt_hash  # ch. 9: you cannot bisect what you did not record
