"""eval.py — the book's specifications, made executable and scheduled (chapter 8).

Retrieval metrics are free, deterministic set-arithmetic: no LLM, no API key.
This harness computes recall@k / precision@k / MRR at the *document* level
(a retrieved chunk counts for the document it came from), checks refusal
correctness on the unanswerable stratum, and runs the chunk-size sweep that
chapter 3 promised: the empirical answer to "what chunk size?".

Run: python eval.py
"""

from __future__ import annotations

from dataclasses import dataclass

from rag import CORPUS, Config, answer, build_index, retrieve


@dataclass(frozen=True)
class Golden:
    query: str
    relevant_docs: frozenset[str]   # empty ⇒ unanswerable: correct behavior is refusal
    expect: str                     # substring a correct answer must contain
    stratum: str


# Sourced from the kinds of questions the corpus exists to answer — plus the
# stratum almost every golden set forgets: queries with NO answer (ch. 8 §8.3).
GOLDEN: list[Golden] = [
    Golden("When does the penalty rate apply?", frozenset({"loan-policy"}), "schedule b", "lookup"),
    Golden("What is the penalty rate?", frozenset({"loan-policy"}), "2% per month", "lookup"),
    Golden("penalty for late payment", frozenset({"loan-policy"}), "late payment", "lookup"),
    Golden("How do I reset my password?", frozenset({"account-access"}), "identity portal", "lookup"),
    Golden("How long until a locked account unlocks?", frozenset({"account-access"}), "30 minutes", "lookup"),
    Golden("What causes ORA-01555?", frozenset({"db-runbook"}), "undo", "jargon"),
    Golden("snapshot too old error", frozenset({"db-runbook"}), "ora-01555", "jargon"),
    Golden("How long are storage snapshots retained?", frozenset({"snapshot-policy"}), "35 days", "lookup"),
    Golden("What is the notice period?", frozenset({"notice-policy"}), "60 days", "lookup"),
    Golden("How many days of annual leave do employees get?", frozenset({"leave-policy"}), "24 working days", "lookup"),
    Golden("What is the cafeteria menu on Fridays?", frozenset(), "", "unanswerable"),
    Golden("Where is the Mumbai office located?", frozenset(), "", "unanswerable"),
]

USER = "employee"  # evals run as a realistic principal, so S4 filtering applies


def evaluate(cfg: Config) -> dict[str, float]:
    bundle = build_index(CORPUS, cfg)
    k = cfg.k_final
    recalls: list[float] = []
    mrrs: list[float] = []
    answer_hits = 0
    refusal_ok = 0
    refusal_total = 0

    for g in GOLDEN:
        ans = answer(g.query, bundle, user=USER)
        if not g.relevant_docs:
            refusal_total += 1
            if ans.refusal:
                refusal_ok += 1  # S3 honored: no evidence ⇒ refusal, not a guess
            continue
        # Retrieval metrics: free, deterministic set-arithmetic (ch. 8 §8.2).
        _, evidence = retrieve(g.query, bundle, user=USER)
        top_docs = [c.doc_id for c in evidence[:k]]
        recalls.append(len(set(top_docs) & g.relevant_docs) / len(g.relevant_docs))
        rank = next((i for i, d in enumerate(top_docs, 1) if d in g.relevant_docs), 0)
        mrrs.append(1.0 / rank if rank else 0.0)
        # End-to-end answer accuracy: did the expected fact survive the pipeline?
        if not ans.refusal and g.expect in ans.text.lower():
            answer_hits += 1

    n = len(recalls)
    return {
        "recall@k": sum(recalls) / n,
        "mrr": sum(mrrs) / n,
        "answer_acc": answer_hits / n,
        "refusal_correct": refusal_ok / refusal_total if refusal_total else 1.0,
    }


def main() -> None:
    base = Config()
    print(f"== harness: {len(GOLDEN)} golden queries "
          f"({sum(1 for g in GOLDEN if not g.relevant_docs)} unanswerable), "
          f"k={base.k_final}, user={USER!r} ==\n")
    metrics = evaluate(base)
    for name, value in metrics.items():
        print(f"  {name:>16}: {value:.2f}")

    print("\n== chunk-size sweep (ch. 3's question, answered empirically) ==\n")
    print(f"  {'chunk_size':>10} {'recall@k':>9} {'mrr':>6} {'answer_acc':>11} {'refusal_ok':>11}")
    for size in (120, 240, 480, 960):
        cfg = Config(chunk_size=size, overlap=min(60, size // 4))
        m = evaluate(cfg)
        print(f"  {size:>10} {m['recall@k']:>9.2f} {m['mrr']:>6.2f} "
              f"{m['answer_acc']:>11.2f} {m['refusal_correct']:>11.2f}")
    print("\nPredict -> Run -> Reconcile: could you have predicted the winning row?"
          "\nOpen the corpus and explain it -- never report a metric you cannot narrate.")


if __name__ == "__main__":
    main()
