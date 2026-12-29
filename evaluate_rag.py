"""
Comprehensive RAG Evaluation Suite for Helix Medical AI.
Evaluates and compares:
  1. Naive Dense RAG (FAISS only)
  2. Hybrid Search (FAISS Dense + BM25 Sparse via Weighted RRF)
  3. Advanced RAG (Medical Query Expansion + Hybrid RRF + Deduplication + Cross-Encoder Re-Ranking)

Metrics computed:
  - Retrieval Accuracy (Strict Hit Rate@K & Entry Hit Rate@K)
  - Recall@K (Answer-Chunk Recall@K)
  - Precision@K
  - F1@K
  - MRR (Mean Reciprocal Rank)
  - NDCG@K (Graded Relevance: 2 = primary answer chunk, 1 = same entry page chunk, 0 = other)
  - Context Key-Fact Coverage (Context Recall)
  - Retrieval & Re-Rank Latency (ms)
  - Optional End-to-End Generation Evaluation (when GROQ_API_KEY is present and run_generation=True):
      * Answer Key-Fact Accuracy
      * Answer Semantic Similarity (vs Reference Answer)
      * Faithfulness / Groundedness
      * Answer Relevancy
      * LLM-as-a-Judge Overall Accuracy (1-5)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from rag_engine import (
    CLINICAL_RAG_PROMPT,
    AdvancedMedicalRetriever,
    RetrievedChunk,
    compute_live_telemetry,
    format_context_for_prompt,
    get_api_status,
    load_groq_llm,
)

DEFAULT_DATASET_PATH = "eval_dataset.json"
DEFAULT_RESULTS_PATH = "eval_results.json"

MODES = [
    ("naive", "1. Naive Dense (FAISS)"),
    ("hybrid", "2. Hybrid (FAISS + BM25 RRF)"),
    ("advanced", "3. Advanced (Hybrid + Cross-Encoder Re-Rank)"),
]


def _dcg(relevances: List[int]) -> float:
    return sum((2**rel - 1) / math.log2(idx + 2) for idx, rel in enumerate(relevances))


def _cosine_sim(vec_a: List[float], vec_b: List[float]) -> float:
    a = np.array(vec_a, dtype=np.float32)
    b = np.array(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _key_fact_coverage(text: str, key_facts: List[str]) -> float:
    if not key_facts:
        return 1.0
    lower = " ".join(text.lower().split())
    hits = sum(1 for kf in key_facts if kf.lower() in lower)
    return hits / len(key_facts)


def evaluate_single_query_retrieval(
    chunks: List[RetrievedChunk],
    item: Dict[str, Any],
    top_k: int,
) -> Dict[str, float]:
    primary_set = set(item["primary_doc_ids"])
    entry_set = set(item["entry_doc_ids"])
    key_facts = item.get("key_facts", [])

    retrieved_ids = [c.doc_id for c in chunks[:top_k]]
    primary_hits = [did for did in retrieved_ids if did in primary_set]
    entry_hits = [did for did in retrieved_ids if did in entry_set]

    strict_hit = 1.0 if primary_hits else 0.0
    entry_hit = 1.0 if entry_hits else 0.0

    # Capped recall over exact answer-bearing chunks so K < |primary| remains fair
    denom_recall = max(1, min(top_k, len(primary_set)))
    recall_k = len(primary_hits) / denom_recall

    # Precision over relevant entry chunks in top_k
    precision_k = len(entry_hits) / max(1, len(retrieved_ids))

    f1_k = (2 * precision_k * recall_k / (precision_k + recall_k)) if (precision_k + recall_k) > 0 else 0.0

    # MRR based on primary answer chunks (and entry-level MRR as secondary)
    mrr = 0.0
    for rank, did in enumerate(retrieved_ids, start=1):
        if did in primary_set:
            mrr = 1.0 / rank
            break

    # Graded NDCG@K: 2 for primary answer chunk, 1 for same-entry chunk, 0 otherwise
    rels = [2 if did in primary_set else (1 if did in entry_set else 0) for did in retrieved_ids]
    ideal_rels = sorted(
        ([2] * len(primary_set)) + ([1] * max(0, len(entry_set) - len(primary_set))),
        reverse=True,
    )[:top_k]
    idcg = _dcg(ideal_rels)
    ndcg_k = (_dcg(rels) / idcg) if idcg > 0 else 0.0

    combined_context = " ".join(c.content for c in chunks[:top_k])
    context_fact_recall = _key_fact_coverage(combined_context, key_facts)

    return {
        "strict_hit": strict_hit,
        "entry_hit": entry_hit,
        "recall_at_k": recall_k,
        "precision_at_k": precision_k,
        "f1_at_k": f1_k,
        "mrr": mrr,
        "ndcg_at_k": ndcg_k,
        "context_fact_recall": context_fact_recall,
    }


def _llm_judge_score(llm, question: str, reference: str, context: str, answer: str) -> Dict[str, float]:
    """Use LLM-as-a-Judge to score Accuracy, Faithfulness, and Relevancy on a 1-5 scale."""
    judge_prompt = f"""You are a strict clinical RAG evaluator. Rate the generated answer from 1 to 5 (integers or decimals) on three dimensions and return ONLY valid JSON:
- "accuracy": factual alignment with the reference answer (1=wrong/hallucinated, 5=fully accurate)
- "faithfulness": degree to which claims are grounded in the retrieved context (1=unsupported, 5=100% grounded)
- "relevancy": how directly and completely the answer addresses the question (1=off-topic, 5=complete)

Question: {question}
Reference Answer: {reference}
Retrieved Context: {context[:2500]}
Generated Answer: {answer}

Respond ONLY with JSON like: {{"accuracy": 5, "faithfulness": 5, "relevancy": 5}}"""
    try:
        resp = llm.invoke(judge_prompt)
        raw = resp.content.strip()
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start != -1 and end > start:
            parsed = json.loads(raw[start:end])
            return {
                "judge_accuracy": float(parsed.get("accuracy", 0)) / 5.0,
                "judge_faithfulness": float(parsed.get("faithfulness", 0)) / 5.0,
                "judge_relevancy": float(parsed.get("relevancy", 0)) / 5.0,
            }
    except Exception:
        pass
    return {}


def run_evaluation(
    dataset_path: str = DEFAULT_DATASET_PATH,
    results_path: str = DEFAULT_RESULTS_PATH,
    top_k: int = 5,
    run_generation: bool = False,
    max_gen_queries: int = 10,
    retriever: Optional[AdvancedMedicalRetriever] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Run full comparative evaluation across Naive, Hybrid, and Advanced (Hybrid + Re-Rank) pipelines."""
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset: List[Dict[str, Any]] = json.load(f)

    if retriever is None:
        retriever = AdvancedMedicalRetriever(use_reranker=True)

    llm = load_groq_llm() if run_generation else None
    gen_enabled = bool(run_generation and llm is not None)

    summary_rows: List[Dict[str, Any]] = []
    per_query_records: List[Dict[str, Any]] = []

    total_steps = len(MODES) * len(dataset)
    step_idx = 0

    for mode_key, mode_label in MODES:
        mode_metrics: List[Dict[str, float]] = []
        for q_idx, item in enumerate(dataset):
            step_idx += 1
            if progress_callback:
                progress_callback(step_idx / total_steps, f"{mode_label} -> {item['id']}")

            chunks, meta = retriever.retrieve(
                query=item["question"],
                mode=mode_key,
                top_k=top_k,
            )
            m = evaluate_single_query_retrieval(chunks, item, top_k=top_k)
            m["retrieval_ms"] = meta["retrieval_latency_ms"]
            m["rerank_ms"] = meta["rerank_latency_ms"]
            m["total_retrieval_ms"] = meta["retrieval_latency_ms"] + meta["rerank_latency_ms"]

            rec: Dict[str, Any] = {
                "mode": mode_key,
                "mode_label": mode_label,
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "top_sources": [f"{c.source} (p.{c.page})" for c in chunks],
                "top_rerank_scores": [c.rerank_score for c in chunks],
                **m,
            }

            if gen_enabled and q_idx < max_gen_queries:
                ctx_str = format_context_for_prompt(chunks)
                prompt = CLINICAL_RAG_PROMPT.format(
                    context=ctx_str,
                    question=item["question"],
                    persona="Doctor Mode (Clinical, technical)",
                    language="English",
                )
                t0 = time.perf_counter()
                resp = llm.invoke(prompt)
                gen_ms = (time.perf_counter() - t0) * 1000.0
                ans = resp.content if hasattr(resp, "content") else str(resp)

                body = ans.split("Suggested Follow-ups:")[0].strip()
                ans_fact_acc = _key_fact_coverage(body, item.get("key_facts", []))
                ctx_rel, grounded = compute_live_telemetry(ans, chunks)

                ans_vec = retriever.embeddings.embed_query(body)
                ref_vec = retriever.embeddings.embed_query(item["reference_answer"])
                q_vec = retriever.embeddings.embed_query(item["question"])
                sem_acc = max(0.0, _cosine_sim(ans_vec, ref_vec))
                ans_rel = max(0.0, _cosine_sim(ans_vec, q_vec))

                judge = _llm_judge_score(llm, item["question"], item["reference_answer"], ctx_str, body)

                gen_metrics = {
                    "answer_fact_accuracy": ans_fact_acc,
                    "answer_semantic_similarity": sem_acc,
                    "faithfulness": grounded,
                    "answer_relevancy": ans_rel,
                    "context_relevance": ctx_rel,
                    "gen_ms": gen_ms,
                    **judge,
                }
                m.update(gen_metrics)
                rec.update(gen_metrics)
                rec["generated_answer"] = body[:500]

            mode_metrics.append(m)
            per_query_records.append(rec)

        def _avg(key: str) -> Optional[float]:
            vals = [row[key] for row in mode_metrics if key in row]
            return round(float(np.mean(vals)), 4) if vals else None

        summary = {
            "mode": mode_key,
            "mode_label": mode_label,
            "queries_evaluated": len(dataset),
            "top_k": top_k,
            "accuracy_strict_hit_rate": _avg("strict_hit"),
            "accuracy_entry_hit_rate": _avg("entry_hit"),
            "recall_at_k": _avg("recall_at_k"),
            "precision_at_k": _avg("precision_at_k"),
            "f1_at_k": _avg("f1_at_k"),
            "mrr": _avg("mrr"),
            "ndcg_at_k": _avg("ndcg_at_k"),
            "context_fact_recall": _avg("context_fact_recall"),
            "avg_retrieval_ms": _avg("retrieval_ms"),
            "avg_rerank_ms": _avg("rerank_ms"),
            "avg_total_retrieval_ms": _avg("total_retrieval_ms"),
            "generation_evaluated": gen_enabled,
            "answer_fact_accuracy": _avg("answer_fact_accuracy"),
            "answer_semantic_similarity": _avg("answer_semantic_similarity"),
            "faithfulness": _avg("faithfulness"),
            "answer_relevancy": _avg("answer_relevancy"),
            "judge_accuracy": _avg("judge_accuracy"),
            "judge_faithfulness": _avg("judge_faithfulness"),
            "judge_relevancy": _avg("judge_relevancy"),
        }
        summary_rows.append(summary)

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_path": dataset_path,
        "num_queries": len(dataset),
        "top_k": top_k,
        "reranker_model": retriever.reranker_model_name if retriever.reranker_loaded else "fallback-lexical",
        "embedding_model": retriever.embedding_model_name,
        "generation_evaluated": gen_enabled,
        "summary": summary_rows,
        "per_query": per_query_records,
    }

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def print_summary_table(report: Dict[str, Any]) -> None:
    print(f"\n=== Helix Medical AI - RAG Evaluation Report (K={report['top_k']}, N={report['num_queries']}) ===")
    print(f"Embedding: {report['embedding_model']} | Reranker: {report['reranker_model']} | Generation Eval: {report['generation_evaluated']}\n")
    header = f"{'Pipeline':<44} | {'Acc(Hit@K)':>10} | {'Recall@K':>8} | {'Prec@K':>7} | {'F1@K':>6} | {'MRR':>6} | {'NDCG@K':>7} | {'CtxFact':>7} | {'Latency':>9}"
    print(header)
    print("-" * len(header))
    for row in report["summary"]:
        print(
            f"{row['mode_label']:<44} | "
            f"{row['accuracy_strict_hit_rate']*100:>9.1f}% | "
            f"{row['recall_at_k']*100:>7.1f}% | "
            f"{row['precision_at_k']*100:>6.1f}% | "
            f"{row['f1_at_k']*100:>5.1f}% | "
            f"{row['mrr']:>6.3f} | "
            f"{row['ndcg_at_k']:>7.3f} | "
            f"{row['context_fact_recall']*100:>6.1f}% | "
            f"{row['avg_total_retrieval_ms']:>7.1f}ms"
        )
    if report["generation_evaluated"]:
        print("\n--- End-to-End Generation Metrics ---")
        for row in report["summary"]:
            print(
                f"{row['mode_label']:<44} | "
                f"FactAcc={((row['answer_fact_accuracy'] or 0)*100):.1f}% | "
                f"SemSim={((row['answer_semantic_similarity'] or 0)*100):.1f}% | "
                f"Faithful={((row['faithfulness'] or 0)*100):.1f}% | "
                f"JudgeAcc={((row['judge_accuracy'] or 0)*100):.1f}%"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Naive vs Hybrid vs Advanced Re-Ranked RAG.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--with-llm", action="store_true", help="Also run end-to-end LLM generation + LLM-as-a-Judge (requires GROQ_API_KEY in .env)")
    parser.add_argument("--max-gen", type=int, default=10)
    args = parser.parse_args()

    api_status = get_api_status()
    run_gen = bool(args.with_llm and api_status.get("GROQ_API_KEY"))
    if args.with_llm and not api_status.get("GROQ_API_KEY"):
        print("Note: GROQ_API_KEY missing in .env; running retrieval evaluation only.")

    rep = run_evaluation(top_k=args.top_k, run_generation=run_gen, max_gen_queries=args.max_gen)
    print_summary_table(rep)
