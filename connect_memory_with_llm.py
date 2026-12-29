"""
CLI runner for Helix Medical AI using the Advanced Hybrid + Re-ranking RAG engine.
Usage:
    python connect_memory_with_llm.py "What are the essentials of diagnosis for acute coronary syndrome?"
"""

import sys

sys.stdout.reconfigure(encoding="utf-8")

from rag_engine import AdvancedMedicalRetriever, get_api_status, run_rag_query


def main() -> None:
    status = get_api_status()
    if not status.get("GROQ_API_KEY"):
        print("Error: GROQ_API_KEY is missing. Please add it to your .env file.")
        sys.exit(1)

    if len(sys.argv) > 1:
        user_query = " ".join(sys.argv[1:])
    else:
        user_query = input("Write Query Here: ")

    retriever = AdvancedMedicalRetriever(use_reranker=True)
    result = run_rag_query(
        retriever=retriever,
        query=user_query,
        mode="advanced",
        persona="Doctor Mode (Clinical, technical)",
        top_k=5,
    )

    print(f"\n[Mode: {result.mode} | Retrieval: {result.retrieval_latency_ms:.1f} ms | Rerank: {result.rerank_latency_ms:.1f} ms | Context Relevance: {result.context_relevance:.2%} | Groundedness: {result.groundedness_score:.2%}]")
    print(f"\n🤖 Helix Medical AI:\n{result.answer}\n")
    print("📚 Top Re-Ranked Sources:")
    for c in result.chunks:
        print(f"  #{c.final_rank} {c.source} (p. {c.page}) | Rerank={c.rerank_score} | Dense={c.dense_score} | BM25={c.bm25_score}")


if __name__ == "__main__":
    main()
