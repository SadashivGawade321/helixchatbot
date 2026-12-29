"""
Advanced Medical RAG Engine for Helix Medical AI.
Supports:
1. Naive Dense Retrieval (FAISS)
2. Hybrid Retrieval (FAISS Dense + BM25 Sparse with Weighted Reciprocal Rank Fusion)
3. Two-Stage Advanced Retrieval (Medical Query Expansion + Hybrid RRF + Cross-Encoder Re-Ranking + Deduplication)
4. Grounded Clinical Generation (Groq Llama 3.3 70B & Google Gemini 2.5 Flash Vision)
5. Lightweight Live Groundedness & Context Relevance Telemetry
"""

from __future__ import annotations

import io
import math
import os
import pickle
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from dotenv import dotenv_values, find_dotenv, load_dotenv, set_key
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

# Default paths & models
DEFAULT_FAISS_PATH = "vectorstore/db_faiss"
DEFAULT_BM25_CACHE_PATH = "vectorstore/bm25_index.pkl"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_MODEL_FALLBACKS = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
]
DEFAULT_GEMINI_VISION_MODEL = "gemini-2.5-flash"

SUPPORTED_LANGUAGES: Dict[str, Dict[str, str]] = {
    "English": {
        "code": "en",
        "native": "English",
        "prompt_instruction": "English",
    },
    "Hindi": {
        "code": "hi",
        "native": "हिन्दी (Hindi)",
        "prompt_instruction": "Hindi (हिन्दी) in clear Devanagari script",
    },
    "Marathi": {
        "code": "mr",
        "native": "मराठी (Marathi)",
        "prompt_instruction": "Marathi (मराठी) in clear Devanagari script",
    },
}

# Common clinical abbreviations -> expansions to improve both sparse and dense recall
MEDICAL_ABBREVIATIONS: Dict[str, str] = {
    "mi": "myocardial infarction heart attack",
    "acs": "acute coronary syndrome",
    "htn": "hypertension high blood pressure",
    "dm": "diabetes mellitus",
    "t1dm": "type 1 diabetes mellitus",
    "t2dm": "type 2 diabetes mellitus",
    "copd": "chronic obstructive pulmonary disease",
    "chf": "congestive heart failure",
    "hf": "heart failure",
    "cad": "coronary artery disease",
    "uti": "urinary tract infection",
    "gerd": "gastroesophageal reflux disease",
    "tb": "tuberculosis",
    "ra": "rheumatoid arthritis",
    "sle": "systemic lupus erythematosus",
    "ckd": "chronic kidney disease",
    "aki": "acute kidney injury",
    "afib": "atrial fibrillation",
    "dvt": "deep vein thrombosis",
    "pe": "pulmonary embolism",
    "bp": "blood pressure",
    "sob": "shortness of breath dyspnea",
    "cva": "cerebrovascular accident stroke",
    "tia": "transient ischemic attack",
    "iga": "immunoglobulin a",
    "bph": "benign prostatic hyperplasia",
    "pcos": "polycystic ovary syndrome",
    "ibd": "inflammatory bowel disease",
    "ibs": "irritable bowel syndrome",
    "ms": "multiple sclerosis",
    "hiv": "human immunodeficiency virus",
    "aids": "acquired immunodeficiency syndrome",
    "ercp": "endoscopic retrograde cholangiopancreatography",
    "an": "anemia",
    "gi": "gastrointestinal",
    "cns": "central nervous system",
    "nsaid": "nonsteroidal anti-inflammatory drug",
    "ace": "angiotensin converting enzyme",
}

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "of", "in", "to", "for", "with",
    "on", "at", "from", "by", "about", "as", "into", "like", "through",
    "after", "over", "between", "out", "against", "during", "without",
    "before", "under", "around", "among", "and", "or", "but", "if",
    "while", "what", "which", "who", "whom", "this", "that", "these",
    "those", "how", "why", "when", "where", "there", "their", "its",
}


@dataclass
class RetrievedChunk:
    doc_id: str
    content: str
    source: str
    page: Any
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    final_rank: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RAGResponse:
    answer: str
    chunks: List[RetrievedChunk]
    original_query: str
    expanded_query: str
    mode: str
    retrieval_latency_ms: float
    rerank_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    context_relevance: float
    groundedness_score: float


# =========================
# ENV & API KEY HELPERS
# =========================
def get_env_file_path() -> Path:
    found = find_dotenv(usecwd=True)
    if found:
        return Path(found)
    return Path(".env")


def reload_env() -> Dict[str, str]:
    env_path = get_env_file_path()
    if env_path.exists():
        load_dotenv(env_path, override=True)

    key_names = [
        "GROQ_API_KEY",
        "GOOGLE_API_KEY",
        "HUGGINGFACEHUB_API_TOKEN",
        "COHERE_API_KEY",
    ]

    # Support Streamlit Community Cloud / st.secrets when deployed
    try:
        import streamlit as st

        for k in key_names:
            if not os.environ.get(k, "").strip() and k in st.secrets:
                val = str(st.secrets[k]).strip()
                if val:
                    os.environ[k] = val
    except Exception:
        pass

    return {k: os.environ.get(k, "").strip() for k in key_names}


def save_api_key_to_env(key_name: str, key_value: str) -> None:
    env_path = get_env_file_path()
    if not env_path.exists():
        env_path.write_text("", encoding="utf-8")
    clean_val = key_value.strip()
    set_key(str(env_path), key_name, clean_val, quote_mode="never")
    os.environ[key_name] = clean_val


def get_api_status() -> Dict[str, bool]:
    keys = reload_env()
    return {k: bool(v and not v.startswith("your_")) for k, v in keys.items()}


# =========================
# TEXT & QUERY UTILITIES
# =========================
def tokenize_medical(text: str) -> List[str]:
    """Medical-aware tokenizer keeping alphanumeric tokens and splitting hyphenated terms."""
    text = text.lower()
    raw_tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text)
    tokens: List[str] = []
    for tok in raw_tokens:
        if tok in STOPWORDS or len(tok) <= 1:
            continue
        tokens.append(tok)
        if "-" in tok:
            for part in tok.split("-"):
                if part and part not in STOPWORDS and len(part) > 1:
                    tokens.append(part)
    return tokens


def expand_medical_query(query: str) -> str:
    """Expand recognized medical acronyms/abbreviations without losing original terms."""
    words = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", query)
    expansions: List[str] = []
    lower_query = query.lower()
    for w in words:
        lw = w.lower()
        if lw in MEDICAL_ABBREVIATIONS:
            exp = MEDICAL_ABBREVIATIONS[lw]
            if exp not in lower_query:
                expansions.append(exp)
    if expansions:
        return f"{query} ({' '.join(expansions)})"
    return query


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _jaccard_similarity(text_a: str, text_b: str) -> float:
    set_a = set(tokenize_medical(text_a))
    set_b = set(tokenize_medical(text_b))
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


# =========================
# HYBRID RETRIEVER + RERANKER
# =========================
class AdvancedMedicalRetriever:
    """
    Two-stage retrieval engine combining:
    - FAISS Dense Vector Search
    - BM25 Sparse Keyword Search
    - Weighted Reciprocal Rank Fusion (RRF)
    - Cross-Encoder Re-Ranking
    """

    def __init__(
        self,
        faiss_path: str = DEFAULT_FAISS_PATH,
        bm25_cache_path: str = DEFAULT_BM25_CACHE_PATH,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        reranker_model_name: str = DEFAULT_RERANKER_MODEL,
        use_reranker: bool = True,
    ) -> None:
        self.faiss_path = faiss_path
        self.bm25_cache_path = bm25_cache_path
        self.embedding_model_name = embedding_model_name
        self.reranker_model_name = reranker_model_name

        self.embeddings = self._init_embeddings()
        self.db = FAISS.load_local(
            self.faiss_path,
            self.embeddings,
            allow_dangerous_deserialization=True,
        )

        self.doc_ids: List[str] = []
        self.docs_by_id: Dict[str, Document] = {}
        self.bm25: BM25Okapi
        self._init_bm25()

        self.reranker = None
        self.reranker_loaded = False
        if use_reranker:
            self._init_reranker()

    def _init_embeddings(self) -> HuggingFaceEmbeddings:
        """Load embedding model from local HF cache first to avoid slow offline hub retries."""
        try:
            return HuggingFaceEmbeddings(
                model_name=self.embedding_model_name,
                model_kwargs={"local_files_only": True},
            )
        except Exception:
            return HuggingFaceEmbeddings(model_name=self.embedding_model_name)

    def _init_bm25(self) -> None:
        """Build or load cached BM25 index synced with the FAISS docstore."""
        total_docs = len(self.db.index_to_docstore_id)
        for idx in range(total_docs):
            doc_id = self.db.index_to_docstore_id[idx]
            doc = self.db.docstore.search(doc_id)
            if isinstance(doc, Document):
                self.doc_ids.append(doc_id)
                self.docs_by_id[doc_id] = doc

        cache_file = Path(self.bm25_cache_path)
        if cache_file.exists():
            try:
                with open(cache_file, "rb") as f:
                    payload = pickle.load(f)
                if payload.get("count") == len(self.doc_ids) and payload.get("doc_ids") == self.doc_ids:
                    self.bm25 = payload["bm25"]
                    return
            except Exception:
                pass

        tokenized_corpus = [tokenize_medical(self.docs_by_id[did].page_content) for did in self.doc_ids]
        self.bm25 = BM25Okapi(tokenized_corpus)
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_file, "wb") as f:
                pickle.dump({"count": len(self.doc_ids), "doc_ids": self.doc_ids, "bm25": self.bm25}, f)
        except Exception:
            pass

    def _init_reranker(self) -> None:
        """Load Cross-Encoder reranker (tries local cache first, then HuggingFace)."""
        try:
            from sentence_transformers import CrossEncoder

            try:
                self.reranker = CrossEncoder(self.reranker_model_name, local_files_only=True)
            except Exception:
                self.reranker = CrossEncoder(self.reranker_model_name)
            self.reranker_loaded = True
        except Exception:
            self.reranker = None
            self.reranker_loaded = False

    def _doc_to_chunk(self, doc_id: str, doc: Document) -> RetrievedChunk:
        src = os.path.basename(str(doc.metadata.get("source", "Unknown Source")))
        page = doc.metadata.get("page", "N/A")
        return RetrievedChunk(
            doc_id=doc_id,
            content=doc.page_content,
            source=src,
            page=page,
            metadata=dict(doc.metadata),
        )

    def _dense_search(self, query: str, k: int) -> List[Tuple[str, float]]:
        """Run FAISS similarity search returning (doc_id, normalized_similarity_0_to_1)."""
        q_vec = self.embeddings.embed_query(query)
        q_arr = np.array([q_vec], dtype=np.float32)
        distances, indices = self.db.index.search(q_arr, k)
        results: List[Tuple[str, float]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            doc_id = self.db.index_to_docstore_id[int(idx)]
            # FAISS L2 distance -> monotonic similarity in (0, 1]
            sim = float(1.0 / (1.0 + max(0.0, float(dist))))
            results.append((doc_id, sim))
        return results

    def _bm25_search(self, query: str, k: int) -> List[Tuple[str, float]]:
        """Run BM25 sparse lexical search returning (doc_id, raw_bm25_score)."""
        q_tokens = tokenize_medical(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        top_indices = np.argsort(scores)[::-1][:k]
        results: List[Tuple[str, float]] = []
        max_score = float(scores[top_indices[0]]) if len(top_indices) > 0 and scores[top_indices[0]] > 0 else 1.0
        for idx in top_indices:
            sc = float(scores[idx])
            if sc <= 0:
                continue
            results.append((self.doc_ids[int(idx)], sc / max_score))
        return results

    def retrieve(
        self,
        query: str,
        mode: str = "advanced",
        top_k: int = 5,
        candidate_k: int = 25,
        rerank_pool: int = 18,
        dense_weight: float = 0.55,
        use_query_expansion: bool = True,
        dedup_threshold: float = 0.85,
    ) -> Tuple[List[RetrievedChunk], Dict[str, Any]]:
        """
        Retrieve top_k chunks using one of:
        - 'naive': FAISS dense search only
        - 'hybrid': Dense + BM25 fused via Weighted RRF
        - 'advanced': Query Expansion + Hybrid RRF + Deduplication + Cross-Encoder Re-Ranking
        """
        t0 = time.perf_counter()
        expanded_query = expand_medical_query(query) if (use_query_expansion and mode != "naive") else query

        if mode == "naive":
            dense_hits = self._dense_search(query, k=top_k)
            chunks: List[RetrievedChunk] = []
            for rank, (did, d_score) in enumerate(dense_hits, start=1):
                chunk = self._doc_to_chunk(did, self.docs_by_id[did])
                chunk.dense_score = round(d_score, 4)
                chunk.final_rank = rank
                chunks.append(chunk)
            t1 = time.perf_counter()
            return chunks, {
                "expanded_query": query,
                "retrieval_latency_ms": (t1 - t0) * 1000.0,
                "rerank_latency_ms": 0.0,
                "reranker_used": False,
            }

        # Hybrid stage (used by both 'hybrid' and 'advanced')
        dense_hits = self._dense_search(expanded_query, k=candidate_k)
        bm25_hits = self._bm25_search(expanded_query, k=candidate_k)

        dense_scores = {did: sc for did, sc in dense_hits}
        bm25_scores = {did: sc for did, sc in bm25_hits}
        dense_ranks = {did: r for r, (did, _) in enumerate(dense_hits, start=1)}
        bm25_ranks = {did: r for r, (did, _) in enumerate(bm25_hits, start=1)}

        rrf_k = 60.0
        sparse_weight = 1.0 - dense_weight
        all_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())

        fused: List[Tuple[str, float]] = []
        for did in all_ids:
            rrf = 0.0
            if did in dense_ranks:
                rrf += dense_weight * (1.0 / (rrf_k + dense_ranks[did]))
            if did in bm25_ranks:
                rrf += sparse_weight * (1.0 / (rrf_k + bm25_ranks[did]))
            fused.append((did, rrf))
        fused.sort(key=lambda x: x[1], reverse=True)

        # Deduplicate overlapping chunks while preserving top-ranked candidates
        pool_limit = top_k if mode == "hybrid" else rerank_pool
        selected_candidates: List[RetrievedChunk] = []
        for did, rrf_val in fused:
            doc = self.docs_by_id[did]
            if any(_jaccard_similarity(doc.page_content, c.content) >= dedup_threshold for c in selected_candidates):
                continue
            chunk = self._doc_to_chunk(did, doc)
            chunk.dense_score = round(dense_scores[did], 4) if did in dense_scores else 0.0
            chunk.bm25_score = round(bm25_scores[did], 4) if did in bm25_scores else 0.0
            chunk.rrf_score = round(rrf_val, 5)
            selected_candidates.append(chunk)
            if len(selected_candidates) >= pool_limit:
                break

        t_retrieval = time.perf_counter()

        if mode == "hybrid":
            for rank, c in enumerate(selected_candidates, start=1):
                c.final_rank = rank
            return selected_candidates, {
                "expanded_query": expanded_query,
                "retrieval_latency_ms": (t_retrieval - t0) * 1000.0,
                "rerank_latency_ms": 0.0,
                "reranker_used": False,
            }

        # Advanced stage: Cross-Encoder Re-Ranking
        t_rerank_start = time.perf_counter()
        reranker_used = False
        if self.reranker is not None and selected_candidates:
            pairs = [(query, c.content) for c in selected_candidates]
            raw_scores = self.reranker.predict(pairs)
            for c, raw in zip(selected_candidates, raw_scores):
                c.rerank_score = round(_sigmoid(float(raw)), 4)
            selected_candidates.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)
            reranker_used = True
        else:
            # Graceful fallback if cross-encoder unavailable: lexical + RRF composite
            q_toks = set(tokenize_medical(query))
            for c in selected_candidates:
                c_toks = set(tokenize_medical(c.content))
                overlap = len(q_toks & c_toks) / max(1, len(q_toks))
                c.rerank_score = round(0.6 * (c.rrf_score or 0.0) * 30.0 + 0.4 * overlap, 4)
            selected_candidates.sort(key=lambda c: c.rerank_score or 0.0, reverse=True)

        final_chunks = selected_candidates[:top_k]
        for rank, c in enumerate(final_chunks, start=1):
            c.final_rank = rank
        t_rerank_end = time.perf_counter()

        return final_chunks, {
            "expanded_query": expanded_query,
            "retrieval_latency_ms": (t_retrieval - t0) * 1000.0,
            "rerank_latency_ms": (t_rerank_end - t_rerank_start) * 1000.0,
            "reranker_used": reranker_used,
        }


# =========================
# GROUNDEDNESS & PROMPTING
# =========================
CLINICAL_RAG_PROMPT = PromptTemplate(
    template="""You are Helix the Chatbot, an evidence-based Hospital AI assistant.
Response Style: {persona}
- If "Doctor Mode": use precise clinical terminology, pathophysiology, diagnostic criteria, and structured clinical detail.
- If "Patient Mode": use clear, empathetic, plain-language explanations avoiding dense jargon while remaining medically accurate.

Output Language: Write your ENTIRE response (including headings and follow-ups) in {language}.

STRICT GROUNDING RULES:
1. Answer ONLY using facts supported by the Retrieved Medical Context below.
2. Cite sources inline after key clinical claims using the format [Source X: filename, p. page] (keep source filenames in English).
3. If the context does not contain enough information to answer part of the question, state explicitly in {language} what is not covered in the provided sources—never fabricate medical facts or dosages.
4. At the end of your response, provide 3 concise bullet points for follow-up questions in {language} under a heading labeled **Suggested Follow-ups:** (or its natural equivalent in {language}).

Retrieved Medical Context:
{context}

Question: {question}

Answer ({language}):""",
    input_variables=["context", "question", "persona", "language"],
)


def format_context_for_prompt(chunks: List[RetrievedChunk]) -> str:
    blocks = []
    for c in chunks:
        blocks.append(f"[Source {c.final_rank}: {c.source}, p. {c.page}]\n{c.content}")
    return "\n\n".join(blocks)


def compute_live_telemetry(answer: str, chunks: List[RetrievedChunk]) -> Tuple[float, float]:
    """
    Compute lightweight deterministic telemetry for every live chat response:
    - context_relevance: average rerank_score (or dense/RRF score) of top chunks [0..1]
    - groundedness_score: fraction of substantive answer content words grounded in context [0..1]
    """
    if not chunks:
        return 0.0, 0.0

    rel_scores = []
    for c in chunks:
        if c.rerank_score is not None:
            rel_scores.append(c.rerank_score)
        elif c.dense_score is not None:
            rel_scores.append(c.dense_score)
        elif c.rrf_score is not None:
            rel_scores.append(min(1.0, c.rrf_score * 35.0))
    context_relevance = float(np.mean(rel_scores)) if rel_scores else 0.0

    # Groundedness: check content-token support of the main answer body (before Suggested Follow-ups)
    body = answer.split("Suggested Follow-ups:")[0]
    context_tokens = set()
    for c in chunks:
        context_tokens.update(tokenize_medical(c.content))

    ans_tokens = [t for t in tokenize_medical(body) if len(t) >= 4]
    if not ans_tokens:
        return round(context_relevance, 4), 0.0
    supported = sum(1 for t in ans_tokens if t in context_tokens)
    groundedness = min(1.0, supported / len(ans_tokens))
    return round(context_relevance, 4), round(groundedness, 4)


def load_groq_llm(model_name: str = DEFAULT_GROQ_MODEL, temperature: float = 0.2):
    keys = reload_env()
    if not keys["GROQ_API_KEY"]:
        return None
    from langchain_groq import ChatGroq

    return ChatGroq(model=model_name, temperature=temperature, api_key=keys["GROQ_API_KEY"])


def load_gemini_llm(model_name: str = DEFAULT_GEMINI_VISION_MODEL, temperature: float = 0.3):
    keys = reload_env()
    if not keys["GOOGLE_API_KEY"]:
        return None
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=model_name, temperature=temperature, google_api_key=keys["GOOGLE_API_KEY"])


def load_groq_client():
    keys = reload_env()
    if not keys["GROQ_API_KEY"]:
        return None
    from groq import Groq

    return Groq(api_key=keys["GROQ_API_KEY"])


def extract_text_content(content: Any) -> str:
    """Normalize LangChain message content (str or list of content blocks) into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p).strip()
    return str(content)


def invoke_llm_with_fallback(prompt_text: str, preferred_model: str = DEFAULT_GROQ_MODEL) -> str:
    """Invoke preferred Groq/Gemini model with automatic fallback across active Groq & Gemini models."""
    errors: List[str] = []

    if preferred_model.startswith("gemini"):
        gemini = load_gemini_llm(model_name=preferred_model)
        if gemini is not None:
            try:
                return extract_text_content(gemini.invoke(prompt_text).content)
            except Exception as exc:
                errors.append(f"{preferred_model}: {exc}")

    candidates = [preferred_model] + [m for m in GROQ_MODEL_FALLBACKS if m != preferred_model]
    for model_id in candidates:
        if model_id.startswith("gemini"):
            continue
        llm = load_groq_llm(model_name=model_id)
        if llm is None:
            break
        try:
            resp = llm.invoke(prompt_text)
            return extract_text_content(resp.content if hasattr(resp, "content") else resp)
        except Exception as exc:
            errors.append(f"{model_id}: {exc}")
            continue

    # Last-resort fallback to Gemini if Groq models failed or key missing
    gemini = load_gemini_llm(model_name=DEFAULT_GEMINI_VISION_MODEL)
    if gemini is not None:
        try:
            return extract_text_content(gemini.invoke(prompt_text).content)
        except Exception as exc:
            errors.append(f"{DEFAULT_GEMINI_VISION_MODEL}: {exc}")

    raise RuntimeError(
        "No configured LLM model succeeded. Check your GROQ_API_KEY / GOOGLE_API_KEY in .env. Details: "
        + " | ".join(errors)
    )


def prepare_english_retrieval_query(query: str, preferred_model: str = DEFAULT_GROQ_MODEL) -> str:
    """Translate non-English (e.g., Hindi/Marathi Devanagari) queries into English medical search terms for retrieval."""
    has_devanagari = bool(re.search(r"[\u0900-\u097F]", query))
    if not has_devanagari:
        return query
    try:
        prompt = (
            "Translate the following medical question into concise English clinical search terms "
            "(output ONLY the English question/keywords, no explanation):\n\n"
            f"{query}"
        )
        translated = invoke_llm_with_fallback(prompt, preferred_model=preferred_model).strip()
        return translated if translated else query
    except Exception:
        return query


def translate_medical_answer(
    answer_text: str,
    target_language: str,
    preferred_model: str = DEFAULT_GROQ_MODEL,
) -> str:
    """Translate an existing clinical answer cleanly into English, Hindi, or Marathi while keeping source citations."""
    lang_info = SUPPORTED_LANGUAGES.get(target_language, SUPPORTED_LANGUAGES["English"])
    lang_inst = lang_info["prompt_instruction"]
    prompt = (
        f"Translate the following medical response accurately into {lang_inst}. "
        "Preserve all markdown structure, clinical accuracy, numbers/dosages, and [Source X: filename, p. page] citations verbatim. "
        "Output ONLY the translated response:\n\n"
        f"{answer_text}"
    )
    return invoke_llm_with_fallback(prompt, preferred_model=preferred_model)


def clean_text_for_tts(text: str) -> str:
    """Strip markdown symbols and inline source brackets so AI voice reads cleanly."""
    cleaned = re.sub(r"\[Source\s*\d+:[^\]]+\]", "", text)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"[`*_>#~]+", " ", cleaned)
    cleaned = re.sub(r"^\s*[-•]+\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:3500]


def synthesize_speech_mp3(text: str, lang_code: str = "en") -> bytes:
    """Generate MP3 audio bytes for English ('en'), Hindi ('hi'), or Marathi ('mr') using gTTS."""
    from gtts import gTTS

    spoken = clean_text_for_tts(text)
    if not spoken:
        spoken = "No text available to read."
    if lang_code not in {"en", "hi", "mr"}:
        lang_code = "en"
    buf = io.BytesIO()
    gTTS(text=spoken, lang=lang_code, slow=False).write_to_fp(buf)
    return buf.getvalue()


def run_rag_query(
    retriever: AdvancedMedicalRetriever,
    query: str,
    mode: str = "advanced",
    persona: str = "Doctor Mode (Clinical, technical)",
    top_k: int = 5,
    dense_weight: float = 0.55,
    use_query_expansion: bool = True,
    groq_model: str = DEFAULT_GROQ_MODEL,
    language: str = "English",
) -> RAGResponse:
    """Execute end-to-end multilingual retrieval + grounded generation."""
    t_total_start = time.perf_counter()

    keys = reload_env()
    if not keys["GROQ_API_KEY"] and not keys["GOOGLE_API_KEY"]:
        raise RuntimeError(
            "GROQ_API_KEY / GOOGLE_API_KEY is not configured. Please add your key in the .env file."
        )

    retrieval_query = prepare_english_retrieval_query(query, preferred_model=groq_model)
    chunks, meta = retriever.retrieve(
        query=retrieval_query,
        mode=mode,
        top_k=top_k,
        dense_weight=dense_weight,
        use_query_expansion=use_query_expansion,
    )

    lang_info = SUPPORTED_LANGUAGES.get(language, SUPPORTED_LANGUAGES["English"])
    lang_instruction = lang_info["prompt_instruction"]

    context_str = format_context_for_prompt(chunks)
    formatted_prompt = CLINICAL_RAG_PROMPT.format(
        context=context_str,
        question=query,
        persona=persona,
        language=lang_instruction,
    )

    t_gen_start = time.perf_counter()
    answer = invoke_llm_with_fallback(formatted_prompt, preferred_model=groq_model)
    t_gen_end = time.perf_counter()
    ctx_rel, grounded = compute_live_telemetry(answer, chunks)
    t_total_end = time.perf_counter()

    return RAGResponse(
        answer=answer,
        chunks=chunks,
        original_query=query,
        expanded_query=meta["expanded_query"],
        mode=mode,
        retrieval_latency_ms=round(meta["retrieval_latency_ms"], 2),
        rerank_latency_ms=round(meta["rerank_latency_ms"], 2),
        generation_latency_ms=round((t_gen_end - t_gen_start) * 1000.0, 2),
        total_latency_ms=round((t_total_end - t_total_start) * 1000.0, 2),
        context_relevance=ctx_rel,
        groundedness_score=grounded,
    )
