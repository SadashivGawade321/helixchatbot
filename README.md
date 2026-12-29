> [!IMPORTANT]
> **Notice:** This project is only for the student project, not for the official government or any type of guaranteed project. This is only for study purpose.

# 🏥 Helix the Chatbot — Advanced Hospital RAG Platform

**Helix the Chatbot** is a mobile-responsive, Neo-Brutalist **Hospital AI Clinical Assistant** powered by a two-stage **Advanced Retrieval-Augmented Generation (RAG)** pipeline (**Hybrid Search: FAISS Dense + BM25 Sparse with Weighted RRF** followed by **Cross-Encoder Re-Ranking**), **Multilingual Clinical Reasoning & Translation (English, Hindi, Marathi)**, **AI Voice Read-Aloud (TTS)**, **Voice Input (Whisper)**, **Medical X-Ray/Scan Vision (Gemini 2.5 Flash)**, and a full **RAG Evaluation Lab**.

---

## 📋 Table of Contents

1. [Key Features](#-key-features)
2. [System Architecture & Step-by-Step RAG Pipeline](#-system-architecture--step-by-step-rag-pipeline)
3. [How Accuracy Is Improved (Techniques & Rationale)](#-how-accuracy-is-improved-techniques--rationale)
4. [RAG Evaluation Framework & Benchmark Results](#-rag-evaluation-framework--benchmark-results)
5. [Multilingual (English / Hindi / Marathi) & AI Voice](#-multilingual-english--hindi--marathi--ai-voice)
6. [UI Design: Hospital Neo-Brutalism, 3D Centerpiece & Mobile Support](#-ui-design-hospital-neo-brutalism-3d-centerpiece--mobile-support)
7. [Project Structure & File Reference](#-project-structure--file-reference)
8. [Setup & Environment Configuration (`.env`)](#-setup--environment-configuration-env)
9. [Running the Application, CLI & Benchmarks](#-running-the-application-cli--benchmarks)
10. [Medical Disclaimer](#-medical-disclaimer)

---

## ✨ Key Features

- **Two-Stage Hybrid + Re-Ranked RAG (`rag_engine.py`)**:
  - Combines **FAISS Dense Vector Search** (`sentence-transformers/all-MiniLM-L6-v2`) with **BM25 Sparse Keyword Search** (`rank_bm25.BM25Okapi`) via **Weighted Reciprocal Rank Fusion (RRF)**, followed by **Overlap Deduplication** and **Cross-Encoder Re-Ranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **Multilingual Support (`English`, `हिन्दी / Hindi`, `मराठी / Marathi`)**:
  - Switch output language anytime via the top language bar or sidebar, ask questions in Devanagari (automatically translated to English medical terms for accurate textbook retrieval), and translate any existing response in one click (`🌐 EN`, `🌐 हिं`, `🌐 म`).
- **AI Voice Read-Aloud (`🔊 AI Voice`) & Voice Input (`🎙️`)**:
  - Click **`🔊 AI Voice (Read Answer)`** under any response to have Helix read the answer aloud in English (`en`), Hindi (`hi`), or Marathi (`mr`) via `gTTS` MP3 playback (`st.audio(..., autoplay=True)`).
  - Record hands-free voice questions via `st.audio_input`, transcribed with Groq **`whisper-large-v3-turbo`**.
- **Multimodal X-Ray / Medical Image Analysis**:
  - Attach single or multiple PNG/JPG medical scans directly in chat for clinical analysis or progression comparison using Google **`gemini-2.5-flash`**.
- **Full Evaluation Lab (`evaluate_rag.py` + UI Tab 2)**:
  - Side-by-side benchmark across **Naive Dense**, **Hybrid (FAISS + BM25)**, and **Advanced (Hybrid + Cross-Encoder Re-Rank)** measuring **Accuracy (Hit@K)**, **Recall@K**, **Precision@K**, **F1@K**, **MRR**, **NDCG@K**, **Context Fact Recall**, **Latency**, and optional **LLM-as-a-Judge** generation metrics.
- **Hospital Neo-Brutalist 3D Responsive UI (`app.py`)**:
  - Features a rotating **3D Isometric Medical Cube Centerpiece (`Helix the Chatbot`)**, hard-bordered high-contrast Brutalist cards, transparent per-answer retrieval/re-rank score traces, and mobile-first responsive breakpoints.

---

## 🏗️ System Architecture & Step-by-Step RAG Pipeline

```mermaid
flowchart TD
    Q["User Query (Text / Voice / Image) in EN, HI, or MR"] --> T{"Contains Devanagari?"}
    T -- Yes --> TR["Translate Query to English Medical Terms"]
    T -- No --> EXP["Medical Abbreviation Expansion (e.g., ACS, HTN, CHF)"]
    TR --> EXP

    EXP --> DENSE["Dense Vector Search (FAISS: all-MiniLM-L6-v2, Top 25)"]
    EXP --> SPARSE["Sparse Keyword Search (BM25Okapi: Medical Tokenizer, Top 25)"]

    DENSE --> RRF["Weighted Reciprocal Rank Fusion (dense_weight = 0.55, k = 60)"]
    SPARSE --> RRF

    RRF --> DEDUP["Jaccard Overlap Deduplication (>= 85% threshold, Pool = 18)"]
    DEDUP --> RERANK["Cross-Encoder Re-Ranking (ms-marco-MiniLM-L-6-v2 -> Top K = 5)"]

    RERANK --> PROMPT["Grounded Clinical Prompt (Doctor / Patient Mode + Target Language)"]
    PROMPT --> LLM["LLM Inference with Automatic Fallback (gpt-oss-120b -> qwen3.8-27b -> gpt-oss-20b -> gemini-2.5-flash)"]
    LLM --> OUT["Answer + Inline Citations + Groundedness & Context Relevance Telemetry + AI Voice TTS"]
```

### Detailed Pipeline Stages (`rag_engine.py`)

1. **Cross-Lingual Query Preparation (`prepare_english_retrieval_query`)**:
   - Detects Devanagari characters (`\u0900-\u097F`) in Hindi/Marathi questions and translates the query into concise English clinical search terms before retrieval so it matches the English textbook vectorstore accurately.
2. **Medical Query Expansion (`expand_medical_query`)**:
   - Expands 35+ common clinical acronyms in `MEDICAL_ABBREVIATIONS` (such as `mi`, `acs`, `htn`, `dm`, `copd`, `chf`, `cad`, `uti`, `gerd`, `tb`, `sle`, `ckd`, `afib`, `dvt`, `pe`, `cva`, `iga`, `ercp`) while preserving the original query words.
3. **Dense Semantic Search (`_dense_search`)**:
   - Embeds the expanded query using `sentence-transformers/all-MiniLM-L6-v2` (loaded from local HuggingFace cache first with `local_files_only=True` to avoid offline network delays) and retrieves `candidate_k=25` chunks from `vectorstore/db_faiss`, converting FAISS L2 distance $d$ into bounded similarity $1 / (1 + d)$.
4. **Sparse Lexical Search (`_bm25_search`)**:
   - Uses `BM25Okapi` over all **9,469 chunks** extracted from the FAISS docstore (cached to `vectorstore/bm25_index.pkl` for fast startup).
   - `tokenize_medical()` lowercases text, filters stopwords, and preserves both joined hyphenated tokens (`beta-blocker`) and split parts (`beta`, `blocker`).
5. **Weighted Reciprocal Rank Fusion (RRF)**:
   - Fuses dense and sparse candidate lists:
     $$\text{RRF}(d) = \frac{w_{\text{dense}}}{60 + r_{\text{dense}}(d)} + \frac{1 - w_{\text{dense}}}{60 + r_{\text{bm25}}(d)}$$
     Default `dense_weight = 0.55` (tunable from `0.0` to `1.0` in **Tab 3**).
6. **Overlap Deduplication (`_jaccard_similarity`)**:
   - Because PDF chunks are created with a 50-character overlap (`RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)`), adjacent chunks often repeat text. Candidates with $\ge 0.85$ Jaccard token similarity to an already-selected higher-ranked chunk are filtered out, yielding a diverse pool of `rerank_pool=18` candidates.
7. **Cross-Encoder Re-Ranking (`CrossEncoderReranker`)**:
   - Jointly scores each `(original_query, chunk_text)` pair using `cross-encoder/ms-marco-MiniLM-L-6-v2`, applies sigmoid normalization to produce a `[0, 1]` `rerank_score`, and selects the top `top_k` (default `5`, configurable `3–8`) chunks.
8. **Grounded Synthesis & Automatic LLM Fallback (`invoke_llm_with_fallback`)**:
   - Formats `[Source X: filename, p. page]` blocks into `CLINICAL_RAG_PROMPT` with strict anti-hallucination rules, persona selection (**Doctor Mode** or **Patient Mode**), target output language, and **3 Suggested Follow-ups**.
   - Automatically falls back across active Groq models (`openai/gpt-oss-120b` → `qwen/qwen3.8-27b` → `openai/gpt-oss-20b`) and Google Gemini (`gemini-2.5-flash`) if a model is unavailable.
9. **Live Telemetry (`compute_live_telemetry`)**:
   - Computes **Context Relevance** (mean chunk relevance/rerank score) and **Groundedness Score** (fraction of substantive answer tokens $\ge 4$ chars supported in the retrieved context) for every live response.

---

## 🎯 How Accuracy Is Improved (Techniques & Rationale)

| Technique | Problem in Naive RAG | How It Improves Accuracy |
|---|---|---|
| **Medical Query Expansion** | Clinical abbreviations (`ACS`, `HTN`, `SS`) may not match full textbook headings (`Acute Coronary Syndrome`, `Hypertension`). | Appends canonical clinical terms so both semantic and keyword matching succeed. |
| **Hybrid Search (FAISS + BM25)** | Dense embeddings alone struggle on exact rare terms, genes, procedures, and lab tests (e.g., `MEFV gene`, `Ramstedt’s pyloromyotomy`, `24-hour free cortisol`, `YAG capsulotomy`). | BM25 guarantees exact lexical matches while FAISS captures conceptual medical phrasing; RRF combines both strengths. |
| **Overlap Deduplication** | Top-K slots get wasted on near-duplicate chunks from adjacent PDF windows, starving the LLM of broader context. | Enforces `< 85%` Jaccard overlap so all `K` chunks contribute distinct clinical facts. |
| **Cross-Encoder Re-Ranking** | Bi-encoders compress query and passage into separate vectors, losing fine-grained token-level interactions. | Cross-Encoder reads `(query, chunk)` jointly across the top-18 candidates, pushing exact answer-bearing chunks into Ranks `#1–#5` (lifting Strict Hit@5 to **100%** and Context Fact Recall to **94.9%**). |
| **Cross-Lingual Query Translation** | Searching an English medical vectorstore directly with Hindi/Marathi Devanagari text degrades retrieval. | Translates non-English queries into English clinical terms prior to retrieval, keeping full textbook accuracy while answering in Hindi/Marathi. |
| **Strict Citation Prompting** | Unconstrained LLMs may hallucinate dosages or claims outside the retrieved passages. | Restricts claims to retrieved context with `[Source X: filename, p. page]` citations and displays live Groundedness telemetry. |

---

## 📊 RAG Evaluation Framework & Benchmark Results

The evaluation suite (`evaluate_rag.py`) benchmarks **3 retrieval architectures** across **20 verified clinical ground-truth queries** (`eval_dataset.json`) drawn from both textbooks in `data/` across Cardiology, Endocrinology, Neurology, Hematology, Nephrology, Gastroenterology/Surgery, Hepatobiliary, Pediatrics/Orthopedics, Ophthalmology, Psychiatry, Dermatology, Genetics, Infectious Disease, and Pharmacology.

### Metrics Measured

1. **Accuracy — Strict Hit Rate@K (`accuracy_strict_hit_rate`)**: Percentage of queries where at least one exact answer-bearing `primary_doc_id` appears in Top-K.
2. **Entry Hit Rate@K (`accuracy_entry_hit_rate`)**: Percentage of queries where at least one chunk from the target textbook entry page (`entry_doc_ids`) appears in Top-K.
3. **Recall@K (`recall_at_k`)**: Fraction of exact answer-bearing chunks retrieved: $|\text{Retrieved}_K \cap \text{Primary}| / \min(K, |\text{Primary}|)$.
4. **Precision@K (`precision_at_k`)**: Fraction of retrieved Top-K chunks belonging to the verified textbook entry pages: $|\text{Retrieved}_K \cap \text{Entry}| / K$.
5. **F1@K (`f1_at_k`)**: Harmonic mean of Precision@K and Recall@K.
6. **MRR (Mean Reciprocal Rank)**: Average of $1 / \text{rank}_1$ for the first primary answer-bearing chunk.
7. **NDCG@K (`ndcg_at_k`)**: Graded ranking quality where `primary_doc_id` = relevance `2`, `entry_doc_id` = relevance `1`, other = `0`, normalized by Ideal DCG@K.
8. **Context Fact Recall (`context_fact_recall`)**: Percentage of essential clinical `key_facts` present across the Top-K retrieved chunks.
9. **Latency (`avg_retrieval_ms`, `avg_rerank_ms`, `avg_total_retrieval_ms`)**: Per-query retrieval and re-ranking execution time in milliseconds.
10. **End-to-End Generation & LLM-as-a-Judge Metrics (Optional `--with-llm`)**:
    - **Answer Fact Accuracy**: Percentage of reference clinical `key_facts` covered in the generated answer.
    - **Answer Semantic Similarity**: Cosine similarity between embeddings of the generated answer and `reference_answer`.
    - **Faithfulness / Groundedness**: Token support against retrieved context + LLM-as-a-Judge faithfulness (`1–5` normalized).
    - **Answer Relevancy**: Query-to-answer cosine similarity + LLM-as-a-Judge relevancy (`1–5` normalized).
    - **LLM Judge Accuracy**: LLM-as-a-Judge factual alignment against the reference answer (`1–5` normalized).

### Measured Benchmark Results (`eval_results.json`, `K=5`, `N=20`)

| Pipeline | Accuracy (Hit@5) | Entry Hit@5 | Recall@5 | Precision@5 | F1@5 | MRR | NDCG@5 | Context Fact Recall | Avg Retrieval | Avg Re-Rank | Total Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Naive Dense (FAISS)** | 90.0% | 95.0% | 71.5% | 51.0% | 54.8% | 0.792 | 0.634 | 88.4% | 27.9 ms | 0.0 ms | 27.9 ms |
| **2. Hybrid (FAISS + BM25 RRF)** | 95.0% | 100.0% | 71.5% | 52.0% | 55.4% | 0.842 | 0.647 | 89.9% | 40.6 ms | 0.0 ms | 40.6 ms |
| **3. Advanced (Hybrid + Cross-Encoder Re-Rank)** | **100.0%** | **100.0%** | **76.2%** | **52.0%** | **58.8%** | **0.862** | **0.652** | **94.9%** | 57.4 ms | 342.6 ms | 400.0 ms |

> **Key Takeaway:** Upgrading from Naive FAISS to **Hybrid + Cross-Encoder Re-Ranking** improved **Retrieval Accuracy (Hit@5)** by **+10.0%** (`90.0% → 100.0%`), **Recall@5** by **+4.75%** (`71.5% → 76.2%`), **MRR** by **+0.070** (`0.792 → 0.862`), and **Context Fact Recall** by **+6.5%** (`88.4% → 94.9%`).

---

## 🌐 Multilingual (English / Hindi / Marathi) & AI Voice

- **Supported Languages (`SUPPORTED_LANGUAGES` in `rag_engine.py`)**:
  - **English (`en`)**
  - **Hindi (`hi` — हिन्दी)**
  - **Marathi (`mr` — मराठी)**
- **How Language Switching Works**:
  - **Before Asking**: Select **English**, **हिन्दी (Hindi)**, or **मराठी (Marathi)** in the Chat tab header or Sidebar. Starter prompts, input placeholder, voice transcription hint, RAG answers, and X-Ray vision analyses adapt to that language.
  - **After Receiving an Answer**: Click **`🌐 EN`**, **`🌐 हिं`**, or **`🌐 म`** directly under any assistant response to translate that response immediately via `translate_medical_answer()` while keeping citations intact.
- **How AI Voice Read-Aloud Works**:
  - Click **`🔊 AI Voice (Read Answer)`** under any assistant response.
  - `clean_text_for_tts()` removes markdown formatting (`**`, `#`, `` ` ``), URLs, and `[Source X: ...]` tags so the speech sounds natural.
  - `synthesize_speech_mp3()` generates MP3 audio in the message's language (`en`, `hi`, or `mr`) using `gTTS` and plays it via `st.audio(..., format="audio/mp3", autoplay=True)` (cached per `(message_index, lang_code)`).

---

## 🎨 UI Design: Hospital Neo-Brutalism, 3D Centerpiece & Mobile Support

- **Hospital Neo-Brutalism Theme**:
  - Warm architectural grid paper background (`#F4F1EA`), stark `3px–4px solid #000000` borders, hard offset drop shadows (`6px 6px 0px #000000`), Acid Yellow (`#FFE600`) command bar & active tabs, Electric Cyan (`#00E5FF`) highlights, Vital Mint (`#4ADE80`) status badges, and high-contrast `#FFFFFF` / `#000000` selectboxes.
- **3D Centerpiece Loader (`render_helix_centerpiece_3d`)**:
  - Features a black-and-yellow striped clinical header strip, two counter-rotating 3D wireframe orbital frames (`brutal-orbit-frame`), a **6-face 3D rotating isometric medical cube** (`+`, `AI`, `3D`, `⚕`, `RX`), a sharp red ECG heartbeat waveform (`center-ecg-svg`), and **`HELIX THE CHATBOT`** displayed prominently underneath.
  - Appears on the welcome screen, during engine startup, during RAG/Vision/Voice/Benchmark processing (in hyper-speed mode), and in **Tab 3 (`⚙️ Pipeline & 3D Core`)**.
- **3-Tab Workspace**:
  1. **`💬 Clinical Chat`**: 3-language bar, 3D welcome centerpiece, localized quick clinical prompts, text + multi-image X-Ray upload + Whisper voice input, AI Voice Read-Aloud + instant translation buttons, and **Retrieval, Re-Ranking & Groundedness Trace** expanders.
  2. **`📊 Evaluation Lab`**: Headline KPI delta cards, full metric comparison table, Neo-Brutalist Plotly quality & latency charts, 20-query inspection table, JSON report download, and live benchmark re-runner.
  3. **`⚙️ Pipeline & 3D Core`**: Live tuning sliders (`candidate_k`, `dense_weight`, `use_query_expansion`) and step-by-step accuracy architecture guide.
- **Mobile Responsiveness**:
  - `initial_sidebar_state="auto"` auto-collapses the sidebar on mobile viewports.
  - Media queries at `@media (max-width: 768px)` and `@media (max-width: 480px)` scale container padding, 3D cube dimensions (`74px → 58px`), metric font sizes, scrollable horizontal tab bars, and `min-height: 44px` touch buttons.

---

## 📁 Project Structure & File Reference

| File / Directory | Purpose |
|---|---|
| [app.py](file:///c:/Users/gawad/OneDrive/Documents/GitHub/ollma/app.py) | Main Streamlit web application: Hospital Neo-Brutalist 3D UI, Clinical Chat, Evaluation Lab, Pipeline Tuning, Multilingual Switcher, Vision, Whisper Voice, and AI Voice TTS. |
| [rag_engine.py](file:///c:/Users/gawad/OneDrive/Documents/GitHub/ollma/rag_engine.py) | Core RAG engine: `AdvancedMedicalRetriever` (FAISS + BM25 + Weighted RRF + Jaccard Dedup + Cross-Encoder Re-Ranker), medical query expansion, cross-lingual query translation, answer translation, `gTTS` speech synthesis, LLM fallback, and groundedness telemetry. |
| [evaluate_rag.py](file:///c:/Users/gawad/OneDrive/Documents/GitHub/ollma/evaluate_rag.py) | Evaluation runner (`run_evaluation`) comparing Naive vs Hybrid vs Advanced RAG across retrieval and optional LLM-as-a-Judge generation metrics. |
| [eval_dataset.json](file:///c:/Users/gawad/OneDrive/Documents/GitHub/ollma/eval_dataset.json) | 20 curated clinical Q&A ground-truth benchmark items with verified `primary_doc_ids`, `entry_doc_ids`, `key_facts`, and `reference_answer`. |
| [eval_results.json](file:///c:/Users/gawad/OneDrive/Documents/GitHub/ollma/eval_results.json) | Latest saved benchmark evaluation output rendered in the **Evaluation Lab** tab. |
| [connect_memory_with_llm.py](file:///c:/Users/gawad/OneDrive/Documents/GitHub/ollma/connect_memory_with_llm.py) | Command-line interface for querying the Advanced Hybrid + Re-Ranked RAG engine directly from the terminal. |
| [create_memory_for_llm.py](file:///c:/Users/gawad/OneDrive/Documents/GitHub/ollma/create_memory_for_llm.py) | PDF ingestion script: loads PDFs from `data/`, splits into 500-char chunks (50 overlap), embeds with `all-MiniLM-L6-v2`, and saves `vectorstore/db_faiss`. |
| [requirements.txt](file:///c:/Users/gawad/OneDrive/Documents/GitHub/ollma/requirements.txt) | Python dependencies (`streamlit`, `langchain*`, `faiss-cpu`, `sentence-transformers`, `rank-bm25`, `groq`, `gTTS`, `plotly`, `pandas`, `numpy`, `scikit-learn`, `python-dotenv`). |
| [.env](file:///c:/Users/gawad/OneDrive/Documents/GitHub/ollma/.env) & [.env.example](file:///c:/Users/gawad/OneDrive/Documents/GitHub/ollma/.env.example) | Environment variable configuration for API keys (`.env` is excluded in `.gitignore`). |
| [data/](file:///c:/Users/gawad/OneDrive/Documents/GitHub/ollma/data) | Source medical textbooks: `Current Essentials of Medicine(1)(1).pdf` (2,389 chunks) and `The_GALE_ENCYCLOPEDIA_of_MEDICINE_SECOND .pdf` (7,080 chunks). |
| [vectorstore/](file:///c:/Users/gawad/OneDrive/Documents/GitHub/ollma/vectorstore) | Persisted FAISS vector index (`db_faiss/index.faiss`, `db_faiss/index.pkl`) and cached BM25 index (`bm25_index.pkl`). |
| [push_to_github.bat](file:///c:/Users/gawad/OneDrive/Documents/GitHub/ollma/push_to_github.bat) | Windows batch helper to push the repository to GitHub (`main` branch). |

---

## ⚙️ Setup & Environment Configuration (`.env`)

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Configure `.env`
Copy `.env.example` to `.env` (already present in this workspace and listed in `.gitignore` so keys remain private) and add your API keys:

```env
# Required for fast LLM answers & Whisper Voice Transcription
GROQ_API_KEY=your_groq_api_key_here

# Required for Medical Image / X-Ray Vision Analysis (Gemini 2.5 Flash) & Gemini fallback
GOOGLE_API_KEY=your_google_gemini_api_key_here

# Optional
HUGGINGFACEHUB_API_TOKEN=
COHERE_API_KEY=
```

> **Security Note:** Never paste real API keys inside `.env.example` — `.env.example` is tracked by Git, whereas `.env` is ignored by `.gitignore`.

---

## 🚀 Running the Application, CLI & Benchmarks

### 1. Launch the Streamlit Web UI (Desktop & Mobile)
```powershell
streamlit run app.py
```
- **Desktop**: Open `http://localhost:8501`
- **Mobile (same Wi-Fi network)**: Open the **Network URL** printed by Streamlit (e.g., `http://<your-PC-IP>:8501`).

### 2. Run the Evaluation Suite (CLI)
Run retrieval evaluation across all 20 benchmark queries (`Naive` vs `Hybrid` vs `Advanced`):
```powershell
python evaluate_rag.py --top-k 5
```
Include end-to-end LLM generation + LLM-as-a-Judge evaluation (uses `GROQ_API_KEY`):
```powershell
python evaluate_rag.py --top-k 5 --with-llm --max-gen 10
```

### 3. Run Single Queries via CLI
```powershell
python connect_memory_with_llm.py "How is ACS classified and what are its main presenting clinical features?"
```

### 4. Rebuild Vectorstore (Only if you add/change PDFs in `data/`)
```powershell
python create_memory_for_llm.py
```
*(If you rebuild `vectorstore/db_faiss`, delete `vectorstore/bm25_index.pkl` so the BM25 index automatically regenerates to match the new chunks.)*

---

## ☁️ Deployment Guide

### Option A: Streamlit Community Cloud (Recommended — Free & Fastest)
1. Push this repository to GitHub (`.env` is git-ignored automatically; `.streamlit/config.toml` and `vectorstore/` are included):
   ```powershell
   git add .
   git commit -m "Deploy Helix the Chatbot"
   git push -u origin main
   ```
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → Select your GitHub repo (`main` branch, main file path `app.py`).
3. Click **Advanced settings → Secrets** and paste your keys in TOML format:
   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   GOOGLE_API_KEY = "your_google_gemini_api_key"
   ```
4. Click **Deploy** — `reload_env()` automatically reads `st.secrets` in the cloud.

### Option B: Docker / Hugging Face Spaces / Render / Railway
A production `Dockerfile` and `.dockerignore` are included:
```powershell
docker build -t helix-chatbot .
docker run -p 8501:8501 -e GROQ_API_KEY="your_key" -e GOOGLE_API_KEY="your_key" helix-chatbot
```

---

## ⚕️ Medical Disclaimer

**Helix the Chatbot** is designed for **educational, research, and informational purposes only**. It is **not** a substitute for professional medical diagnosis, clinical judgment, or treatment. Always consult a qualified physician or healthcare provider before making medical decisions.
