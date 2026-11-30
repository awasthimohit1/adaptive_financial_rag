# Adaptive Multi-Hop Financial RAG (Modular CRAG)

An end-to-end, self-correcting **Modular Retrieval-Augmented Generation (RAG)** pipeline engineered for complex financial analysis over SEC 10-K filings ([FinanceBench](https://github.com/patronus-ai/financebench)). 

Standard Naive RAG pipelines fail on corporate filings because answers require cross-referencing dense multi-column financial tables with narrative footnotes, matching exact accounting terminology, and synthesizing facts across multiple reporting periods. This system replaces single-pass vector lookup with **layout-aware table parsing, parent-child hybrid retrieval, cross-encoder reranking, and an agentic Corrective RAG (CRAG) state machine**.

---

## System Architecture

### 1. Ingestion & Hybrid Retrieval Pipeline
```mermaid
flowchart LR
    A[SEC 10-K PDFs] --> B[IBM Docling<br/>Layout & TableFormer]
    B --> C[Structured Markdown]
    C --> D[Markdown Header Split<br/>Parent Sections / Tables]
    D --> E[Recursive Chunking<br/>400-char Child Passages]
    E --> F[BAAI/bge-m3<br/>Dense + Sparse Lexical]
    F --> G[(Qdrant Hybrid Index)]
    
    Q[User Sub-Query] --> F2[BAAI/bge-m3]
    F2 --> G
    G --> H[Reciprocal Rank Fusion<br/>Top-15 Candidates]
    H --> I[Parent Deduplication]
    I --> J[BAAI/bge-reranker-v2-m3<br/>Cross-Encoder Scoring]
    J --> K[Top-K Verified Contexts]
```

### 2. Self-Correcting CRAG Agent Graph (`LangGraph`)
```mermaid
stateDiagram-v2
    [*] --> Decompose: User Query
    Decompose --> Retrieve: 1-3 Atomic Sub-Queries
    Retrieve --> RelevanceGate: Hybrid RRF + Reranker Score >= 0.35
    RelevanceGate --> Rewrite: 0 Docs Passed & Retries < 2
    RelevanceGate --> Generate: Verified Contexts Found (or Max Retries)
    Rewrite --> Retrieve: SEC Accounting Term Expansion
    Generate --> [*]: Citation-Grounded Answer [Source X]
```

---

## Key Engineering Highlights

* **Layout-Aware Table Reconstruction (`Docling`):** Parses born-digital SEC 10-K PDFs with `TableFormer` enabled (`do_ocr=False` for fast native text extraction), preserving financial table structures in Markdown rather than flattening rows into broken text.
* **Parent-Child Indexing (`Qdrant` + `BAAI/bge-m3`):** Indexes granular 400-character child chunks using single-pass **Dense (1024-d cosine)** + **Sparse (learned lexical weights)** vectors for high-recall search, while retrieving full parent sections and tables for LLM synthesis.
* **Two-Stage Retrieval (`RRF` + Cross-Encoder):** Fuses dense semantic similarity and sparse exact-term matching via **Reciprocal Rank Fusion**, deduplicates parent documents, and re-scores candidates with `BAAI/bge-reranker-v2-m3`.
* **Agentic Self-Correction (`LangGraph`):** Decomposes multi-hop financial questions into atomic sub-queries via Pydantic structured outputs, filters low-confidence retrievals against a reranker relevance threshold, and autonomously rewrites failed queries using formal SEC accounting terminology.
* **Full OpenTelemetry Observability (`Arize Phoenix`):** Instruments every LangGraph node, retrieval span, reranker score, and local LLM call (`Qwen-2.5-7B` via Ollama) for latency and failure-mode debugging.

---

## Tech Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Document Parsing** | IBM `Docling` | Layout analysis & financial table-to-Markdown extraction |
| **Embeddings & Reranking** | `BAAI/bge-m3` & `bge-reranker-v2-m3` | Joint dense/sparse representations & cross-encoder reranking |
| **Vector Database** | `Qdrant` | Native multi-vector storage & Reciprocal Rank Fusion (RRF) |
| **Agent Orchestration** | `LangGraph` + `Pydantic` | Cyclical CRAG state machine, query decomposition & retry loops |
| **Local LLM Inference** | `Ollama` (`qwen2.5:7b`) | Zero-API-cost structured decomposition, query rewriting & synthesis |
| **Observability & Evals** | `Arize Phoenix` + `Ragas` | OpenTelemetry trace inspection & quantitative RAG benchmarking |
| **Frontend & Packaging** | `Streamlit` + `uv` | Interactive trace explorer UI & deterministic dependency locking |

---

## Quantitative Evaluation (Ablation Study)

Evaluated on **FinanceBench** SEC 10-K Q&A pairs using **Ragas** (`Context Recall`, `Faithfulness`, and `Answer Relevancy`) to measure component-level improvements across pipeline stages:

| Pipeline Variant | Retrieval Strategy | Reranking & CRAG Loop | Context Recall | Faithfulness | Answer Relevancy |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **1. Naive Baseline** | Dense-only, fixed chunks | None | *TBD* | *TBD* | *TBD* |
| **2. Advanced RAG** | Parent-Child + Hybrid RRF | BGE Cross-Encoder | *TBD* | *TBD* | *TBD* |
| **3. Modular CRAG (Full)** | Parent-Child + Hybrid RRF | Reranker + Query Decompose & Rewrite | *TBD* | *TBD* | *TBD* |

*(Run `PYTHONPATH=. uv run python src/evaluation/run_evals.py` to generate `results/crag_eval_results.csv` and populate the metrics above.)*

---

## Repository Structure

```text
adaptive_financial_rag/
├── data/
│   └── eval_set.json              # Benchmark Q&A subset from FinanceBench
├── results/                       # Exported Ragas evaluation metrics & CSVs
├── src/
│   ├── config.py                  # Centralized model names, thresholds & Qdrant config
│   ├── ingestion/
│   │   ├── parser.py              # FinanceBench dataset prep & Docling PDF parser
│   │   └── indexer.py             # Parent-child splitting & batched BGE-M3 Qdrant upsert
│   ├── retrieval/
│   │   └── hybrid_search.py       # Qdrant Dense+Sparse RRF search & BGE reranker
│   ├── agent/
│   │   └── graph.py               # LangGraph CRAG state machine + Phoenix tracing
│   └── evaluation/
│       └── run_evals.py           # Ragas evaluation pipeline using local Ollama
├── app.py                         # Streamlit UI for interactive query & trace inspection
├── ingest.py                      # Two-phase PDF parsing & Qdrant indexing entrypoint
├── docker-compose.yml             # Local Qdrant (6333) & Arize Phoenix (6006) services
├── pyproject.toml                 # Project dependencies managed via uv
└── uv.lock                        # Locked dependency tree
```

---

## Quickstart & Reproduction

### Prerequisites
* **Python 3.12+** and [`uv`](https://docs.astral.sh/uv/)
* **Docker Desktop** (for Qdrant and Arize Phoenix)
* **Ollama** with `qwen2.5:7b` pulled (`ollama pull qwen2.5:7b`)

### 1. Clone & Install Dependencies
```bash
git clone [https://github.com/awasthimohit1/adaptive_financial_rag.git](https://github.com/awasthimohit1/adaptive_financial_rag.git)
cd adaptive_financial_rag
uv sync
```

### 2. Start Infrastructure (Qdrant & Arize Phoenix)
```bash
docker compose up -d
```
* **Qdrant Dashboard:** `http://localhost:6333/dashboard`
* **Arize Phoenix Tracing UI:** `http://localhost:6006`

### 3. Download FinanceBench PDFs & Run Ingestion
```bash
git clone --depth 1 [https://github.com/patronus-ai/financebench.git](https://github.com/patronus-ai/financebench.git) /tmp/financebench
mkdir -p data/raw_pdfs
cp /tmp/financebench/pdfs/*.pdf data/raw_pdfs/
cp /tmp/financebench/data/*.jsonl data/
rm -rf /tmp/financebench

PYTHONPATH=. uv run python ingest.py
```

### 4. Launch the Interactive Streamlit App
```bash
PYTHONPATH=. uv run streamlit run app.py
```

### 5. Run Ragas Evaluation Benchmark
```bash
PYTHONPATH=. uv run python src/evaluation/run_evals.py
```