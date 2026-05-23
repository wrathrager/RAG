# Enterprise RAG System (LlamaIndex + Chroma + Gemini + Ragas)

## Top 3 Improvements (Planned)
1. Multi-document domain packs and schema-aware extraction
2. Production API service layer with auth, observability, and caching
3. Continuous evaluation + regression gates in CI/CD

Production-oriented Retrieval-Augmented Generation (RAG) pipeline for unstructured enterprise PDFs with:
- Hierarchical ingestion and metadata enrichment
- Hybrid retrieval (dense + sparse) with cross-encoder reranking
- Guardrailed generation
- Quantitative evaluation using Ragas

## Architecture
- Ingestion: PDF text extraction with parent-child chunking and structural metadata
- Retrieval:
  - Dense retrieval via ChromaDB vector index
  - Sparse keyword retrieval
  - Weighted hybrid fusion
  - Cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- Generation: Gemini LLM with strict anti-hallucination prompt rules
- Evaluation: Ragas metrics (`faithfulness`, `answer_relevancy`, `context_precision`)

## Repository Structure
```text
rag_project/
  configs/
    app_config.yaml
  data/
    raw/                       # input PDFs
    processed/                 # local vector DB + model cache (gitignored)
  evaluation/
    eval_dataset.jsonl         # eval set
    outputs/                   # ragas outputs (gitignored)
  src/
    ingestion.py               # loading + chunking + metadata
    retrieval.py               # indexing + hybrid retrieval + rerank
    pipeline_eval.py           # query engine + ragas evaluation
    run_inference.py           # end-to-end inference entrypoint
    run_eval.py                # end-to-end evaluation entrypoint
    utils.py
  requirements.txt
  .env.example
  .gitignore
  README.md
```

## Setup
### 1. Create and activate virtual environment
```powershell
python -m venv myvenv
myvenv\Scripts\Activate.ps1
```

### 2. Install dependencies
```powershell
pip install -r requirements.txt
```

### 3. Configure environment variables
Copy `.env.example` to `.env` and set keys.

Required:
- `GEMINI_API_KEY`

Optional:
- `OPENAI_API_KEY`
- `HF_API_KEY`
- `HF_TOKEN`

## Run Inference
```powershell
myvenv\Scripts\python.exe -m src.run_inference ^
  --llm-provider gemini ^
  --llm-model models/gemini-2.5-flash ^
  --question "What are the main findings of this document?"
```

## Run Evaluation (Ragas)
```powershell
myvenv\Scripts\python.exe -m src.run_eval ^
  --gemini-model models/gemini-2.5-flash ^
  --force-refresh-dataset
```

Outputs:
- `evaluation/outputs/ragas_summary.json`
- `evaluation/outputs/ragas_samples.json`

## Current Defaults
- Embeddings (retrieval): `BAAI/bge-small-en-v1.5`
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- LLM: `models/gemini-2.5-flash`
- Eval embeddings: `models/gemini-embedding-001`

## Security Notes
- Never commit `.env` or API keys.
- Rotate keys immediately if accidentally exposed.
- Keep sensitive corp docs out of public repos unless sanitized.

## Common Issues
- `404 model not found`:
  - Use available model IDs (for this setup: `models/gemini-2.5-flash`).
- `429 quota exceeded`:
  - Check Gemini quota/billing for the exact API-key project.
- Slow first run:
  - Model downloads populate `data/processed/model_cache` on first execution.

## Resume Pointers (Project Highlights)
- Built a production-style enterprise RAG pipeline using LlamaIndex, ChromaDB, Gemini, and Ragas with modular ingestion, retrieval, and evaluation layers.
- Implemented hierarchical parent-child chunking and metadata enrichment to improve context fidelity for long unstructured PDFs.
- Designed hybrid retrieval (dense + sparse fusion) with cross-encoder reranking to improve precision before generation.
- Added strict grounding guardrails ("answer from context only") to reduce hallucination risk in high-stakes corporate QA.
- Automated quantitative quality checks with Ragas (`faithfulness`, `answer_relevancy`, `context_precision`) and generated reproducible evaluation artifacts.
- Hardened the repo for collaboration/deployment with clean structure, secure env handling, and repeatable CLI entrypoints.
