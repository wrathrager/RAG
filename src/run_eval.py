"""Run RAGAS evaluation for the Gemini-based RAG pipeline."""

from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from src.ingestion import load_and_chunk_documents
from src.pipeline_eval import build_query_engine, run_ragas_evaluation
from src.retrieval import build_retrieval_stack
from src.utils import setup_logger

logger = setup_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation with Gemini")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--persist-dir", default="data/processed/chroma_db")
    parser.add_argument("--eval-dataset", default="evaluation/eval_dataset.jsonl")
    parser.add_argument("--output-dir", default="evaluation/outputs")
    parser.add_argument("--force-refresh-dataset", action="store_true")
    parser.add_argument("--gemini-model", default="models/gemini-2.5-flash")
    parser.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    return parser.parse_args()


def main() -> int:
    load_dotenv()
    args = parse_args()
    cache_dir = os.path.join("data", "processed", "model_cache")
    os.makedirs(cache_dir, exist_ok=True)
    os.environ.setdefault("HF_HOME", cache_dir)
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", cache_dir)
    os.environ.setdefault("TRANSFORMERS_CACHE", cache_dir)
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        raise ValueError("GEMINI_API_KEY missing in .env")

    if args.force_refresh_dataset and os.path.exists(args.eval_dataset):
        os.remove(args.eval_dataset)

    Settings.embed_model = HuggingFaceEmbedding(model_name=args.embedding_model, cache_folder=cache_dir)
    chunked = load_and_chunk_documents(raw_dir=args.raw_dir)
    leaf_nodes = chunked["leaf_nodes"]
    artifacts = build_retrieval_stack(
        nodes_for_index=leaf_nodes,
        nodes_for_bm25=leaf_nodes,
        persist_dir=args.persist_dir,
        rerank_top_n=4,
        top_k_dense=8,
        top_k_sparse=8,
        top_k_fused=10,
        dense_weight=0.7,
        sparse_weight=0.3,
    )
    query_engine = build_query_engine(
        retriever=artifacts.retriever,
        llm_provider="gemini",
        llm_api_key=gemini_key,
        llm_model=args.gemini_model,
    )
    scores = run_ragas_evaluation(
        eval_dataset_path=args.eval_dataset,
        query_engine=query_engine,
        output_dir=args.output_dir,
        gemini_api_key=gemini_key,
        gemini_model=args.gemini_model,
    )
    print("RAGAS SUMMARY:", scores)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
