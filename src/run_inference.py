"""Run a live inference query over the enterprise RAG stack."""

from __future__ import annotations

import argparse
import os
import re

from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core.schema import BaseNode, NodeWithScore

from src.ingestion import load_and_chunk_documents
from src.pipeline_eval import build_query_engine
from src.utils import setup_logger

logger = setup_logger(__name__)


def keyword_sparse_retrieve(nodes: list[BaseNode], query: str, top_k: int = 8) -> list[NodeWithScore]:
    def tok(text: str) -> set[str]:
        return set(re.findall(r"[a-zA-Z0-9]{2,}", text.lower()))

    q = tok(query)
    scored: list[NodeWithScore] = []
    for node in nodes:
        overlap = len(q & tok(node.get_content(metadata_mode="none")))
        if overlap <= 0:
            continue
        score = overlap / max(1, len(q))
        scored.append(NodeWithScore(node=node, score=float(score)))
    scored.sort(key=lambda x: x.score if x.score is not None else 0.0, reverse=True)
    return scored[:top_k]


def _safe_console_text(text: str) -> str:
    return text.encode("cp1252", errors="replace").decode("cp1252")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run enterprise RAG inference")
    parser.add_argument("--raw-dir", default="data/raw", help="Directory containing input PDFs")
    parser.add_argument("--persist-dir", default="data/processed/chroma_db", help="Chroma persistence path")
    parser.add_argument(
        "--question",
        default="Summarize the key findings and risks discussed in the document.",
        help="User question",
    )
    parser.add_argument("--llm-provider", default="gemini", choices=["gemini", "openai", "hf"], help="LLM provider")
    parser.add_argument("--llm-model", default="models/gemini-2.5-flash", help="LLM model")
    parser.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5", help="Embedding model")
    return parser.parse_args()


def main() -> int:
    load_dotenv()
    args = parse_args()
    cache_dir = os.path.join("data", "processed", "model_cache")
    os.makedirs(cache_dir, exist_ok=True)
    os.environ.setdefault("HF_HOME", cache_dir)
    os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", cache_dir)
    os.environ.setdefault("TRANSFORMERS_CACHE", cache_dir)

    chunked = load_and_chunk_documents(raw_dir=args.raw_dir)
    leaf_nodes = chunked["leaf_nodes"]
    logger.info("Using %d leaf nodes for retrieval", len(leaf_nodes))

    openai_key = os.getenv("OPENAI_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")
    hf_key = os.getenv("HF_API_KEY")
    if args.llm_provider == "gemini" and gemini_key:
        try:
            from src.retrieval import build_retrieval_stack

            Settings.embed_model = HuggingFaceEmbedding(model_name=args.embedding_model, cache_folder=cache_dir)
            artifacts = build_retrieval_stack(
                nodes_for_index=leaf_nodes,
                nodes_for_bm25=leaf_nodes,
                persist_dir=args.persist_dir,
            )
            query_engine = build_query_engine(
                retriever=artifacts.retriever,
                llm_provider="gemini",
                llm_api_key=gemini_key,
                llm_model=args.llm_model,
            )
            response = query_engine.query(args.question)
            print("\n=== ANSWER ===")
            print(_safe_console_text(str(response)))
            print("\n=== TOP SOURCES ===")
            for i, sn in enumerate(response.source_nodes[:3], start=1):
                print(f"\n[{i}] score={sn.score:.4f}")
                print(_safe_console_text(sn.node.get_content(metadata_mode='none')[:900]))
            return 0
        except Exception as exc:
            logger.warning("Falling back to sparse-only path: %s", exc)
    elif args.llm_provider == "openai" and openai_key:
        try:
            from src.retrieval import build_retrieval_stack

            Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small", api_key=openai_key)
            artifacts = build_retrieval_stack(
                nodes_for_index=leaf_nodes,
                nodes_for_bm25=leaf_nodes,
                persist_dir=args.persist_dir,
            )
            query_engine = build_query_engine(
                retriever=artifacts.retriever,
                llm_provider="openai",
                llm_api_key=openai_key,
                llm_model=args.llm_model,
            )
            response = query_engine.query(args.question)
            print("\n=== ANSWER ===")
            print(_safe_console_text(str(response)))
            return 0
        except Exception as exc:
            logger.warning("Falling back to sparse-only path: %s", exc)
    elif args.llm_provider in {"hf"} and hf_key:
        try:
            from src.retrieval import build_retrieval_stack

            Settings.embed_model = HuggingFaceEmbedding(model_name=args.embedding_model)
            artifacts = build_retrieval_stack(
                nodes_for_index=leaf_nodes,
                nodes_for_bm25=leaf_nodes,
                persist_dir=args.persist_dir,
            )
            query_engine = build_query_engine(
                retriever=artifacts.retriever,
                llm_provider="hf",
                llm_api_key=hf_key,
                llm_model=args.llm_model,
            )
            response = query_engine.query(args.question)
            print("\n=== ANSWER ===")
            print(_safe_console_text(str(response)))
            return 0
        except Exception as exc:
            logger.warning("Falling back to sparse-only path: %s", exc)

    logger.warning("LLM key/provider unavailable; running sparse retrieval fallback (no final LLM answer).")
    retrieved = keyword_sparse_retrieve(nodes=leaf_nodes, query=args.question, top_k=8)
    try:
        reranker = SentenceTransformerRerank(model="cross-encoder/ms-marco-MiniLM-L-6-v2", top_n=5)
        retrieved = reranker.postprocess_nodes(retrieved, query_str=args.question)
    except Exception as exc:
        logger.warning("Reranker unavailable. Using BM25 ranking only: %s", exc)

    print("\n=== RETRIEVAL-ONLY INFERENCE (NO LLM KEY) ===")
    print(f"Question: {args.question}")
    for i, nws in enumerate(retrieved[:5], start=1):
        print(f"\n[{i}] score={nws.score:.4f}" if nws.score is not None else f"\n[{i}]")
        print(_safe_console_text(nws.node.get_content(metadata_mode="none")[:1000]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
