"""Hybrid retrieval (dense+sparse) and cross-encoder reranking for enterprise RAG."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import chromadb
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import BaseNode, NodeWithScore, QueryBundle
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.utils import safe_execute, setup_logger

logger = setup_logger(__name__)


@dataclass(slots=True)
class RetrievalArtifacts:
    """Objects needed at query-time."""

    index: VectorStoreIndex
    vector_store: ChromaVectorStore
    retriever: BaseRetriever


class HybridRerankRetriever(BaseRetriever):
    """
    Retriever wrapper that performs:
    1) Hybrid dense+sparse recall
    2) Cross-encoder reranking
    """

    def __init__(self, base_retriever: BaseRetriever, reranker: SentenceTransformerRerank) -> None:
        super().__init__()
        self._base_retriever = base_retriever
        self._reranker = reranker

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        candidates = self._base_retriever.retrieve(query_bundle)
        return self._reranker.postprocess_nodes(candidates, query_bundle=query_bundle)


class WeightedHybridRetriever(BaseRetriever):
    """Weighted fusion of dense and sparse retrievers without LLM dependencies."""

    def __init__(
        self,
        dense_retriever: BaseRetriever,
        sparse_retriever: BaseRetriever,
        dense_weight: float,
        sparse_weight: float,
        similarity_top_k: int,
    ) -> None:
        super().__init__()
        self._dense = dense_retriever
        self._sparse = sparse_retriever
        self._dense_w = dense_weight
        self._sparse_w = sparse_weight
        self._top_k = similarity_top_k

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        merged: dict[str, NodeWithScore] = {}
        for retriever, weight in ((self._dense, self._dense_w), (self._sparse, self._sparse_w)):
            for nws in retriever.retrieve(query_bundle):
                node_id = nws.node.node_id
                weighted_score = float((nws.score or 0.0) * weight)
                if node_id in merged:
                    merged[node_id].score = float((merged[node_id].score or 0.0) + weighted_score)
                else:
                    merged[node_id] = NodeWithScore(node=nws.node, score=weighted_score)
        ranked = sorted(merged.values(), key=lambda x: x.score or 0.0, reverse=True)
        return ranked[: self._top_k]


class KeywordSparseRetriever(BaseRetriever):
    """Lightweight sparse retriever for environments without BM25 plugin."""

    def __init__(self, nodes: list[BaseNode], similarity_top_k: int = 12) -> None:
        super().__init__()
        self._nodes = nodes
        self._top_k = similarity_top_k

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(re.findall(r"[a-zA-Z0-9]{2,}", text.lower()))

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        query_tokens = self._tokenize(query_bundle.query_str)
        scored: list[NodeWithScore] = []
        for node in self._nodes:
            text_tokens = self._tokenize(node.get_content(metadata_mode="none"))
            overlap = len(query_tokens & text_tokens)
            if overlap <= 0:
                continue
            score = overlap / max(1, len(query_tokens))
            scored.append(NodeWithScore(node=node, score=float(score)))
        scored.sort(key=lambda x: x.score if x.score is not None else 0.0, reverse=True)
        return scored[: self._top_k]


@safe_execute
def build_vector_index(
    nodes: list[BaseNode],
    persist_dir: str,
    collection_name: str = "enterprise_rag_docs",
) -> VectorStoreIndex:
    """Create or update a persistent Chroma-backed vector index."""
    if not nodes:
        raise ValueError("Cannot build vector index from an empty node list")

    persist_path = Path(persist_dir)
    persist_path.mkdir(parents=True, exist_ok=True)

    chroma_client = chromadb.PersistentClient(path=str(persist_path))
    chroma_collection = chroma_client.get_or_create_collection(name=collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex(nodes, storage_context=storage_context, show_progress=True)
    logger.info("Indexed %d nodes into Chroma at %s/%s", len(nodes), persist_dir, collection_name)
    return index


@safe_execute
def build_hybrid_retriever(
    index: VectorStoreIndex,
    nodes_for_bm25: list[BaseNode],
    top_k_dense: int = 12,
    top_k_sparse: int = 12,
    top_k_fused: int = 16,
    dense_weight: float = 0.6,
    sparse_weight: float = 0.4,
) -> BaseRetriever:
    """
    Build weighted hybrid retrieval.

    Dense retrieval captures semantic similarity; BM25 captures exact legal/financial terms.
    """
    if not nodes_for_bm25:
        raise ValueError("BM25 corpus is empty")
    if dense_weight <= 0 or sparse_weight <= 0:
        raise ValueError("Retriever weights must be positive")

    dense = index.as_retriever(similarity_top_k=top_k_dense)
    sparse = KeywordSparseRetriever(nodes=nodes_for_bm25, similarity_top_k=top_k_sparse)

    retriever = WeightedHybridRetriever(
        dense_retriever=dense,
        sparse_retriever=sparse,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        similarity_top_k=top_k_fused,
    )
    logger.info(
        "Built hybrid retriever with top_k_dense=%d top_k_sparse=%d top_k_fused=%d",
        top_k_dense,
        top_k_sparse,
        top_k_fused,
    )
    return retriever


@safe_execute
def with_reranker(
    base_retriever: BaseRetriever,
    top_n: int = 6,
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> BaseRetriever:
    """
    Attach cross-encoder reranking for precision at the final selection step.
    """
    reranker = SentenceTransformerRerank(model=model_name, top_n=top_n)
    logger.info("Attached reranker model=%s top_n=%d", model_name, top_n)
    return HybridRerankRetriever(base_retriever=base_retriever, reranker=reranker)


@safe_execute
def build_retrieval_stack(
    nodes_for_index: list[BaseNode],
    nodes_for_bm25: list[BaseNode],
    persist_dir: str,
    collection_name: str = "enterprise_rag_docs",
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    rerank_top_n: int = 4,
    top_k_dense: int = 8,
    top_k_sparse: int = 8,
    top_k_fused: int = 10,
    dense_weight: float = 0.7,
    sparse_weight: float = 0.3,
) -> RetrievalArtifacts:
    """Convenience builder for complete retrieval layer."""
    index = build_vector_index(
        nodes=nodes_for_index,
        persist_dir=persist_dir,
        collection_name=collection_name,
    )
    vector_store = index.storage_context.vector_store  # type: ignore[assignment]
    hybrid = build_hybrid_retriever(
        index=index,
        nodes_for_bm25=nodes_for_bm25,
        top_k_dense=top_k_dense,
        top_k_sparse=top_k_sparse,
        top_k_fused=top_k_fused,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
    )
    retriever = with_reranker(base_retriever=hybrid, top_n=rerank_top_n, model_name=rerank_model)
    return RetrievalArtifacts(index=index, vector_store=vector_store, retriever=retriever)
