"""Enterprise ingestion pipeline with hierarchical chunking and metadata enrichment."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from llama_index.core import Document
from llama_index.core.node_parser import HierarchicalNodeParser, SentenceSplitter, get_leaf_nodes
from llama_index.core.schema import BaseNode, TextNode
from PyPDF2 import PdfReader

from src.utils import safe_execute, setup_logger

logger = setup_logger(__name__)

SECTION_HEADER_RE = re.compile(r"^\s*(\d+(\.\d+)*)\s+[A-Z][A-Za-z0-9 ,\-\(\)]{2,}$")


def _detect_section_header(line: str) -> str | None:
    stripped = line.strip()
    if SECTION_HEADER_RE.match(stripped):
        return stripped
    if stripped.isupper() and 4 <= len(stripped) <= 120:
        return stripped
    return None


def _looks_like_table(text: str) -> bool:
    candidate_lines = [ln for ln in text.splitlines() if ln.strip()]
    if not candidate_lines:
        return False
    delimited_lines = 0
    for line in candidate_lines:
        pipes = line.count("|")
        tabs = line.count("\t")
        spaces = len(re.findall(r"\s{2,}", line))
        numeric_tokens = len(re.findall(r"\b\d+[,\d\.]*\b", line))
        if pipes >= 2 or tabs >= 2 or (spaces >= 3 and numeric_tokens >= 2):
            delimited_lines += 1
    return delimited_lines >= max(2, int(0.3 * len(candidate_lines)))


def _enrich_node_metadata(node: BaseNode) -> BaseNode:
    text = node.get_content(metadata_mode="none")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    section_header = _detect_section_header(lines[0]) if lines else None

    node.metadata["is_table"] = _looks_like_table(text)
    node.metadata["section_header"] = section_header
    node.metadata["char_count"] = len(text)
    node.metadata["line_count"] = len(lines)
    node.metadata["node_level"] = "leaf"
    return node


@safe_execute
def load_pdf_documents(raw_dir: str) -> list[Document]:
    """Load PDF documents recursively from `raw_dir`."""
    source = Path(raw_dir)
    if not source.exists():
        raise FileNotFoundError(f"Raw directory does not exist: {raw_dir}")
    pdf_paths = sorted(source.rglob("*.pdf"))
    docs: list[Document] = []
    for pdf_path in pdf_paths:
        try:
            reader = PdfReader(str(pdf_path))
            pages: list[str] = []
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    pages.append(text)
            full_text = "\n\n".join(pages).strip()
            if not full_text:
                logger.warning("No extractable text found in %s", pdf_path)
                continue
            docs.append(
                Document(
                    text=full_text,
                    metadata={"source": str(pdf_path), "file_name": pdf_path.name},
                    doc_id=pdf_path.stem,
                )
            )
        except Exception:
            logger.exception("Failed to parse PDF: %s", pdf_path)
    if not docs:
        raise FileNotFoundError(f"No PDF documents found in: {raw_dir}")

    logger.info("Loaded %d PDF documents from %s", len(docs), raw_dir)
    return docs


@safe_execute
def build_hierarchical_nodes(
    documents: list[Document],
    parent_chunk_size: int = 2048,
    child_chunk_size: int = 512,
    child_chunk_overlap: int = 96,
) -> tuple[list[BaseNode], list[BaseNode]]:
    """
    Build parent-child chunks.

    Parent chunks preserve broader contractual/audit context; child chunks improve
    retrieval precision for semantically narrow user queries.
    """
    if child_chunk_size >= parent_chunk_size:
        raise ValueError("child_chunk_size must be smaller than parent_chunk_size")

    parser = HierarchicalNodeParser.from_defaults(
        chunk_sizes=[parent_chunk_size, child_chunk_size],
        chunk_overlap=child_chunk_overlap,
    )
    all_nodes = parser.get_nodes_from_documents(documents)
    leaf_nodes = get_leaf_nodes(all_nodes)

    for node in leaf_nodes:
        _enrich_node_metadata(node)
    for node in all_nodes:
        if node not in leaf_nodes:
            node.metadata["node_level"] = "parent"

    logger.info("Created %d total nodes and %d leaf nodes", len(all_nodes), len(leaf_nodes))
    return all_nodes, leaf_nodes


@safe_execute
def load_and_chunk_documents(
    raw_dir: str,
    parent_chunk_size: int = 2048,
    child_chunk_size: int = 512,
    child_chunk_overlap: int = 96,
) -> dict[str, list[BaseNode]]:
    """End-to-end ingestion helper for indexing and retrieval stages."""
    docs = load_pdf_documents(raw_dir=raw_dir)
    all_nodes, leaf_nodes = build_hierarchical_nodes(
        documents=docs,
        parent_chunk_size=parent_chunk_size,
        child_chunk_size=child_chunk_size,
        child_chunk_overlap=child_chunk_overlap,
    )
    return {"all_nodes": all_nodes, "leaf_nodes": leaf_nodes}
