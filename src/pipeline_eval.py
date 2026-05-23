"""Safe RAG query pipeline and Ragas evaluation."""

from __future__ import annotations

import json
import sys
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from datasets import Dataset
from llama_index.core import Settings
from llama_index.core.base.response.schema import Response
from llama_index.core.prompts import PromptTemplate
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.llms.gemini import Gemini
from llama_index.llms.openai import OpenAI
try:
    from llama_index.llms.huggingface_api import HuggingFaceInferenceAPI
except ImportError:  # pragma: no cover - optional provider
    HuggingFaceInferenceAPI = None

from src.utils import safe_execute, setup_logger

logger = setup_logger(__name__)

SYSTEM_GUARDRAIL_PROMPT = (
    "You are an enterprise compliance assistant.\n"
    "Answer ONLY from the provided context.\n"
    "If the context does not contain the answer, reply exactly: "
    "'I do not know based on the provided documents.'\n"
    "Do not use prior knowledge. Do not invent facts, citations, clauses, values, or dates."
)


@dataclass(slots=True)
class EvalRecord:
    """Single evaluation row."""

    question: str
    ground_truth: str
    contexts: list[str]
    answer: str


def _build_openai_llm(api_key: str, model_name: str) -> OpenAI:
    return OpenAI(api_key=api_key, model=model_name, temperature=0.0, max_tokens=700)

def _build_gemini_llm(api_key: str, model_name: str) -> Gemini:
    return Gemini(api_key=api_key, model=model_name, temperature=0.0, max_tokens=700)


def _build_hf_llm(api_key: str, model_name: str) -> HuggingFaceInferenceAPI:
    if HuggingFaceInferenceAPI is None:
        raise ImportError("HuggingFaceInferenceAPI package is not installed in this environment")
    return HuggingFaceInferenceAPI(token=api_key, model_name=model_name, temperature=0.0, max_tokens=700)


@safe_execute
def build_query_engine(
    retriever: Any,
    llm_provider: str = "gemini",
    llm_api_key: str | None = None,
    llm_model: str = "models/gemini-2.5-flash",
) -> RetrieverQueryEngine:
    """Create a guardrailed query engine."""
    if not llm_api_key:
        raise ValueError("LLM API key is required")

    provider = llm_provider.strip().lower()
    if provider == "gemini":
        llm = _build_gemini_llm(api_key=llm_api_key, model_name=llm_model)
    elif provider == "openai":
        llm = _build_openai_llm(api_key=llm_api_key, model_name=llm_model)
    elif provider in {"hf", "huggingface"}:
        llm = _build_hf_llm(api_key=llm_api_key, model_name=llm_model)
    else:
        raise ValueError(f"Unsupported llm_provider: {llm_provider}")

    Settings.llm = llm
    qa_prompt = PromptTemplate(
        f"{SYSTEM_GUARDRAIL_PROMPT}\n\n"
        "Context:\n{context_str}\n\n"
        "Question: {query_str}\nAnswer:"
    )
    query_engine = RetrieverQueryEngine.from_args(
        retriever=retriever,
        llm=llm,
        text_qa_template=qa_prompt,
    )
    logger.info("Query engine initialized with provider=%s model=%s", provider, llm_model)
    return query_engine


def _extract_contexts(response: Response) -> list[str]:
    contexts: list[str] = []
    seen: set[str] = set()
    for source_node in response.source_nodes:
        text = source_node.node.get_content(metadata_mode="none").strip()
        if text and text not in seen:
            contexts.append(text)
            seen.add(text)
        if len(contexts) >= 4:
            break
    return contexts


@safe_execute
def load_or_create_eval_dataset(eval_dataset_path: str) -> list[dict[str, str]]:
    """
    Load JSONL dataset with `query` and `ground_truth`, or create a small seed set.
    """
    path = Path(eval_dataset_path)
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    else:
        rows = [
            {
                "query": "What model is proposed in the paper?",
                "ground_truth": "The paper proposes a conditional autoencoder latent factor asset pricing model.",
            },
            {
                "query": "What key economic restriction does the model impose?",
                "ground_truth": "It imposes the no-arbitrage restriction.",
            },
            {
                "query": "How does the paper describe out-of-sample pricing errors versus leading factor models?",
                "ground_truth": "It reports out-of-sample pricing errors that are much smaller and generally insignificant.",
            },
            {
                "query": "Who signed the corporate contract?",
                "ground_truth": "I do not know based on the provided documents.",
            },
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    if not rows:
        raise ValueError("Evaluation dataset is empty")
    return rows


def _install_ragas_vertexai_compat() -> None:
    """Compat shim for ragas expecting removed langchain_community vertexai module."""
    if "langchain_community.chat_models.vertexai" in sys.modules:
        return
    module = types.ModuleType("langchain_community.chat_models.vertexai")
    try:
        from langchain_google_vertexai import ChatVertexAI  # type: ignore
    except Exception:
        class ChatVertexAI:  # type: ignore
            pass
    module.ChatVertexAI = ChatVertexAI
    sys.modules["langchain_community.chat_models.vertexai"] = module


@safe_execute
def run_ragas_evaluation(
    eval_dataset_path: str,
    query_engine: RetrieverQueryEngine,
    output_dir: str,
    gemini_api_key: str,
    gemini_model: str = "models/gemini-2.5-flash",
) -> dict[str, float]:
    """
    Evaluate the full RAG chain for grounding quality and retrieval precision.
    """
    rows = load_or_create_eval_dataset(eval_dataset_path=eval_dataset_path)
    records: list[EvalRecord] = []

    for row in rows:
        question = row["query"]
        expected = row["ground_truth"]
        response = query_engine.query(question)
        answer = str(response)
        contexts = _extract_contexts(response=response)
        records.append(EvalRecord(question=question, ground_truth=expected, contexts=contexts, answer=answer))

    ragas_dataset = Dataset.from_dict(
        {
            "question": [r.question for r in records],
            "answer": [r.answer for r in records],
            "contexts": [r.contexts for r in records],
            "ground_truth": [r.ground_truth for r in records],
        }
    )
    _install_ragas_vertexai_compat()
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, context_precision, faithfulness
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

    eval_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(model=gemini_model, google_api_key=gemini_api_key, temperature=0.0)
    )
    eval_embeddings = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=gemini_api_key)
    )

    scores = evaluate(
        dataset=ragas_dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=eval_llm,
        embeddings=eval_embeddings,
    )
    score_dict: dict[str, float] = {}
    for metric_name, value in scores.to_pandas().mean(numeric_only=True).to_dict().items():
        score_dict[metric_name] = float(value)

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "ragas_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(score_dict, handle, indent=2)
    with (destination / "ragas_samples.json").open("w", encoding="utf-8") as handle:
        json.dump([asdict(r) for r in records], handle, indent=2)

    logger.info("Ragas complete. Faithfulness/AnswerRelevance/ContextPrecision: %s", score_dict)
    return score_dict
