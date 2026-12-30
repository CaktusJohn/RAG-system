"""Run baseline generation and refusal evaluation on the provided CSV dataset."""

import argparse
import asyncio
import csv
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import chromadb
from instructor.core import InstructorRetryException
from openai import AsyncOpenAI, OpenAI, RateLimitError
from ragas.embeddings.base import embedding_factory
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from app.config import ROOT_DIR, load_settings
from app.rag.embeddings import create_embedding_provider
from app.rag.pipeline import ask


REQUIRED_COLUMNS = {"id", "question", "expected_answer", "answerable"}
RELEVANCE_PATH = ROOT_DIR / "evaluation" / "relevance.csv"
REFUSAL_PHRASES = (
    "недостаточно информации",
    "контекста недостаточно",
    "не могу ответить",
    "не содержится в руководстве",
    "не указано в руководстве",
    "нет информации",
)
API_PAUSE_SECONDS = 20
EVALUATION_TIMEOUT_SECONDS = 180
RATE_LIMIT_RETRIES = 3
RATE_LIMIT_BACKOFF_SECONDS = 15


def load_dataset(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as dataset_file:
        reader = csv.DictReader(dataset_file)
        missing_columns = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"В датасете отсутствуют колонки: {sorted(missing_columns)}")

        rows = list(reader)

    if not rows:
        raise ValueError("Датасет пуст")

    for row in rows:
        answerable_value = row["answerable"].strip().lower()
        if answerable_value not in {"true", "false"}:
            raise ValueError(f"Некорректное значение answerable в записи {row['id']}")
        row["answerable"] = answerable_value == "true"
        if not row["id"].strip() or not row["question"].strip():
            raise ValueError("В датасете есть запись без id или question")
        if row["answerable"] and not row["expected_answer"].strip():
            raise ValueError(f"У доступного для ответа вопроса {row['id']} пустой expected_answer")

    return rows


def load_relevance(path: Path, rows: list[dict]) -> dict[str, list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as relevance_file:
        reader = csv.DictReader(relevance_file)
        required_columns = {"id", "relevant_chunk_id"}
        missing_columns = required_columns - set(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(f"В разметке нет колонок: {sorted(missing_columns)}")

        relevance = {}
        for item in reader:
            relevance.setdefault(item["id"], []).append(item["relevant_chunk_id"])

    answerable_ids = {row["id"] for row in rows if row["answerable"]}
    missing_ids = answerable_ids - set(relevance)
    if missing_ids:
        raise ValueError(f"В разметке нет relevant_chunk_id для: {sorted(missing_ids)}")

    return relevance


def is_refusal(answer: str) -> bool:
    normalized_answer = answer.casefold()
    return any(phrase in normalized_answer for phrase in REFUSAL_PHRASES)


def retrieval_scores(
    retrieved_chunks: list[dict], relevant_ids: list[str], top_k: int
) -> dict[str, float]:
    retrieved_ids = [chunk["id"] for chunk in retrieved_chunks[:top_k]]
    relevant = set(relevant_ids)
    hits = [chunk_id in relevant for chunk_id in retrieved_ids]
    first_hit = next((rank for rank, hit in enumerate(hits, start=1) if hit), None)

    return {
        f"precision@{top_k}": sum(hits) / top_k,
        f"recall@{top_k}": sum(hits) / len(relevant),
        "mrr": 1 / first_hit if first_hit else 0.0,
    }


def score_metric(metric, metric_input: dict, label: str, event_loop) -> float:
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        try:
            return event_loop.run_until_complete(metric.ascore(**metric_input)).value
        except (InstructorRetryException, RateLimitError) as error:
            rate_limit_error = error if isinstance(error, RateLimitError) else None
            if isinstance(error, InstructorRetryException):
                for failed_attempt in reversed(error.failed_attempts):
                    if isinstance(failed_attempt.exception, RateLimitError):
                        rate_limit_error = failed_attempt.exception
                        break
                if rate_limit_error is None and isinstance(error.__cause__, RateLimitError):
                    rate_limit_error = error.__cause__

            if rate_limit_error is None or attempt == RATE_LIMIT_RETRIES:
                raise

            retry_after = rate_limit_error.response.headers.get("retry-after")
            delay = RATE_LIMIT_BACKOFF_SECONDS * (2**attempt)
            if retry_after:
                delay = max(delay, float(retry_after) + 2)
            print(
                f"Лимит API при оценке {label}; повтор через {delay:g} сек.",
                flush=True,
            )
            time.sleep(delay)

    raise RuntimeError("Не удалось получить оценку метрики")


def run_retrieval_only(
    rows: list[dict], relevance: dict, settings, collection, dataset_path: Path
) -> Path:
    answerable_rows = [row for row in rows if row["answerable"]]
    provider = create_embedding_provider(
        settings.embedding_provider,
        settings.embedding_model,
        EVALUATION_TIMEOUT_SECONDS,
        settings.embedding_max_retries,
    )
    embeddings = provider.embed([row["question"] for row in answerable_rows])
    results = collection.query(
        query_embeddings=embeddings,
        n_results=settings.top_k,
        include=["metadatas"],
    )

    items = []
    for row, retrieved_ids in zip(answerable_rows, results["ids"], strict=True):
        scores = retrieval_scores(
            [{"id": chunk_id} for chunk_id in retrieved_ids],
            relevance[row["id"]],
            settings.top_k,
        )
        items.append(
            {
                "id": row["id"],
                "retrieved_chunk_ids": retrieved_ids,
                "metrics": scores,
            }
        )

    metric_names = items[0]["metrics"]
    output = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset_path.resolve()),
        "question_ids": [row["id"] for row in rows],
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, text=True
        ).strip(),
        "config": {
            "embedding_model": settings.embedding_model,
            "top_k": settings.top_k,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
        },
        "summary": {
            name: sum(item["metrics"][name] for item in items) / len(items)
            for name in metric_names
        },
        "items": items,
    }
    results_dir = ROOT_DIR / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    results_path = results_dir / f"retrieval_baseline_{timestamp}.json"
    results_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return results_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Оценка baseline Kia Rio 4 RAG")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT_DIR / "kia_rio_rag_test_dataset.csv",
        help="Путь к предоставленному CSV датасету",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Оценить только retrieval, без генерации и RAGAS",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Начальный индекс вопроса в CSV, начиная с нуля",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Максимальное число вопросов за запуск",
    )
    args = parser.parse_args()

    if args.start_index < 0 or (args.limit is not None and args.limit < 1):
        parser.error("--start-index должен быть >= 0, а --limit должен быть > 0")

    dataset_rows = load_dataset(args.dataset)
    stop_index = args.start_index + args.limit if args.limit else None
    rows = dataset_rows[args.start_index:stop_index]
    if not rows:
        parser.error("В указанном диапазоне нет вопросов")
    relevance = load_relevance(RELEVANCE_PATH, rows)
    settings = load_settings()
    collection = chromadb.PersistentClient(path=str(settings.chroma_path)).get_collection(
        settings.collection_name,
        embedding_function=None,
    )
    relevant_chunk_ids = sorted(
        {chunk_id for ids in relevance.values() for chunk_id in ids}
    )
    indexed_ids = set(
        collection.get(
            ids=relevant_chunk_ids,
            include=["metadatas"],
        )["ids"]
    )
    missing_chunk_ids = set(relevant_chunk_ids) - indexed_ids
    if missing_chunk_ids:
        raise ValueError(f"В ChromaDB отсутствуют чанки: {sorted(missing_chunk_ids)}")

    if args.retrieval_only:
        results_path = run_retrieval_only(
            rows,
            relevance,
            settings,
            collection,
            args.dataset,
        )
        print(f"Retrieval-результаты сохранены: {results_path}")
        return

    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise RuntimeError("GROQ_API_KEY is missing from .env or environment")
    mistral_api_key = os.getenv("MISTRAL_API_KEY")
    if not mistral_api_key:
        raise RuntimeError("MISTRAL_API_KEY is missing from .env or environment")

    evaluator_llm = llm_factory(
        settings.judge_model,
        provider="openai",
        client=OpenAI(
            api_key="ollama",
            base_url="http://localhost:11434/v1",
            timeout=EVALUATION_TIMEOUT_SECONDS,
            max_retries=0,
        ),
        max_tokens=4096,
        extra_body={"think": False},
    )
    embedding_client = AsyncOpenAI(
        api_key=mistral_api_key,
        base_url="https://api.mistral.ai/v1",
        timeout=EVALUATION_TIMEOUT_SECONDS,
        max_retries=5,
    )
    evaluator_embeddings = embedding_factory(
        provider="openai",
        model=settings.embedding_model,
        client=embedding_client,
    )
    metrics = {
        "faithfulness": Faithfulness(llm=evaluator_llm),
        "answer_relevancy": AnswerRelevancy(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
        ),
        "context_precision": ContextPrecision(llm=evaluator_llm),
        "context_recall": ContextRecall(llm=evaluator_llm),
    }
    event_loop = asyncio.new_event_loop()

    evaluated_rows = []
    refusal_results = []
    for row in rows:
        if evaluated_rows:
            time.sleep(API_PAUSE_SECONDS)
        result = ask(row["question"], timeout_seconds=EVALUATION_TIMEOUT_SECONDS)
        refusal = is_refusal(result["answer"])
        refusal_results.append(refusal == (not row["answerable"]))

        evaluated_row = {
            "id": row["id"],
            "question": row["question"],
            "answerable": row["answerable"],
            "answer": result["answer"],
            "sources": result["sources"],
            "retrieved_chunks": result["retrieved_chunks"],
            "refusal_detected": refusal,
            "refusal_correct": refusal == (not row["answerable"]),
        }

        if row["answerable"]:
            evaluated_row["retrieval_metrics"] = retrieval_scores(
                result["retrieved_chunks"],
                relevance[row["id"]],
                settings.top_k,
            )
            contexts = [chunk["text"] for chunk in result["retrieved_chunks"]]
            metric_inputs = {
                "faithfulness": {
                    "user_input": row["question"],
                    "response": result["answer"],
                    "retrieved_contexts": contexts,
                },
                "answer_relevancy": {
                    "user_input": row["question"],
                    "response": result["answer"],
                },
                "context_precision": {
                    "user_input": row["question"],
                    "reference": row["expected_answer"],
                    "retrieved_contexts": contexts,
                },
                "context_recall": {
                    "user_input": row["question"],
                    "reference": row["expected_answer"],
                    "retrieved_contexts": contexts,
                },
            }
            evaluated_row["metrics"] = {}
            for name, metric in metrics.items():
                evaluated_row["metrics"][name] = score_metric(
                    metric,
                    metric_inputs[name],
                    f"{row['id']} / {name}",
                    event_loop,
                )

        evaluated_rows.append(evaluated_row)
        print(f"Оценено {len(evaluated_rows)}/{len(rows)}: {row['id']}", flush=True)

    event_loop.run_until_complete(embedding_client.close())
    event_loop.close()

    answerable_rows = [row for row in evaluated_rows if row["answerable"]]
    metric_averages = {
        name: sum(row["metrics"][name] for row in answerable_rows) / len(answerable_rows)
        for name in metrics
    }
    retrieval_averages = {
        name: sum(row["retrieval_metrics"][name] for row in answerable_rows)
        / len(answerable_rows)
        for name in answerable_rows[0]["retrieval_metrics"]
    }
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, text=True
        ).strip()
    except subprocess.CalledProcessError:
        git_commit = None

    output = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(args.dataset.resolve()),
        "question_ids": [row["id"] for row in rows],
        "git_commit": git_commit,
        "config": {
            "embedding_model": settings.embedding_model,
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model,
            "judge_provider": settings.judge_provider,
            "judge_model": settings.judge_model,
            "timeout_seconds": EVALUATION_TIMEOUT_SECONDS,
            "top_k": settings.top_k,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
        },
        "summary": {
            "total_questions": len(rows),
            "answerable_questions": len(answerable_rows),
            "unanswerable_questions": len(rows) - len(answerable_rows),
            "retrieval_metrics": retrieval_averages,
            "generation_metrics": metric_averages,
            "refusal_accuracy": sum(refusal_results) / len(refusal_results),
            "refusal_detection": "Russian refusal phrase matching",
        },
        "items": evaluated_rows,
    }

    results_dir = ROOT_DIR / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    results_path = results_dir / f"baseline_{timestamp}.json"
    results_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Результаты сохранены: {results_path}")


if __name__ == "__main__":
    main()
