"""Run retrieval and answer generation for a single question."""

import os

from openai import OpenAI

from app.config import load_settings
from app.rag.embeddings import create_embedding_provider
from app.rag.retriever import search


SYSTEM_PROMPT = """Ты отвечаешь на вопросы по технической документации Kia Rio 4.
Используй только факты из переданных фрагментов руководства. Не добавляй сведения
из общих знаний и не выводи технические характеристики, интервалы или рекомендации,
которых нет в контексте. Если контекста недостаточно, прямо скажи об этом и не
предполагай ответ. Если фрагменты противоречат друг другу, укажи на противоречие.
Отвечай кратко и конкретно. Каждый фактический вывод сопровождай ссылкой вида [1],
используя номера фрагментов из контекста. Пиши по-русски."""


def _generate_answer(
    question: str,
    chunks: list[dict],
    settings,
    timeout_seconds: int,
) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing from .env or environment")

    context = "\n\n".join(
        f"[{number}] {chunk['metadata']['source_document']}, "
        f"стр. {chunk['metadata']['page']}, раздел: {chunk['metadata']['section']}\n"
        f"{chunk['text']}"
        for number, chunk in enumerate(chunks, start=1)
    )
    client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
        timeout=timeout_seconds,
    )
    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Фрагменты руководства:\n\n{context}\n\nВопрос: {question}",
            },
        ],
        max_completion_tokens=settings.llm_max_tokens,
        temperature=0,
        reasoning_effort="low",
    )
    return response.choices[0].message.content or ""


def ask(question: str, timeout_seconds: int | None = None) -> dict:
    settings = load_settings()
    if timeout_seconds is None:
        timeout_seconds = settings.timeout_seconds

    embedding_provider = create_embedding_provider(
        settings.embedding_provider,
        settings.embedding_model,
        timeout_seconds,
        settings.embedding_max_retries,
    )
    chunks = search(
        settings.chroma_path,
        settings.collection_name,
        embedding_provider,
        question,
        settings.top_k,
    )
    if not chunks:
        return {
            "answer": "В найденных фрагментах руководства недостаточно информации для ответа.",
            "sources": [],
            "retrieved_chunks": [],
        }

    answer = _generate_answer(question, chunks, settings, timeout_seconds)
    sources = [
        {
            "reference": number,
            "document": chunk["metadata"]["source_document"],
            "page": chunk["metadata"]["page"],
            "section": chunk["metadata"]["section"],
            "chunk_id": chunk["id"],
        }
        for number, chunk in enumerate(chunks, start=1)
    ]
    return {"answer": answer, "sources": sources, "retrieved_chunks": chunks}
