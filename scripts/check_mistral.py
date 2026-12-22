"""Check Mistral embeddings and chat access using a tiny sample."""

import math
import os
import sys
from mistralai.client import Mistral

from app.config import load_settings


def main() -> int:
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        print("MISTRAL_API_KEY is missing. Set it in .env or the environment.", file=sys.stderr)
        return 2

    try:
        settings = load_settings()
        client = Mistral(
            api_key=api_key,
            timeout_ms=settings.timeout_seconds * 1000,
        )

        embedding_response = client.embeddings.create(
            model=settings.embedding_model,
            inputs=["Kia Rio 4: проверка API embeddings.", "Проверка второго короткого текста."],
        )
        vectors = [item.embedding for item in embedding_response.data]
        if len(vectors) != 2 or not vectors or not vectors[0]:
            raise RuntimeError("Embeddings API returned an unexpected number of empty vectors")
        dimensions = len(vectors[0])
        if any(len(vector) != dimensions for vector in vectors):
            raise RuntimeError("Embeddings API returned vectors with inconsistent dimensions")
        if any(not math.isfinite(value) for vector in vectors for value in vector):
            raise RuntimeError("Embeddings API returned a non-finite value")
        print(f"Embeddings API: OK ({len(vectors)} vectors, {dimensions} dimensions)")

        chat_response = client.chat.complete(
            model=settings.llm_model,
            messages=[{"role": "user", "content": "Ответь одним словом: API работает?"}],
            max_tokens=20,
        )
        answer = chat_response.choices[0].message.content
        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError("Chat API returned an empty or non-text response")
        print(f"Chat API: OK ({answer.strip()})")
    except Exception as exc:  
        print(f"Mistral API check failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
