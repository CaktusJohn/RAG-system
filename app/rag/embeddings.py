"""Provider-neutral interface and Mistral embeddings implementation."""

import math
import os
import time
from typing import Protocol

from mistralai.client import Mistral


class EmbeddingProvider(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one finite vector for each input text."""


class MistralEmbeddings:
    def __init__(self, model: str, timeout_seconds: int, max_retries: int) -> None:
        api_key = os.getenv("MISTRAL_API_KEY")
        if not api_key:
            raise RuntimeError("MISTRAL_API_KEY is missing from .env or environment")
        self.model = model
        self.max_retries = max_retries
        self.client = Mistral(api_key=api_key, timeout_ms=timeout_seconds * 1000)

    def embed(self, texts: list[str]) -> list[list[float]]:
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.embeddings.create(model=self.model, inputs=texts)
                break
            except Exception as exc:
                raw_response = getattr(exc, "raw_response", None)
                if getattr(raw_response, "status_code", None) != 429 or attempt == self.max_retries:
                    raise
                retry_after = getattr(raw_response, "headers", {}).get("retry-after")
                try:
                    delay = float(retry_after) if retry_after else min(60, 2**attempt)
                except (TypeError, ValueError):
                    delay = min(60, 2**attempt)
                print(f"Mistral rate limit: retrying in {delay:g}s ({attempt + 1}/{self.max_retries})")
                time.sleep(delay)
        data = sorted(response.data, key=lambda item: item.index)
        vectors = [item.embedding for item in data]
        if len(vectors) != len(texts):
            raise RuntimeError(f"Expected {len(texts)} embeddings, received {len(vectors)}")
        if not vectors or any(not vector for vector in vectors):
            raise RuntimeError("Embeddings API returned an empty vector")
        dimensions = len(vectors[0])
        if any(len(vector) != dimensions for vector in vectors):
            raise RuntimeError("Embeddings API returned inconsistent vector dimensions")
        if any(not math.isfinite(value) for vector in vectors for value in vector):
            raise RuntimeError("Embeddings API returned a non-finite value")
        return vectors


def create_embedding_provider(
    provider: str,
    model: str,
    timeout_seconds: int,
    max_retries: int,
) -> EmbeddingProvider:
    if provider == "mistral":
        return MistralEmbeddings(model, timeout_seconds, max_retries)
    raise ValueError(f"Unsupported embedding provider: {provider}")
