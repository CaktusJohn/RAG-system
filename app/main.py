"""FastAPI application for the Kia Rio 4 RAG pipeline."""

from fastapi import FastAPI
from pydantic import BaseModel

from app.rag.pipeline import ask as ask_rag

app = FastAPI(title="Kia Rio 4 RAG")


class AskRequest(BaseModel):
    question: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask")
def ask_question(request: AskRequest) -> dict:
    return ask_rag(request.question)
