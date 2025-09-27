from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from .ingest import build_vectorstore
from .rag import answer
from .agent import run_agent

app = FastAPI(title="RAG + Agent API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

class AskRequest(BaseModel):
    question: str


@app.get("/")
def root():
    return {"ok": True, "service": "rag-agent-api"}

@app.post("/ingest")
def ingest():
    build_vectorstore("data")
    return {"status": "ok", "message": "Vector store built and persisted."}

@app.post("/ask")
def ask(body: AskRequest):
    return answer(body.question)

@app.post("/agent")
def agent(body: AskRequest):
    return run_agent(body.question)
