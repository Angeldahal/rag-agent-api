from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from .ingest import build_vectorstore
from .rag import answer
from .agent import run_agent
from .config import settings
from .limits import rate_limit_middleware

app = FastAPI(title="RAG + Agent API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)
app.middleware("http")(rate_limit_middleware(rate=0.8, capacity=10))

class AskRequest(BaseModel):
    question: str

def _auth(x_api_key: str | None, expected: str | None):
    if expected and (x_api_key != expected):
        raise HTTPException(status_code=401, details="Invalid API key")

@app.get("/")
def root():
    return {"ok": True, "service": "rag-agent-api"}

@app.post("/ingest")
def ingest(x_api_key: str | None = Header(default=None, alias="x-api-key")):
    _auth(x_api_key, settings.api_key)
    build_vectorstore("data")
    return {"status": "ok", "message": "Vector store built and persisted."}

@app.post("/ask")
def ask(body: AskRequest, x_api_key: str | None = Header(default=None, alias="x-api-key")):
    _auth(x_api_key, settings.api_key)
    return answer(body.question)

@app.post("/agent")
def agent(body: AskRequest, x_api_key: str | None = Header(default=None, alias="x-api-key")):
    _auth(x_api_key, settings.api_key)
    return run_agent(body.question)
