"""中文健康事實查核 — demo 網站（FastAPI）。

單一服務同時 serve 靜態單頁與推理 API，跑在有 GPU 的機器上。

啟動（在 repo root）：
    uv run uvicorn app:app --app-dir webapp --host 0.0.0.0 --port 8000

路由：
    GET  /              單頁網站
    GET  /api/examples  預設範例（前端塞按鈕）
    POST /api/classify  {claim, evidence} -> {label, label_zh, emoji, reason, latency_ms}
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

import infer

HERE = Path(__file__).resolve().parent
INDEX_HTML = HERE / "static" / "index.html"
EXAMPLES_JSON = HERE / "examples.json"


@asynccontextmanager
async def lifespan(app: FastAPI):
    infer.load()  # 啟動時把模型載進記憶體常駐
    yield


app = FastAPI(title="CHEF Health Fact-Checker Demo", lifespan=lifespan)


class ClassifyRequest(BaseModel):
    claim: str = Field(min_length=1, max_length=2000)
    evidence: str = Field(default="", max_length=8000)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.get("/api/examples")
def examples() -> JSONResponse:
    data = json.loads(EXAMPLES_JSON.read_text(encoding="utf-8")) if EXAMPLES_JSON.exists() else []
    return JSONResponse(data)


@app.post("/api/classify")
def classify(req: ClassifyRequest) -> JSONResponse:
    result = infer.classify(req.claim.strip(), req.evidence.strip())
    return JSONResponse(result)
