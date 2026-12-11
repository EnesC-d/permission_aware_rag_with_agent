from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field

from permrag import __version__
from permrag.agent import AgentError
from permrag.auth import AuthError, Principal, authenticate
from permrag.config import Settings, get_settings
from permrag.llm import MissingAPIKey
from permrag.models import Answer
from permrag.rag.service import ask, open_store


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)
    agent: bool = True


class SourceOut(BaseModel):
    chunk_id: str
    file: str
    section: str
    score: float
    channels: list[str] = []


class UsageOut(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_prompt_tokens: int = 0


class ChatResponse(BaseModel):
    answer: str
    citations: list[str]
    sources: list[SourceOut]
    used_fallback: bool
    citation_status: str
    trace_id: str
    latency_ms: float
    cost_usd: float
    usage: UsageOut
    agent: dict[str, Any] | None = None


class WhoAmI(BaseModel):
    subject: str
    roles: list[str]
    tenant_id: str
    auth_method: str
    token_id: str


def _principal_from_request(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> Principal:
    settings: Settings = request.app.state.settings
    try:
        return authenticate(
            authorization=authorization,
            api_key=x_api_key,
            settings=settings,
        )
    except AuthError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"authentication required: {exc}",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def _to_response(answer: Answer) -> ChatResponse:
    generation = answer.generation
    usage = UsageOut(
        prompt_tokens=generation.usage.prompt_tokens if generation else 0,
        completion_tokens=generation.usage.completion_tokens if generation else 0,
        total_tokens=generation.usage.total_tokens if generation else 0,
        cached_prompt_tokens=generation.usage.cached_prompt_tokens if generation else 0,
    )
    return ChatResponse(
        answer=answer.text,
        citations=answer.valid_citations,
        sources=[
            SourceOut(
                chunk_id=chunk.chunk_id,
                file=chunk.filename,
                section=chunk.heading_path,
                score=round(chunk.score, 6),
                channels=list(chunk.channels),
            )
            for chunk in answer.retrieved
        ],
        used_fallback=answer.used_fallback,
        citation_status=answer.citation_status,
        trace_id=answer.trace_id,
        latency_ms=round(answer.total_ms, 1),
        cost_usd=round(generation.cost_usd, 8) if generation else 0.0,
        usage=usage,
        agent=answer.extras.get("agent"),
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(
        title="PermRAG",
        version=__version__,
        description="Permission-aware RAG with hybrid retrieval and a bounded agent.",
    )
    app.state.settings = settings or get_settings()

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    def readyz() -> dict[str, Any]:
        try:
            with open_store(app.state.settings) as store:
                ready = store.health()
        except Exception as exc:  # noqa: BLE001 - readiness must not leak internals
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="database not ready",
            ) from exc
        if not ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="database not ready",
            )
        return {"status": "ready"}

    @app.get("/whoami", response_model=WhoAmI)
    def whoami(principal: Principal = Depends(_principal_from_request)) -> WhoAmI:
        return WhoAmI(
            subject=principal.subject,
            roles=principal.role_list,
            tenant_id=principal.tenant_id,
            auth_method=principal.auth_method,
            token_id=principal.token_id,
        )

    @app.post("/chat", response_model=ChatResponse)
    def chat(
        body: ChatRequest,
        response: Response,
        principal: Principal = Depends(_principal_from_request),
    ) -> ChatResponse:
        try:
            answer = ask(
                body.message,
                principal=principal,
                settings=app.state.settings,
                k=body.k,
                agent=body.agent,
            )
        except MissingAPIKey as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except AgentError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        except Exception as exc:  # noqa: BLE001 - do not leak stack traces
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="request failed",
            ) from exc

        response.headers["X-Trace-Id"] = answer.trace_id
        return _to_response(answer)

    return app


app = create_app()
