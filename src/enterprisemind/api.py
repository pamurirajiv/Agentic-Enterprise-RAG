import os
import sqlite3
import uuid
from datetime import UTC
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agent import EnterpriseAgent
from .config import get_settings
from .knowledge import KnowledgeBase
from .models import ActionDecision, AskRequest, AskResponse, DocumentInfo, IncidentIn, Principal
from .security import current_principal, rate_limit, require_roles
from .store import Store, utcnow

app = FastAPI(
    title="EnterpriseMind AI",
    version="0.1.0",
    description="Tenant scoped enterprise knowledge and operations assistant",
)


@lru_cache
def get_store() -> Store:
    return Store(get_settings().sqlite_path)


@lru_cache
def get_knowledge() -> KnowledgeBase:
    settings = get_settings()
    if not settings.gemini_api_key:
        raise HTTPException(503, "GEMINI_API_KEY is not configured")
    return KnowledgeBase(settings, get_store())


@lru_cache
def get_agent() -> EnterpriseAgent:
    settings = get_settings()
    if settings.langsmith_tracing:
        if not settings.langsmith_api_key:
            raise HTTPException(503, "LANGSMITH_API_KEY is required when tracing is enabled")
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    return EnterpriseAgent(settings, get_store(), get_knowledge())


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health():
    settings = get_settings()
    return {
        "status": "ok",
        "gemini_configured": bool(settings.gemini_api_key),
        "auth_configured": bool(settings.jwt_secret),
    }


@app.get("/api/me")
def me(principal: Principal = Depends(current_principal)):
    return principal


@app.post("/api/ask", response_model=AskResponse, dependencies=[Depends(rate_limit)])
def ask(
    body: AskRequest,
    principal: Principal = Depends(current_principal),
    agent: EnterpriseAgent = Depends(get_agent),
):
    return agent.ask(principal, body.question, body.conversation_id)


@app.post("/api/documents", dependencies=[Depends(rate_limit)])
async def upload_document(
    file: UploadFile = File(...),
    title: str = Form(...),
    source: str = Form(...),
    version: str = Form(...),
    audience: str = Form("all"),
    classification: str = Form("internal"),
    principal: Principal = Depends(require_roles("admin")),
    knowledge: KnowledgeBase = Depends(get_knowledge),
):
    settings = get_settings()
    if any(len(x) > 200 or not x.strip() for x in (title, source, version)):
        raise HTTPException(422, "Title, source and version must be 1–200 characters")
    data = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
    try:
        return knowledge.ingest(
            principal,
            file.filename or "",
            data,
            title=title,
            source=source,
            version=version,
            audience=audience,
            classification=classification,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/documents", response_model=list[DocumentInfo])
def documents(principal: Principal = Depends(current_principal), store: Store = Depends(get_store)):
    from .knowledge import allowed

    return [
        d
        for d in store.list_documents(principal.tenant)
        if allowed(principal, d["audience"], d["classification"])
    ]


@app.post("/api/incidents", dependencies=[Depends(rate_limit)])
def add_incident(
    item: IncidentIn,
    principal: Principal = Depends(require_roles("it", "admin")),
    store: Store = Depends(get_store),
):
    try:
        from datetime import datetime

        parsed = datetime.fromisoformat(item.occurred_at)
        if parsed.tzinfo is None:
            raise ValueError("Timezone required")
        incident_id = str(uuid.uuid4())
        payload = item.model_dump()
        payload["occurred_at"] = parsed.astimezone(UTC).isoformat()
        store.add_incident({"id": incident_id, "tenant": principal.tenant, **payload})
    except sqlite3.IntegrityError:
        raise HTTPException(409, "Incident code already exists") from None
    except ValueError:
        raise HTTPException(422, "occurred_at must be ISO 8601") from None
    store.audit(
        principal.tenant, principal.subject, "incident.create", incident_id, {"code": item.code}
    )
    return {"id": incident_id, "status": "created"}


@app.get("/api/actions")
def actions(
    principal: Principal = Depends(require_roles("admin", "approver")),
    store: Store = Depends(get_store),
):
    return store.list_actions(principal.tenant)


@app.post("/api/actions/{action_id}/decision", dependencies=[Depends(rate_limit)])
def decide_action(
    action_id: str,
    decision: ActionDecision,
    principal: Principal = Depends(require_roles("admin", "approver")),
    store: Store = Depends(get_store),
):
    try:
        result = store.decide_action(
            principal.tenant, action_id, principal.subject, decision.approve, decision.reason
        )
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    if not result:
        raise HTTPException(404, "Action not found")
    store.audit(
        principal.tenant,
        principal.subject,
        "action.decided",
        action_id,
        {"approved": decision.approve, "reason": decision.reason},
    )
    return {
        "id": action_id,
        "status": "approved" if decision.approve else "rejected",
        "ticket_id": f"TKT-{action_id[:8].upper()}" if decision.approve else None,
    }


@app.get("/api/dashboard")
def dashboard(principal: Principal = Depends(current_principal), store: Store = Depends(get_store)):
    return store.dashboard(principal.tenant)


class EvalCase(BaseModel):
    question: str = Field(min_length=3, max_length=3000)
    expected_source: str | None = None


class EvalBatch(BaseModel):
    cases: list[EvalCase] = Field(min_length=1, max_length=100)


@app.post("/api/evaluations/run", dependencies=[Depends(rate_limit)])
def run_evaluation(
    batch: EvalBatch,
    principal: Principal = Depends(require_roles("admin")),
    agent: EnterpriseAgent = Depends(get_agent),
    store: Store = Depends(get_store),
):
    results = []
    for case in batch.cases:
        response = agent.ask(principal, case.question)
        source_hit = int(
            bool(case.expected_source)
            and any(c.source == case.expected_source for c in response.citations)
        )
        with store.connect() as db:
            db.execute(
                "INSERT INTO evaluations(id,tenant,question,expected_source,answer,grounded,source_hit,latency_ms,created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    str(uuid.uuid4()),
                    principal.tenant,
                    case.question,
                    case.expected_source,
                    response.answer,
                    int(response.grounded),
                    source_hit,
                    response.latency_ms,
                    utcnow(),
                ),
            )
        results.append(
            {
                "question": case.question,
                "grounded": response.grounded,
                "source_hit": bool(source_hit),
                "latency_ms": response.latency_ms,
                "answer": response.answer,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "estimated_cost_usd": response.estimated_cost_usd,
            }
        )
    return {
        "count": len(results),
        "results": results,
        "grounded_rate": sum(r["grounded"] for r in results) / len(results),
        "source_hit_rate": sum(r["source_hit"] for r in results) / len(results),
    }
