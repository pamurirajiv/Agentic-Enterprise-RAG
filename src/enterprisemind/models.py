from typing import Literal

from pydantic import BaseModel, Field

Role = Literal["employee", "it", "compliance", "analyst", "approver", "admin"]


class Principal(BaseModel):
    subject: str
    tenant: str
    role: Role


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=3000)
    conversation_id: str | None = Field(default=None, max_length=100)


class Citation(BaseModel):
    chunk_id: str
    title: str
    source: str
    version: str
    page: int | None = None
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    intent: str
    citations: list[Citation] = []
    grounded: bool = False
    action_id: str | None = None
    conversation_id: str
    latency_ms: int
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float | None = None


class DocumentInfo(BaseModel):
    id: str
    title: str
    source: str
    version: str
    audience: str
    classification: str
    chunks: int
    created_at: str


class IncidentIn(BaseModel):
    code: str = Field(min_length=3, max_length=50)
    title: str = Field(min_length=3, max_length=200)
    severity: Literal["low", "medium", "high", "critical"]
    department: str = Field(min_length=2, max_length=80)
    status: Literal["open", "resolved", "closed"] = "open"
    summary: str = Field(min_length=3, max_length=4000)
    occurred_at: str


class ActionDecision(BaseModel):
    approve: bool
    reason: str = Field(min_length=3, max_length=500)


class AnswerDraft(BaseModel):
    answer: str
    citation_ids: list[str]
    sufficient_evidence: bool
