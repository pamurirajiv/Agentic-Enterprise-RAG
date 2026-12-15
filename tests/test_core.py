from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from enterprisemind.agent import EnterpriseAgent, classify
from enterprisemind.api import app, get_agent, get_settings, get_store
from enterprisemind.config import Settings
from enterprisemind.knowledge import KnowledgeBase
from enterprisemind.models import AnswerDraft, Principal
from enterprisemind.security import issue_token
from enterprisemind.store import Store


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[float(len(t)), 1.0] for t in texts]

    def embed_query(self, text):
        return [float(len(text)), 1.0]


class FakeCollection:
    def __init__(self):
        self.items = {}

    def upsert(self, ids, embeddings, documents, metadatas):
        for i, text, meta in zip(ids, documents, metadatas):
            self.items[i] = (text, meta)

    def delete(self, ids):
        for i in ids:
            self.items.pop(i, None)

    def count(self):
        return len(self.items)

    def query(self, query_embeddings, n_results, where, include):
        tenant = where.get("tenant") or where["$and"][0]["tenant"]
        ids = [i for i, (_, meta) in self.items.items() if meta["tenant"] == tenant]
        return {"ids": [ids[:n_results]]}


class FakeStructured:
    def invoke(self, messages):
        text = messages[-1].content
        import re

        ids = re.findall(r'"id": "([^"]+)"', text)
        return AnswerDraft(
            answer="The policy allows three days [source].",
            citation_ids=ids[:1],
            sufficient_evidence=bool(ids),
        )


class FakeLLM:
    def with_structured_output(self, schema, **kwargs):
        return FakeStructured()


@pytest.fixture
def setup(tmp_path):
    settings = Settings(data_dir=tmp_path, gemini_api_key="test", jwt_secret="x" * 32)
    store = Store(settings.sqlite_path)
    kb = KnowledgeBase(
        settings, store, embeddings=FakeEmbeddings(), collection=FakeCollection(), llm=FakeLLM()
    )
    admin = Principal(subject="owner", tenant="acme", role="admin")
    employee = Principal(subject="alice", tenant="acme", role="employee")
    return settings, store, kb, admin, employee


def test_ingestion_search_and_tenant_isolation(setup):
    _, store, kb, admin, employee = setup
    data = b"# Remote Work\n\nEmployees may work remotely three days per week."
    result = kb.ingest(
        admin,
        "policy.md",
        data,
        title="Policy",
        source="HR-1",
        version="2026",
        audience="all",
        classification="internal",
    )
    assert result["status"] == "indexed"
    assert (
        kb.ingest(
            admin,
            "policy.md",
            data,
            title="Policy",
            source="HR-1",
            version="2026",
            audience="all",
            classification="internal",
        )["status"]
        == "unchanged"
    )
    assert kb.search(employee, "remote work three days")[0]["source"] == "HR-1"
    stranger = Principal(subject="bob", tenant="other", role="admin")
    assert kb.search(stranger, "remote work") == []
    assert len(store.list_documents("acme")) == 1


def test_restricted_document_not_returned(setup):
    _, _, kb, admin, employee = setup
    kb.ingest(
        admin,
        "secret.txt",
        b"Salary strategy for 2026 is confidential.",
        title="Secret",
        source="HR-2",
        version="1",
        audience="all",
        classification="restricted",
    )
    assert kb.search(employee, "salary strategy") == []
    assert kb.search(admin, "salary strategy")


def test_agent_grounding_and_approval(setup):
    settings, store, kb, admin, employee = setup
    kb.ingest(
        admin,
        "policy.md",
        b"Remote work allows three days per week.",
        title="Policy",
        source="HR-1",
        version="2026",
        audience="all",
        classification="internal",
    )
    agent = EnterpriseAgent(settings, store, kb, llm=FakeLLM())
    response = agent.ask(employee, "What is the remote work policy?")
    assert response.grounded and response.citations[0].source == "HR-1"
    request = agent.ask(employee, "Raise an IT ticket for my laptop issue")
    assert request.action_id
    with pytest.raises(PermissionError):
        store.decide_action("acme", request.action_id, "alice", True, "I approve")
    decision = store.decide_action("acme", request.action_id, "manager", True, "Approved request")
    assert decision["status"] == "pending"
    assert store.dashboard("acme")["pending_actions"] == 0
    with pytest.raises(ValueError):
        store.decide_action("acme", request.action_id, "manager", True, "Again")


def test_incident_metrics_and_router(setup):
    settings, store, kb, admin, _ = setup
    store.add_incident(
        {
            "id": "1",
            "tenant": "acme",
            "code": "INC-502",
            "title": "VPN outage",
            "severity": "critical",
            "department": "IT",
            "status": "open",
            "summary": "Authentication loop",
            "occurred_at": datetime.now(UTC).isoformat(),
        }
    )
    agent = EnterpriseAgent(settings, store, kb, llm=FakeLLM())
    result = agent.ask(admin, "Analyze all critical incidents from the last 30 days")
    assert result.intent == "incident_analysis" and result.grounded
    assert classify("Is this expense compliant with policy?") == "compliance"
    assert classify("Which departments are affected?") == "graph"


def test_api_auth_and_approval_boundary(setup):
    settings, store, kb, admin, employee = setup
    agent = EnterpriseAgent(settings, store, kb, llm=FakeLLM())
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_agent] = lambda: agent
    try:
        client = TestClient(app)
        assert client.get("/api/dashboard").status_code == 401
        employee_headers = {"Authorization": "Bearer " + issue_token(employee, settings)}
        admin_headers = {"Authorization": "Bearer " + issue_token(admin, settings)}
        assert (
            client.post(
                "/api/incidents",
                headers=employee_headers,
                json={
                    "code": "INC-900",
                    "title": "Network incident",
                    "severity": "high",
                    "department": "IT",
                    "summary": "Network unavailable",
                    "occurred_at": datetime.now(UTC).isoformat(),
                },
            ).status_code
            == 403
        )
        response = client.post(
            "/api/ask",
            headers=employee_headers,
            json={"question": "Raise an IT ticket for my laptop issue"},
        )
        assert response.status_code == 200
        action_id = response.json()["action_id"]
        assert client.get("/api/actions", headers=employee_headers).status_code == 403
        assert (
            client.post(
                f"/api/actions/{action_id}/decision",
                headers=admin_headers,
                json={"approve": True, "reason": "Approved"},
            ).status_code
            == 200
        )
    finally:
        app.dependency_overrides.clear()


def test_real_chroma_acl_filter(tmp_path):
    settings = Settings(data_dir=tmp_path, gemini_api_key="test", jwt_secret="x" * 32)
    store = Store(settings.sqlite_path)
    kb = KnowledgeBase(settings, store, embeddings=FakeEmbeddings(), llm=FakeLLM())
    admin = Principal(subject="admin", tenant="tenant-a", role="admin")
    employee = Principal(subject="user", tenant="tenant-a", role="employee")
    kb.ingest(
        admin,
        "public.md",
        b"VPN users must complete MFA.",
        title="VPN rule",
        source="SEC-1",
        version="1",
        audience="all",
        classification="internal",
    )
    kb.ingest(
        admin,
        "secret.md",
        b"VPN emergency key rotation plan.",
        title="Secret",
        source="SEC-2",
        version="1",
        audience="admin",
        classification="restricted",
    )
    assert {c["source"] for c in kb.search(employee, "VPN")} == {"SEC-1"}
    assert {c["source"] for c in kb.search(admin, "VPN")} == {"SEC-1", "SEC-2"}


def test_fabricated_citation_causes_abstention(setup):
    settings, store, kb, admin, _ = setup
    kb.ingest(
        admin,
        "policy.md",
        b"The policy allows two remote days.",
        title="Policy",
        source="HR-1",
        version="1",
        audience="all",
        classification="internal",
    )

    class BadStructured:
        def invoke(self, messages):
            return AnswerDraft(
                answer="Four days are allowed.", citation_ids=["made-up"], sufficient_evidence=True
            )

    class BadLLM:
        def with_structured_output(self, schema, **kwargs):
            return BadStructured()

    response = EnterpriseAgent(settings, store, kb, llm=BadLLM()).ask(
        admin, "How many remote days does the policy allow?"
    )
    assert not response.grounded
    assert response.citations == []
    assert "insufficient" in response.answer.lower()
