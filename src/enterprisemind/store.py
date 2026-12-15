import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def utcnow() -> str:
    return datetime.now(UTC).isoformat()


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.init()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA journal_mode=WAL")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def init(self) -> None:
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, tenant TEXT NOT NULL, title TEXT NOT NULL,
                    source TEXT NOT NULL, version TEXT NOT NULL, audience TEXT NOT NULL,
                    classification TEXT NOT NULL, sha256 TEXT NOT NULL,
                    chunks INTEGER NOT NULL, created_at TEXT NOT NULL,
                    UNIQUE(tenant, source, version)
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id),
                    tenant TEXT NOT NULL, section TEXT NOT NULL, page INTEGER,
                    ordinal INTEGER NOT NULL, content TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    content, content='chunks', content_rowid='rowid', tokenize='porter unicode61'
                );
                CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(rowid, content) VALUES (new.rowid, new.content);
                END;
                CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, content)
                    VALUES ('delete', old.rowid, old.content);
                END;
                CREATE TABLE IF NOT EXISTS incidents (
                    id TEXT PRIMARY KEY, tenant TEXT NOT NULL, code TEXT NOT NULL,
                    title TEXT NOT NULL, severity TEXT NOT NULL, department TEXT NOT NULL,
                    status TEXT NOT NULL, summary TEXT NOT NULL, occurred_at TEXT NOT NULL,
                    UNIQUE(tenant, code)
                );
                CREATE TABLE IF NOT EXISTS relationships (
                    tenant TEXT NOT NULL, document_id TEXT NOT NULL,
                    entity_type TEXT NOT NULL, entity_name TEXT NOT NULL,
                    PRIMARY KEY(tenant, document_id, entity_type, entity_name)
                );
                CREATE TABLE IF NOT EXISTS actions (
                    id TEXT PRIMARY KEY, tenant TEXT NOT NULL, kind TEXT NOT NULL,
                    payload TEXT NOT NULL, status TEXT NOT NULL, requested_by TEXT NOT NULL,
                    decided_by TEXT, decision_reason TEXT, created_at TEXT NOT NULL,
                    decided_at TEXT
                );
                CREATE TABLE IF NOT EXISTS tickets (
                    id TEXT PRIMARY KEY, tenant TEXT NOT NULL, kind TEXT NOT NULL,
                    requester TEXT NOT NULL, description TEXT NOT NULL,
                    action_id TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS evaluations (
                    id TEXT PRIMARY KEY, tenant TEXT NOT NULL, question TEXT NOT NULL,
                    expected_source TEXT, answer TEXT NOT NULL, grounded INTEGER NOT NULL,
                    source_hit INTEGER NOT NULL, latency_ms INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL,
                    actor TEXT NOT NULL, event TEXT NOT NULL, target TEXT NOT NULL,
                    details TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_documents_tenant ON documents(tenant);
                CREATE INDEX IF NOT EXISTS idx_chunks_tenant ON chunks(tenant);
                CREATE INDEX IF NOT EXISTS idx_incidents_tenant_date ON incidents(tenant, occurred_at);
                CREATE INDEX IF NOT EXISTS idx_actions_tenant ON actions(tenant, status);
            """)

    def audit(self, tenant: str, actor: str, event: str, target: str, details: dict | None = None):
        with self.connect() as db:
            db.execute(
                "INSERT INTO audit(tenant, actor, event, target, details, created_at) "
                "VALUES(?,?,?,?,?,?)",
                (tenant, actor, event, target, json.dumps(details or {}), utcnow()),
            )

    def list_documents(self, tenant: str) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT id,title,source,version,audience,classification,chunks,created_at "
                "FROM documents WHERE tenant=? ORDER BY created_at DESC",
                (tenant,),
            ).fetchall()
            return [dict(r) for r in rows]

    def find_document(self, tenant: str, source: str, version: str) -> dict | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM documents WHERE tenant=? AND source=? AND version=?",
                (tenant, source, version),
            ).fetchone()
            return dict(row) if row else None

    def save_document(self, document: dict, chunks: list[dict], departments: list[str]):
        with self.connect() as db:
            db.execute(
                "INSERT INTO documents(id,tenant,title,source,version,audience,classification,sha256,chunks,created_at) "
                "VALUES(:id,:tenant,:title,:source,:version,:audience,:classification,:sha256,:chunks,:created_at)",
                document,
            )
            db.executemany(
                "INSERT INTO chunks(id,document_id,tenant,section,page,ordinal,content) "
                "VALUES(:id,:document_id,:tenant,:section,:page,:ordinal,:content)",
                chunks,
            )
            db.executemany(
                "INSERT OR IGNORE INTO relationships(tenant,document_id,entity_type,entity_name) "
                "VALUES(?,?,'department',?)",
                [(document["tenant"], document["id"], d) for d in departments],
            )

    def lexical_search(self, tenant: str, query: str, role: str, limit: int = 30) -> list[str]:
        # FTS accepts a quoted bag of safe tokens, never raw user syntax.
        import re

        terms = re.findall(r"[\w-]{2,}", query.lower())[:16]
        if not terms:
            return []
        expression = " OR ".join('"' + t.replace('"', "") + '"' for t in terms)
        with self.connect() as db:
            rows = db.execute(
                "SELECT c.id FROM chunks_fts f JOIN chunks c ON c.rowid=f.rowid "
                "JOIN documents d ON d.id=c.document_id "
                "WHERE chunks_fts MATCH ? AND c.tenant=? "
                "AND (d.audience='all' OR d.audience=? OR ?='admin') "
                "AND (d.classification='internal' OR ?='admin') "
                "ORDER BY bm25(chunks_fts) LIMIT ?",
                (expression, tenant, role, role, role, limit),
            ).fetchall()
            return [r["id"] for r in rows]

    def get_chunks(self, tenant: str, ids: list[str]) -> list[dict]:
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        with self.connect() as db:
            rows = db.execute(
                "SELECT c.*,d.title,d.source,d.version,d.audience,d.classification "
                "FROM chunks c JOIN documents d ON d.id=c.document_id "
                f"WHERE c.tenant=? AND c.id IN ({placeholders})",
                (tenant, *ids),
            ).fetchall()
            return [dict(r) for r in rows]

    def related_documents(self, tenant: str, department: str) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT d.id,d.title,d.source,d.version FROM relationships r "
                "JOIN documents d ON d.id=r.document_id "
                "WHERE r.tenant=? AND r.entity_type='department' AND lower(r.entity_name)=lower(?)",
                (tenant, department),
            ).fetchall()
            return [dict(r) for r in rows]

    def document_relationships(self, tenant: str, document_ids: list[str]) -> list[dict]:
        if not document_ids:
            return []
        placeholders = ",".join("?" for _ in document_ids)
        with self.connect() as db:
            rows = db.execute(
                "SELECT r.document_id,r.entity_type,r.entity_name FROM relationships r "
                f"WHERE r.tenant=? AND r.document_id IN ({placeholders})",
                (tenant, *document_ids),
            ).fetchall()
            return [dict(r) for r in rows]

    def add_incident(self, item: dict):
        with self.connect() as db:
            db.execute(
                "INSERT INTO incidents(id,tenant,code,title,severity,department,status,summary,occurred_at) "
                "VALUES(:id,:tenant,:code,:title,:severity,:department,:status,:summary,:occurred_at)",
                item,
            )

    def incident_report(self, tenant: str, start: str, end: str) -> dict[str, Any]:
        # Parameterized, fixed SQL is the deliberate boundary for structured data access.
        with self.connect() as db:
            totals = db.execute(
                "SELECT severity,count(*) AS n FROM incidents "
                "WHERE tenant=? AND occurred_at>=? AND occurred_at<? GROUP BY severity",
                (tenant, start, end),
            ).fetchall()
            rows = db.execute(
                "SELECT code,title,severity,department,status,summary,occurred_at "
                "FROM incidents WHERE tenant=? AND occurred_at>=? AND occurred_at<? "
                "ORDER BY occurred_at DESC LIMIT 200",
                (tenant, start, end),
            ).fetchall()
        incidents = [dict(r) for r in rows]
        counts = {r["severity"]: r["n"] for r in totals}
        return {
            "count": sum(counts.values()),
            "incidents": incidents,
            "by_severity": {s: counts.get(s, 0) for s in ("critical", "high", "medium", "low")},
        }

    def find_incident(self, tenant: str, code: str) -> dict | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM incidents WHERE tenant=? AND code=?", (tenant, code)
            ).fetchone()
            return dict(row) if row else None

    def create_action(self, action: dict):
        with self.connect() as db:
            db.execute(
                "INSERT INTO actions(id,tenant,kind,payload,status,requested_by,created_at) "
                "VALUES(:id,:tenant,:kind,:payload,'pending',:requested_by,:created_at)",
                action,
            )

    def list_actions(self, tenant: str) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT * FROM actions WHERE tenant=? ORDER BY created_at DESC LIMIT 100", (tenant,)
            ).fetchall()
            return [dict(r) for r in rows]

    def decide_action(
        self, tenant: str, action_id: str, approver: str, approve: bool, reason: str
    ) -> dict | None:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT * FROM actions WHERE id=? AND tenant=?", (action_id, tenant)
            ).fetchone()
            if not row:
                return None
            action = dict(row)
            if action["status"] != "pending":
                raise ValueError("Action already decided")
            if action["requested_by"] == approver:
                raise PermissionError("Requester cannot approve their own action")
            db.execute(
                "UPDATE actions SET status=?,decided_by=?,decision_reason=?,decided_at=? "
                "WHERE id=? AND tenant=? AND status='pending'",
                (
                    "approved" if approve else "rejected",
                    approver,
                    reason,
                    utcnow(),
                    action_id,
                    tenant,
                ),
            )
            if approve:
                payload = json.loads(action["payload"])
                db.execute(
                    "INSERT INTO tickets(id,tenant,kind,requester,description,action_id,created_at) "
                    "VALUES(?,?,?,?,?,?,?)",
                    (
                        f"TKT-{action_id[:8].upper()}",
                        tenant,
                        action["kind"],
                        action["requested_by"],
                        payload["description"],
                        action_id,
                        utcnow(),
                    ),
                )
            return action

    def dashboard(self, tenant: str) -> dict:
        with self.connect() as db:

            def count(table: str) -> int:
                return db.execute(
                    f"SELECT count(*) FROM {table} WHERE tenant=?", (tenant,)
                ).fetchone()[0]

            evaluations = db.execute(
                "SELECT avg(grounded),avg(source_hit),avg(latency_ms) FROM evaluations WHERE tenant=?",
                (tenant,),
            ).fetchone()
            usage = db.execute(
                "SELECT sum(CAST(json_extract(details,'$.input_tokens') AS INTEGER)), "
                "sum(CAST(json_extract(details,'$.output_tokens') AS INTEGER)), "
                "sum(CAST(json_extract(details,'$.estimated_cost_usd') AS REAL)) "
                "FROM audit WHERE tenant=? AND event='question.answered'",
                (tenant,),
            ).fetchone()
            return {
                "documents": count("documents"),
                "chunks": count("chunks"),
                "incidents": count("incidents"),
                "pending_actions": db.execute(
                    "SELECT count(*) FROM actions WHERE tenant=? AND status='pending'",
                    (tenant,),
                ).fetchone()[0],
                "evaluations": count("evaluations"),
                "grounded_rate": evaluations[0],
                "source_hit_rate": evaluations[1],
                "avg_latency_ms": evaluations[2],
                "input_tokens": usage[0] or 0,
                "output_tokens": usage[1] or 0,
                "estimated_cost_usd": usage[2],
            }
