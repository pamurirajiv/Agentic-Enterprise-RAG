from datetime import UTC, datetime, timedelta
from pathlib import Path

from .config import get_settings
from .knowledge import KnowledgeBase
from .models import Principal
from .store import Store


def main():
    settings = get_settings()
    if not settings.gemini_api_key:
        raise SystemExit("Set GEMINI_API_KEY in .env first")
    store = Store(settings.sqlite_path)
    kb = KnowledgeBase(settings, store)
    principal = Principal(subject="demo-seeder", tenant="demo", role="admin")
    root = Path.cwd() / "examples" / "knowledge"
    if not root.is_dir():
        root = Path(__file__).resolve().parents[2] / "examples" / "knowledge"
    if not root.is_dir():
        raise SystemExit("Run the demo seeder from the project root containing examples/knowledge")
    for filename, source, version, title in [
        ("remote-work-2025.md", "HR-WFH", "2025", "Remote Work Policy 2025"),
        ("remote-work-2026.md", "HR-WFH", "2026", "Remote Work Policy 2026"),
        ("incident-runbook.md", "IT-INC-502", "1", "Laptop VPN Incident Runbook"),
    ]:
        path = root / filename
        result = kb.ingest(
            principal,
            filename,
            path.read_bytes(),
            title=title,
            source=source,
            version=version,
            audience="all",
            classification="internal",
        )
        print(filename, result)
    occurred_at = (datetime.now(UTC) - timedelta(days=5)).isoformat()
    for code, severity, department, summary in [
        ("INC-502", "critical", "IT", "VPN authentication loop affected 85 laptops."),
        ("INC-503", "high", "Customer Support", "Ticket queue was delayed for 40 minutes."),
    ]:
        if not store.find_incident("demo", code):
            store.add_incident(
                {
                    "id": code,
                    "tenant": "demo",
                    "code": code,
                    "title": summary.split(" affected")[0],
                    "severity": severity,
                    "department": department,
                    "status": "resolved",
                    "summary": summary,
                    "occurred_at": occurred_at,
                }
            )
    print("Synthetic demo data ready in tenant 'demo'.")


if __name__ == "__main__":
    main()
