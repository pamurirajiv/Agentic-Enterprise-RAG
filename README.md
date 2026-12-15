# EnterpriseMind AI

An enterprise knowledge and operations assistant built with **LangGraph, LangChain, LangSmith, ChromaDB and Gemini**. It has a FastAPI service and a browser dashboard. The included corpus is synthetic; add your own organization data only after reviewing its classification and API usage.

## What works

| Capability | Implementation |
| --- | --- |
| Knowledge assistant | PDF, DOCX, Markdown, text and image ingestion; page and section metadata; grounded answers with citations |
| IT support | Incident runbook retrieval and constrained incident reports from SQLite |
| Compliance | Policy evidence, cited reasoning and explicit uncertainty instruction |
| Data analysis | Tenant scoped, parameterized incident queries; exact aggregate counts and capped detail context |
| Workflow | Draft IT or software access request, separate approver decision, then local ticket creation |
| Graph RAG | Department relationships extracted at ingestion and added to relevant evidence |
| Multimodal | Gemini vision transcribes images and scanned PDF pages before indexing |
| Evaluation | Batch source hit, grounded response rate, latency, token use and optional cost estimate; local dashboard and optional LangSmith traces |

## Architecture

```mermaid
flowchart LR
    UI[Web dashboard] --> API[FastAPI + JWT]
    API --> G[LangGraph router]
    G --> K[Knowledge and compliance]
    G --> I[Incident analysis]
    G --> W[Approval workflow]
    K --> R[Hybrid retriever]
    R --> C[Chroma vectors]
    R --> F[SQLite FTS5]
    G --> L[Gemini via LangChain]
    API --> S[(SQLite metadata, audit, actions, incidents)]
    G -. optional traces .-> LS[LangSmith]
```

The graph routes requests to bounded capabilities. Retrieval combines Gemini embeddings in Chroma with SQLite FTS5 using reciprocal rank fusion, then reranks candidates by query term coverage and exact incident codes. Authorization is checked before evidence enters the answer prompt. An answer is returned as grounded only when the model supplies permitted source IDs and says the evidence is sufficient. The citation check prevents fabricated source IDs; it does **not** prove every sentence is true. A human review is still required for consequential decisions.

## Requirements

- Python 3.11 or 3.12 and a network connection for package installation and Gemini calls.
- A **Gemini API key** from Google AI Studio with access to the configured chat and embedding models, plus sufficient quota. Set `GEMINI_API_KEY` locally. The default chat model is `gemini-3.5-flash-lite`; choose another supported model through `GEMINI_CHAT_MODEL` if your project lacks access. Embedding default: `models/gemini-embedding-001`.
- A random **JWT signing secret** of at least 32 characters (`JWT_SECRET`). For a real deployment, use an identity provider instead of the included local token issuer.
- Optional: `LANGSMITH_API_KEY`, `LANGSMITH_TRACING=true` and `LANGSMITH_PROJECT` for tracing. Traces can contain questions and source excerpts; review data handling before enabling this with private data.
- Optional: your actual Gemini input/output USD per million token rates (`GEMINI_INPUT_USD_PER_MILLION`, `GEMINI_OUTPUT_USD_PER_MILLION`). The dashboard estimates generation cost only when rates are configured; it does not include embedding, vision or infrastructure charges.
- Persistent disk for `DATA_DIR` (SQLite and Chroma). Budget for Gemini embedding, vision and answer calls.

### Inputs needed for a real organization

1. A corpus of policies, manuals, runbooks and diagrams, with a source ID, version, owner, audience and classification for each document.
2. The tenant and role model: who may read internal versus restricted material, who can upload, and who may approve requests.
3. The Gemini API key and approved data-processing terms; a LangSmith key only if your organization permits traces.
4. Incident data source and schema. The included SQLite incident table is a working example, not a connector to your production database.
5. An ITSM destination and approval policy if tickets should reach ServiceNow, Jira or another system. The current approval creates a local ticket only.
6. Hosting, identity provider, secrets manager, retention policy, region and Gemini token rates for the target environment.

Do not paste credentials into chat or commit them to the repository. Place local values in `.env` and production values in a secrets manager.

## Quick start (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e '.[dev]'
Copy-Item .env.example .env
# Edit .env: GEMINI_API_KEY and JWT_SECRET
python -m enterprisemind.seed_demo
enterprisemind issue-token --subject admin1 --tenant demo --role admin
uvicorn enterprisemind.api:app --reload
```

Open `http://127.0.0.1:8000`, paste the issued token, and try the suggested questions. Use a second token with `--subject manager1 --tenant demo --role approver` to approve a request. The requester and approver must be different users.

Without PowerShell activation, run `.venv\Scripts\python.exe -m enterprisemind.seed_demo` and `.venv\Scripts\python.exe -m uvicorn enterprisemind.api:app --reload`.

For a container build, run `docker build -t enterprisemind-ai .` and then `docker run --env-file .env -p 8000:8000 -v "${PWD}/data:/app/data" enterprisemind-ai`. Keep the volume mounted so Chroma and SQLite survive container replacement.

To generate a secret:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Keep the secret and API key in `.env` or a secret manager. `.env` and `data/` are gitignored.

## API examples

The UI covers the common flows. The OpenAPI page is at `/docs`.

```powershell
$token = enterprisemind issue-token --subject admin1 --tenant demo --role admin
$headers = @{ Authorization = "Bearer $token" }
Invoke-RestMethod http://127.0.0.1:8000/api/dashboard -Headers $headers
Invoke-RestMethod http://127.0.0.1:8000/api/ask -Method Post -Headers $headers -ContentType 'application/json' -Body '{"question":"What changed between the 2025 and 2026 remote-work policies?"}'
```

Upload through the UI or any multipart client with fields `file`, `title`, `source`, `version`, `audience` and `classification`. Reingesting the same `(tenant, source, version)` and file is idempotent. Different bytes require a new version. Uploads are capped at 15 MB by default, PDFs at 300 pages, and documents at 400 chunks. Supported audience values: `all`, `employee`, `it`, `compliance`, `analyst`, `approver`, `admin`; classifications: `internal`, `restricted`. Restricted material is admin only.

Run `examples/evaluation.json` through `/api/evaluations/run` or the Evaluation tab after indexing the synthetic corpus. `expected_source` is a source ID; source hit rate checks whether it appears in the returned citations. The supplied sample is a starter set, not a validated benchmark.

## Security and operating model

- Every API request except the home page and health endpoint requires a signed bearer token. Tokens carry subject, tenant and role, and expire. Tenant filters apply in both Chroma and SQLite; role checks apply before answer generation.
- File uploads have extension and size allowlists. Source text is framed as untrusted data in the answer prompt. Citations are validated against retrieved evidence. Workflow actions are allowlisted and never executed directly from model text.
- SQLite incident access uses fixed parameterized SQL; the model cannot execute arbitrary SQL. Tickets remain local records and are created only after a separate approver accepts the request. No external ITSM integration is configured.
- Audit events include actor, tenant, action, target and metadata. The local rate limiter is per process and intended for development.
- The UI keeps bearer tokens in `sessionStorage`, which clears when the tab session ends. Production use should replace this with OIDC, secure session cookies, CSRF protection, a shared rate limiter, centralized audit retention and secrets management.
- Running with real company data sends extracted text and images to the Gemini API, and sends traces to LangSmith only when enabled. Obtain organizational approval and configure retention, region and redaction controls before using sensitive data.

## Evaluation and production path

Run `pytest` and `ruff check src tests`. The tests use fake embeddings and a fake model, so they verify ingestion, isolation, authorization, routing and approval without an API key. A live smoke test still needs a valid Gemini key and quota.

`requirements.windows-py312.lock` captures the dependency set tested on Windows with Python 3.12. Install it first if you want the same versions, then install the project without dependency resolution: `pip install -r requirements.windows-py312.lock` and `pip install --no-deps -e .`.

This is a **production-style reference implementation**, not a production deployment. Before serving a real enterprise, add an OIDC provider and directory-backed groups, a background ingestion queue, virus scanning, OCR quality review, incremental reindex jobs, a shared rate limiter, database migrations, encrypted backups, monitoring, and a real ITSM adapter. At scale, use a managed multi-tenant vector service or isolated tenant collections, a managed transactional database, and durable LangGraph checkpoints for conversational state. Re-embed into a new collection when changing embedding models.

## Design choices for interviews

1. **Chunking:** split by page and heading, then recursively by paragraph/sentence with overlap. This preserves source anchors and reduces arbitrary boundary cuts.
2. **Hybrid retrieval:** lexical search catches exact incident codes and policy terms; vectors catch paraphrases. Reciprocal rank fusion avoids score calibration between the two. A lightweight reranker boosts term coverage and exact incident codes while limiting context dominance by one document.
3. **Grounding:** answer generation receives a bounded evidence set; returned citation IDs must exist in that set. Unsupported requests abstain.
4. **SQL safety:** the “data analyst” is a constrained incident analyst over approved queries, preventing an LLM from generating executable SQL.
5. **Human approval:** the model can propose a request, but the API enforces a different approver and atomic decision before creating a ticket.
6. **Evaluation:** source hit, abstention, latency and production traces are separate signals. Real quality measurement requires a representative, human-labeled dataset and review of answer faithfulness.

Current Gemini model names and access can change; verify them against the [official Gemini model list](https://aistudio.google.com/docs/models) and [deprecation schedule](https://aistudio.google.com/docs/deprecations). The integration follows the [LangChain Google Gemini](https://docs.langchain.com/oss/python/integrations/providers/google), [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) and [LangSmith](https://docs.langchain.com/langsmith/observability) documentation.
