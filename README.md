# PermRAG

I built this to understand how permissions should work in a RAG system. It
indexes a small internal corpus, answers with citations, and filters by the
user's role and tenant inside the database query before ranking. If the evidence
is not available to that user, it refuses instead of guessing.

It is a personal project and a demo, not production software.

## What it does

- Indexes Markdown with a per-document ACL, using local embeddings and
  PostgreSQL + pgvector.
- Retrieves with vector search, Postgres full-text search, and an exact-ID pass,
  fused with RRF.
- Applies `tenant_id` and `acl_roles` in SQL before ranking and `LIMIT`.
- Lets the model call `search_docs` up to four times, then answers from the
  collected evidence with `[file.md]` citations.
- Ships with 54 tests, a 30-case evaluation suite, a CLI, and FastAPI `/chat`.

## Stack

Python 3.12, PostgreSQL 16 + pgvector, FastAPI, LangChain, DeepSeek, a local
BGE-small ONNX embedder, Docker Compose.

## Quick start

```powershell
Copy-Item .env.example .env
# Add DEEPSEEK_API_KEY to .env.

docker compose up --build
```

The API is at `http://localhost:8000`; the container ingests the corpus on
startup.

```powershell
$token = docker compose exec -T api permrag token --role hr --sub alice
$body = '{"message":"How long is parental leave?"}'

Invoke-RestMethod -Uri http://localhost:8000/chat -Method Post `
  -Headers @{ Authorization = "Bearer $token" } `
  -ContentType "application/json" -Body $body
```

No DeepSeek key? Use the offline stub:

```powershell
$token = docker compose exec -T api permrag token --role hr --sub alice
docker compose exec -T api permrag ask "How long is parental leave?" --token $token --provider stub
```

## Run locally

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

Copy-Item .env.example .env
# Add DEEPSEEK_API_KEY.
# Set PERMRAG_DB_MODE=external and:
# PERMRAG_DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:55432/permrag

docker compose up -d db
permrag fetch-model
permrag ingest
```

On macOS/Linux use `source .venv/bin/activate`. If you do not want Docker at
all, install `.[dev,embedded]` and run `permrag db start`.

## The permission boundary

Roles are `public`, `engineering`, and `hr`; every employee also gets `public`.
The token decides the roles, not the request body.

```powershell
$hr  = docker compose exec -T api permrag token --role hr --sub alice
$eng = docker compose exec -T api permrag token --role engineering --sub bob
```

The same parental-leave question returns the policy with `$hr`, and the fallback
with `$eng`:

> I couldn't find that in the documents you have access to.

The SQL predicate runs before ranking:

```sql
WHERE d.tenant_id = $1
  AND c.acl_roles && $2::text[]
ORDER BY c.embedding <=> $3
LIMIT $4
```

## How it works

**Ingest.** Front matter has `title`, `department`, `acl`, and `owner`. Chunks
are 500-token windows with 75-token overlap and heading paths. Re-ingest skips
unchanged files, replaces changed ones in one transaction, and retires deleted
files.

**Retrieve.** Vector search catches paraphrases, full-text search catches exact
words, and an identifier pass catches codes such as `E_DB_TIMEOUT`. The ranked
lists are combined with Reciprocal Rank Fusion, not by adding scores.

**Authorize.** `documents.acl_roles` is the source of truth; each chunk carries a
snapshot. Roles and tenant come from a verified JWT or API key. No-access and
not-found return the same sentence, so the assistant does not reveal whether a
document exists.

**Answer.** `search_docs(query, doc_type)` has no role or tenant argument; the
principal is bound when the tool is created. After at most four calls, the model
synthesizes from the evidence. Every citation is checked against the retrieved
chunks.

## Evaluation

`eval/cases.yaml` has 30 cases: multi-hop, ACL boundary, unanswerable, exact
codes, and citations. Forbidden file/term hits count as ACL violations.

| Metric | One live `deepseek-chat` run |
|---|---|
| Cases | 30/30 |
| ACL violations | 0 |
| Retrieval / citation recall | 100% / 100% |
| Avg / p95 latency | 2.0 s / 2.7 s |

```powershell
permrag eval --fail-under 0.8
```

The checked-in summary is [eval/reports/latest.md](eval/reports/latest.md). It is
a regression signal for this corpus, not a general benchmark.

## Layout

```
src/permrag/   auth, db, ingest, rag, agent, llm, api
tests/         54 unit and integration tests
data/          18 demo documents
eval/          30 cases and the latest summary
```

## Limitations

- Demo auth: the JWT secret is a development default and API keys are mocked.
- ACL changes require re-running `ingest`; chunks carry an ACL snapshot.
- Evaluation is reference-based and small; it does not measure claim-level
  faithfulness.
- No rate limiting, Postgres RLS, or real identity provider.
- Docker Compose is included; build the image once before relying on it.

## License

MIT. See [LICENSE](LICENSE).
