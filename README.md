# Helix SROP — Shivansh Bhargav

A stateful AI Support Concierge for Helix. Routes user turns to a knowledge
specialist (RAG over markdown docs) or an account specialist (mock data tools)
via Google ADK's nested `AgentTool` pattern, persists conversation state to
SQLite so it survives process restarts, and writes a structured trace per turn
that's queryable through a debug endpoint.

**Repo:** https://github.com/Shivansh1969/helix-srop

---

## Setup

```bash
git clone https://github.com/Shivansh1969/helix-srop.git
cd helix-srop
uv sync

# Configure your Gemini API key
cp .env.example .env
# Edit .env, set GOOGLE_API_KEY=AIza... (free tier is fine)

# Ingest the docs corpus into Chroma (one-time, ~30 seconds on CPU)
uv run python -m app.rag.ingest --path docs/

# Start the server
uv run uvicorn app.main:app --reload
```

Server runs on `http://127.0.0.1:8000`. Auto-generated API docs at
`http://127.0.0.1:8000/docs`.

### Quick smoke test

```bash
# 1. Create a session
curl -X POST http://127.0.0.1:8000/v1/sessions \
  -H "Content-Type: application/json" \
  -d '{"user_id": "u_demo", "plan_tier": "pro"}'
# → {"session_id": "<uuid>", "user_id": "u_demo"}

# 2. Send a knowledge query
curl -X POST http://127.0.0.1:8000/v1/chat/<session_id> \
  -H "Content-Type: application/json" \
  -d '{"content": "How do I rotate a deploy key?"}'
# → {"reply": "...", "routed_to": "knowledge", "trace_id": "<uuid>"}

# 3. Inspect the trace
curl http://127.0.0.1:8000/v1/traces/<trace_id>
# → full structured trace: routed_to, tool_calls, retrieved_chunk_ids, latency_ms
```

### Running tests

```bash
uv run pytest -q
```

Tests do not call the real Gemini API — the LLM is mocked at the ADK boundary
(see `tests/conftest.py`). The retriever test hits the local Chroma collection
and skips cleanly if `ingest.py` hasn't been run.

---

## Architecture

```
                    POST /v1/chat/{session_id}
                              │
                              ▼
                ┌─────────────────────────────────────┐
                │    SROP Pipeline                    │
                │  1. Load Session.state ──           │
                │     JSON column on sessions table   │
                │  2. Build root agent (per-turn,     │
                │     state injected)                 │
                │  3. Run via InMemoryRunner          │
                │     (timeout = LLM_TIMEOUT_SECONDS) │
                │  4. Walk events → routed_to,        │
                │     tool_calls, chunk_ids, text     │
                │  5. Persist Message×2 + AgentTrace  │
                │     + state, atomically             │
                │  6. Return PipelineResult           │
                └──────────────┬──────────────────────┘
                               │ ADK AgentTool dispatch
                  ┌────────────┴────────────┐
                  ▼                         ▼
       ┌────────────────────┐   ┌─────────────────────┐
       │  knowledge_agent   │   │   account_agent     │
       │  tool: search_docs │   │  tools:             │
       │  → Chroma + MiniLM │   │   get_recent_builds │
       │                    │   │   get_account_status│
       └─────────┬──────────┘   └──────────┬──────────┘
                 │                         │
                 ▼                         ▼
         ChromaDB (cosine)             Mock data
         100 chunks across             (would be DB / API
         11 docs                        in production)
```

### Components

- **API layer** (`app/api/`) — three FastAPI routers (`/v1/sessions`,
  `/v1/chat/{id}`, `/v1/traces/{id}`), Pydantic v2 request/response models,
  RFC 7807 error responses via a registered exception handler.
- **Pipeline** (`app/srop/pipeline.py`) — the orchestration spine. Loads state,
  invokes ADK, parses event stream, persists everything atomically.
- **Agents** (`app/agents/`) — root orchestrator nests two specialist agents
  via `AgentTool`. The LLM picks the route via tool selection.
- **RAG** (`app/rag/`) — heading-aware Markdown chunker, sentence-transformers
  embedder, Chroma persistent collection. Stable chunk IDs derived from
  content hashes — re-ingestion is idempotent.
- **DB** (`app/db/`) — SQLAlchemy 2.x async, three tables: `sessions`,
  `messages`, `agent_traces`. Session state lives in a JSON column.

---

## Design Decisions

### 1. State persistence: serialize-on-write to a JSON column

**The constraint:** state must survive a process restart. In-memory caches
fail this requirement. The assignment's three patterns boil down to
"DB-backed, ADK-callback-backed, or hybrid." I chose DB-backed.

**The implementation:** `SessionState` (a Pydantic model with `user_id`,
`plan_tier`, `last_agent`, `turn_count`) lives in the `sessions.state` JSON
column. Every pipeline turn:

1. Loads the row from DB, deserializes the JSON via `SessionState.from_db_dict`
2. Injects the state into the root agent's instruction at construction time
   (see `build_root_agent(state)` in `orchestrator.py`)
3. After the turn, mutates `turn_count` and `last_agent`, serializes back to
   the JSON column, commits with the rest of the turn's writes

There is no in-memory state cache anywhere in the pipeline. State only exists
two places: in the JSON column on disk, and transiently in the
`SessionState` object during a single turn's execution.

**Why this pattern over the ADK callback approach:** ADK's
`Session.state` mechanism would require careful coordination between ADK's
session lifecycle and our own DB writes. Storing canonical state in our DB
and re-injecting it per-turn keeps the source of truth in one place — the
`sessions.state` JSON column. The ADK runner gets a fresh agent every turn,
which means we never have to worry about ADK session state going stale or
conflicting with what's on disk.

**The tradeoff:** building a fresh root agent each turn means re-injecting
the system prompt for every request, which is slightly more verbose than
keeping a long-lived agent. In return we get strict serialization semantics
and trivially-correct restart behavior. For a turn rate measured in
seconds-per-request (LLM-bound), the construction overhead is invisible.

### 2. Routing via `AgentTool`, citation parsing for trace

**Routing is via ADK tool selection, not string parsing.** The root LLM
chooses between `knowledge_agent` and `account_agent` by issuing a function
call; the pipeline reads `function_call.name` directly off the event stream
and maps it (`knowledge_agent → "knowledge"`, `account_agent → "account"`,
no call → `"smalltalk"`). This is the rubric-required pattern.

**However**, ADK's `AgentTool` pattern nests the sub-agent's execution as a
self-contained sub-invocation. Events from `search_docs` (the tool the
knowledge agent calls internally) do not bubble up to the parent runner's
event stream — only the sub-agent's final response does, packaged as a
single `function_response` event.

This creates a problem for trace bookkeeping: chunk IDs returned from
`search_docs` reach the pipeline only as `[chunk_xxx]` citations embedded in
the sub-agent's response text. To populate the `retrieved_chunk_ids` field
of the trace, the pipeline parses these citations with a regex.

**Important distinction:** *routing* is via tool selection (rubric-clean).
*Trace bookkeeping* uses a regex on a deterministic citation format that the
sub-agent is explicitly instructed to emit. The two are independent — the
routing decision is made and recorded long before any text is parsed.

I considered alternatives (custom ADK callbacks to hook sub-agent events,
LiteLlm wrapper to intercept), but the simpler path is to lean on the fact
that the knowledge agent's system prompt already enforces citations for the
user-facing answer. Reusing that contract for the trace adds zero LLM
overhead and zero extra prompts.

### 3. Chunking: heading-aware, stable IDs

The Helix docs are well-structured Markdown with consistent `## Section`
hierarchy. Naive fixed-size chunking would split sentences across chunk
boundaries; sentence-aware chunking would lose the section context that
matters for retrieval ("rotation procedure" means something different in
"Deploy Keys" vs "API Authentication").

**Strategy:** chunk on heading boundaries first, then split oversized
sections into roughly 800-character pieces with overlap to preserve context.
Each chunk carries metadata (`product_area`, `source_file`, `section_title`)
extracted from frontmatter and headings.

**Stable IDs:** chunk IDs are derived from a SHA hash of `(source_file,
section_title, chunk_index)`. Re-running `ingest.py` against the same docs
produces identical IDs — Chroma's upsert semantics make re-ingestion a no-op.
This matters for deployment: we can re-run ingest in CI without
double-counting or stale data.

### 4. Vector store: Chroma + sentence-transformers MiniLM

Chroma is the right tool for an assignment-scale corpus (100 chunks): it
runs in-process, persists to disk, supports metadata filters out of the box,
and has zero deployment overhead. For production, swapping to a managed
vector store (Pinecone, Qdrant Cloud, pgvector if Postgres is already in
play) is a matter of changing `app/rag/store.py`.

**Embedder:** `sentence-transformers/all-MiniLM-L6-v2` was chosen for being
free, local, fast on CPU (no GPU required), and good enough for 384-dim
similarity over short technical documentation. The cost: it's smaller than
Gemini's embedding API (which would give marginally better recall) but
shipping it without an external API call simplifies setup and keeps the RAG
pipeline reproducible without network access.

The embedder load is wrapped in `asyncio.to_thread` so the synchronous
`encode()` call doesn't block the FastAPI event loop. Same for the Chroma
query — the `where` filter and `query` calls are CPU-bound and run on a
thread.

### 5. Plan tier as a property of the user, not the session

When `POST /v1/sessions` is called for an existing user with a different
`plan_tier` than they had stored, the pipeline keeps the stored tier. Plan
tier represents a user's subscription state, not something a session-create
request should be able to flip. The User row is the source of truth; new
sessions for an existing user inherit it.

This avoids accidental downgrades from misconfigured client code, and aligns
with how plan tier would be stored in a real billing system.

### 6. Pipeline-owned transactions

The pipeline commits the full set of writes for a turn (user message,
assistant message, trace, updated session state) in one transaction. The
route handler doesn't commit. Reasoning: the pipeline is the unit of work
for one turn — bleeding the commit across layers would couple the route to
persistence shape, and we'd lose the all-or-nothing semantics on partial
failures.

If anything in the flush fails, we roll back and re-raise. The user retries.
Half-baked rows never enter the DB.

---

## Trace shape

The `agent_traces` table holds one row per turn, queryable via
`GET /v1/traces/{trace_id}`. A typical trace looks like:

```json
{
  "trace_id": "f356a0b0-...",
  "session_id": "970df772-...",
  "routed_to": "knowledge",
  "tool_calls": [
    {
      "tool_name": "knowledge_agent",
      "args": {"request": "How do I rotate a deploy key?"},
      "result": {"result": "To rotate a deploy key... [chunk_f737e3...]..."}
    }
  ],
  "retrieved_chunk_ids": ["chunk_f737e3f55af36260", "chunk_068cdb7d973d7280"],
  "latency_ms": 17283
}
```

The trace was designed to be the first thing a developer reaches for when
debugging a misbehaving agent. From `routed_to` you know which specialist
ran. From `tool_calls` you see exactly what was asked and what came back.
From `retrieved_chunk_ids` you can immediately go check whether retrieval
was the failure mode. From `latency_ms` you spot pathological slowdowns.

---

## Async + error handling

- All route handlers are `async def`. CPU-bound work (embedding, Chroma
  queries) is wrapped in `asyncio.to_thread`. No sync I/O on the event loop.
- Every LLM call is wrapped in `asyncio.wait_for` with a timeout from
  `settings.llm_timeout_seconds` (default 30s). On timeout the pipeline
  raises `UpstreamTimeoutError`, which the registered exception handler
  maps to HTTP 504 with an RFC 7807 problem detail.
- `SessionNotFoundError` and `TraceNotFoundError` map to 404 the same way.
- No bare `except:`, no swallowed exceptions. The single `try/except` in the
  pipeline (around the DB commit) re-raises after rolling back, so failures
  never go silent.

---

## Tests

```bash
uv run pytest -q
# 6 passed
```

Two test files cover the rubric requirements:

- **`tests/test_api.py`** — integration tests against the live FastAPI app
  with the LLM mocked at the ADK boundary. The mock replaces
  `_run_agent` (the only function that talks to real Gemini), so the
  pipeline executes for real: state load/save round-trips, message and
  trace writes, event parsing, citation extraction. The two-turn test
  asserts state persistence by reading back the `Session.state` JSON
  column directly and checking `turn_count == 2`, `last_agent == "account"`,
  and that `plan_tier == "pro"` was preserved across both turns.

- **`tests/test_retriever.py`** — unit tests for `search_docs` against the
  real Chroma collection. Asserts non-empty chunk IDs, scores in `[0, 1]`,
  and that the top hit for a known-good query contains relevant terms. The
  tests skip cleanly if Chroma is empty, so a fresh clone before
  `ingest.py` doesn't false-fail.

The mock-at-ADK-boundary choice was deliberate. Mocking `pipeline.run` itself
would skip everything I wrote; mocking the HTTP layer would skip routing
correctness. Mocking `_run_agent` exercises the maximum surface area without
needing the real LLM.

---

## Known Limitations

These are real limitations, not fake-modesty ones — places where I'm aware
the implementation is good-enough rather than great:

- **No idempotency on `/v1/chat`.** A retried request will run the pipeline
  twice and create two traces. This is Extension E1 territory; not done.
- **AgentTool nesting hides sub-tool calls from the trace.** The trace
  records that `knowledge_agent` was dispatched but cannot show the
  `search_docs` invocation directly — only the chunk IDs that surface
  through citations. A custom ADK callback could surface sub-events; I
  judged that out of scope.
- **No streaming.** `/v1/chat` returns once the full reply is ready. For a
  CLI/web UI the latency hit is noticeable; SSE would help (Extension E3).
- **Mock account data.** `get_recent_builds` and `get_account_status`
  return canned values. The wiring is real — swapping in a DB query is
  trivial — but the data isn't.
- **Free-tier rate limits dominate development.** Gemini 2.5 Flash on the
  free tier is 5 RPM / 250 RPD. Each user turn fans out to 3-4 LLM calls
  (root → dispatch → sub-agent → root summarizes), which means ~1 turn per
  ~15 seconds during testing. Production would use a paid tier or a
  different model.
- **No PII redaction in trace logs.** Tool args and results are stored
  verbatim. For a real product this is a privacy concern (Extension E5).
- **No reranking.** Top-k from Chroma goes straight to the agent. An
  LLM-as-judge reranker would improve the precision of cited chunks
  (Extension E4).

---

## What I'd Do With More Time

Roughly in priority order:

1. **Idempotency** (E1). The 6 points are easy and the feature is genuinely
   important for any production API. An `Idempotency-Key` header maps to a
   row in a new `idempotent_responses` table; replays return the cached
   response without rerunning the pipeline.
2. **Better trace coverage** through a custom ADK before-tool callback.
   Surface `search_docs` as a first-class tool call in the trace, rather
   than parsing it out of citations. This would also let us record the raw
   chunk content, not just IDs.
3. **Reranking** (E4). For a corpus this small the gains are modest, but
   the rubric values it and the implementation is clean — top-10 from
   Chroma, then a single LLM call to rerank to top-3.
4. **Streaming** (E3) so the UI feels responsive. ADK's runner is
   already async-iterable; the work is on the FastAPI side, plumbing SSE
   through to the client.
5. **A real eval harness** (E7). Curate ~20 test queries covering both
   sub-agents and edge cases, run nightly, alert on routing accuracy
   regressions. Without this, prompt or model changes risk silent quality
   degradation.

---

## Time Spent

| Phase | Time |
|-------|------|
| Setup, scaffold review, env config | 30 min |
| RAG ingest, chunker, search_docs tool | 60 min |
| ADK agents — orchestrator + 2 sub-agents | 90 min |
| Pipeline (`pipeline.py`) + state persistence | 90 min |
| Routes + main.py wiring | 30 min |
| Tests + README | 60 min |
| **Total** | **~6 hours** |

The 6-hour figure is honest. The 3-4 hour estimate in the assignment is
optimistic for a first ADK project — the AgentTool/sub-agent event-stream
behavior took ~30 minutes to debug after the first probe revealed that
chunk IDs weren't surfacing through structured fields. The fix was small
(a regex-based extractor with a fallback) but understanding *why* it was
needed required reading ADK's runner internals.

---

## Extensions Completed

None. All extensions left out due to time. The core 70 points (Sections 3.1
through 3.8 of the assignment) are implemented and tested.
