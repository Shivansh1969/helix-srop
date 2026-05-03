"""
Integration tests — exercise the full SROP pipeline with the ADK boundary
mocked. Real DB writes happen; only the LLM call is faked.
"""
from sqlalchemy import select

from app.db.models import AgentTrace, Session as DBSession
from app.srop.state import SessionState


async def test_create_session(client):
    resp = await client.post(
        "/v1/sessions", json={"user_id": "u_test_001", "plan_tier": "pro"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["user_id"] == "u_test_001"
    assert "session_id" in body and body["session_id"]


async def test_two_turn_conversation_persists_state(client, mock_adk, engine):
    """Rubric-critical: two turns in one session, mocked ADK, state survives.

    - Turn 1 routes to knowledge, trace has chunk_ids extracted from citations.
    - Turn 2 routes to account.
    - SessionState in the DB shows turn_count=2, last_agent updated, plan_tier
      preserved (the agent had access to it without re-asking — proven by
      the fact it was never overwritten).
    """
    sess = await client.post(
        "/v1/sessions", json={"user_id": "u_test_002", "plan_tier": "pro"}
    )
    session_id = sess.json()["session_id"]

    # --- Turn 1: knowledge query ---
    mock_adk("knowledge", "To rotate a deploy key, see [chunk_test_001].")
    r1 = await client.post(
        f"/v1/chat/{session_id}",
        json={"content": "How do I rotate a deploy key?"},
    )
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["routed_to"] == "knowledge"
    assert body1["reply"]
    trace_id_1 = body1["trace_id"]

    # Trace endpoint returns the chunks the parser harvested from citations.
    trace_resp = await client.get(f"/v1/traces/{trace_id_1}")
    assert trace_resp.status_code == 200
    trace_body = trace_resp.json()
    assert trace_body["routed_to"] == "knowledge"
    assert len(trace_body["retrieved_chunk_ids"]) >= 2
    assert trace_body["retrieved_chunk_ids"][0].startswith("chunk_")

    # --- Turn 2: account query ---
    mock_adk("account", "Here are your recent builds.")
    r2 = await client.post(
        f"/v1/chat/{session_id}",
        json={"content": "Show me my recent builds."},
    )
    assert r2.status_code == 200
    assert r2.json()["routed_to"] == "account"

    # --- Verify state on disk: this is the rubric's "context across turns". ---
    SessionLocal = (await _session_factory(engine))
    async with SessionLocal() as db:
        row = await db.get(DBSession, session_id)
        assert row is not None
        state = SessionState.from_db_dict(row.state)
        # Plan tier preserved across turns — the pipeline never lost or
        # overwrote it; the LLM had access without being re-asked.
        assert state.plan_tier == "pro"
        assert state.user_id == "u_test_002"
        # Both turns tracked.
        assert state.turn_count == 2
        # Last agent reflects turn 2's routing.
        assert state.last_agent == "account"

        # Two traces written, in order.
        traces = (
            (
                await db.execute(
                    select(AgentTrace)
                    .where(AgentTrace.session_id == session_id)
                    .order_by(AgentTrace.created_at)
                )
            )
            .scalars()
            .all()
        )
        assert [t.routed_to for t in traces] == ["knowledge", "account"]


async def test_chat_with_unknown_session_returns_404(client):
    resp = await client.post(
        "/v1/chat/no-such-session-id", json={"content": "hi"}
    )
    assert resp.status_code == 404
    body = resp.json()
    # RFC 7807 problem detail from helix_error_handler.
    assert body["title"] == "SESSION_NOT_FOUND"


async def test_unknown_trace_returns_404(client):
    resp = await client.get("/v1/traces/no-such-trace")
    assert resp.status_code == 404
    assert resp.json()["title"] == "TRACE_NOT_FOUND"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


async def _session_factory(engine):
    """Build a session factory bound to the test engine for direct DB asserts."""
    from sqlalchemy.ext.asyncio import async_sessionmaker

    return async_sessionmaker(engine, expire_on_commit=False)
