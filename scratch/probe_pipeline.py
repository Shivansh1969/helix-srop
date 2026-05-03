"""
Probe Block 7's pipeline end-to-end with a state-persistence check.

Strategy:
  1. Init DB, create user + session row directly (Block 8 routes don't exist).
  2. Turn 1: knowledge query → assert routed_to=knowledge, chunks retrieved.
  3. Drop the DB session entirely. Reopen fresh. This simulates a server
     restart: same SQLite file, brand-new SQLAlchemy session, no carry-over.
     Reload state from disk and assert turn_count=1, last_agent="knowledge".
  4. Turn 2: account query — pipeline must load persisted state to know who
     the user is. Assert routed_to=account, turn_count=2.
  5. Dump messages + traces for eyeballing.

Costs ~6-8 Gemini calls. Run ONCE.
"""
import asyncio
import os
import time
from pathlib import Path

# Load .env into os.environ — same pattern as probe_routing.py.
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

from sqlalchemy import select  # noqa: E402

from app.db.models import AgentTrace, Message, Session, User  # noqa: E402
from app.db.session import AsyncSessionLocal, init_db  # noqa: E402
from app.srop import pipeline  # noqa: E402
from app.srop.state import SessionState  # noqa: E402

SESSION_ID = f"probe_pipeline_{int(time.time())}"
USER_ID = "u_probe"


async def setup() -> None:
    """Init schema, create User + Session rows directly."""
    await init_db()
    async with AsyncSessionLocal() as db:
        if await db.get(User, USER_ID) is None:
            db.add(User(user_id=USER_ID, plan_tier="pro"))
        initial_state = SessionState(user_id=USER_ID, plan_tier="pro")
        db.add(
            Session(
                session_id=SESSION_ID,
                user_id=USER_ID,
                state=initial_state.to_db_dict(),
            )
        )
        await db.commit()
    print(f"[setup] session={SESSION_ID} user={USER_ID} plan=pro")


async def run_turn(label: str, message: str) -> pipeline.PipelineResult:
    print(f"\n--- {label}: {message!r} ---")
    async with AsyncSessionLocal() as db:
        result = await pipeline.run(SESSION_ID, message, db)
    print(f"  routed_to: {result.routed_to}")
    print(f"  trace_id:  {result.trace_id}")
    snippet = result.content[:200].replace("\n", " ")
    print(f"  reply:     {snippet}{'...' if len(result.content) > 200 else ''}")
    return result


async def assert_state_on_disk(expected_turn: int, expected_last_agent: str) -> None:
    """Open a fresh DB session and verify state was persisted."""
    async with AsyncSessionLocal() as db:
        row = await db.get(Session, SESSION_ID)
        assert row is not None, "Session row vanished from DB"
        state = SessionState.from_db_dict(row.state)
        assert state.turn_count == expected_turn, (
            f"turn_count: expected {expected_turn}, got {state.turn_count}"
        )
        assert state.last_agent == expected_last_agent, (
            f"last_agent: expected {expected_last_agent}, got {state.last_agent}"
        )
        assert state.user_id == USER_ID and state.plan_tier == "pro", (
            f"user_id/plan_tier drifted: {state}"
        )
        print(
            f"  state on disk: turn_count={state.turn_count} "
            f"last_agent={state.last_agent} plan_tier={state.plan_tier}"
        )


async def assert_trace_has_chunks(trace_id: str) -> None:
    async with AsyncSessionLocal() as db:
        trace = await db.get(AgentTrace, trace_id)
        assert trace is not None, f"trace {trace_id} not written"
        assert len(trace.retrieved_chunk_ids) > 0, (
            f"knowledge turn produced 0 chunk_ids — parsing or RAG failed. "
            f"tool_calls={trace.tool_calls}"
        )
        print(
            f"  trace has {len(trace.retrieved_chunk_ids)} chunks, "
            f"{len(trace.tool_calls)} tool calls, latency={trace.latency_ms}ms"
        )


async def dump_db() -> None:
    """Show what got written for manual inspection."""
    async with AsyncSessionLocal() as db:
        msgs = (
            (
                await db.execute(
                    select(Message)
                    .where(Message.session_id == SESSION_ID)
                    .order_by(Message.created_at)
                )
            )
            .scalars()
            .all()
        )
        traces = (
            (
                await db.execute(
                    select(AgentTrace)
                    .where(AgentTrace.session_id == SESSION_ID)
                    .order_by(AgentTrace.created_at)
                )
            )
            .scalars()
            .all()
        )
        print(f"\n[db dump] {len(msgs)} messages, {len(traces)} traces")
        for t in traces:
            tool_names = [tc.get("tool_name") for tc in t.tool_calls]
            print(
                f"  trace {t.trace_id[:8]}: routed_to={t.routed_to} "
                f"tools={tool_names} chunks={len(t.retrieved_chunk_ids)} "
                f"latency={t.latency_ms}ms"
            )


async def main() -> None:
    await setup()

    # Turn 1: knowledge.
    r1 = await run_turn("Turn 1 (knowledge)", "How do I rotate a deploy key?")
    assert r1.routed_to == "knowledge", (
        f"Turn 1 expected routed_to=knowledge, got {r1.routed_to}"
    )
    assert r1.content, "Turn 1 produced empty assistant content"
    await assert_trace_has_chunks(r1.trace_id)

    # Simulate server restart by reopening DB and reloading state from disk.
    print("\n[restart] simulating server restart — reopening DB...")
    await assert_state_on_disk(expected_turn=1, expected_last_agent="knowledge")

    # Free-tier Gemini allows 5 RPM. Turn 1 fires ~3-4 calls, so we sleep
    # past the 60s window before Turn 2. Skip with PROBE_FAST=1 if you've
    # got headroom (e.g. paid tier or partial reruns).
    if not os.environ.get("PROBE_FAST"):
        wait = 65
        print(f"\n[rate-limit] waiting {wait}s for RPM window to clear...")
        await asyncio.sleep(wait)

    # Turn 2: account. Pipeline must load persisted state to operate.
    r2 = await run_turn("Turn 2 (account)", "Show me my recent builds.")
    assert r2.routed_to == "account", (
        f"Turn 2 expected routed_to=account, got {r2.routed_to}"
    )
    assert r2.content, "Turn 2 produced empty assistant content"
    await assert_state_on_disk(expected_turn=2, expected_last_agent="account")

    await dump_db()
    print("\n✓ All assertions passed. Block 7 is green.")


if __name__ == "__main__":
    asyncio.run(main())