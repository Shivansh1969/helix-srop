"""
SROP pipeline — orchestrates one turn of the support concierge.

Loads session state, runs the ADK root agent, extracts routing + tool calls
from the event stream, and persists messages + trace + updated state in one
transaction. State survives process restarts because everything that matters
lives in the `sessions.state` JSON column.
"""
from __future__ import annotations

import asyncio
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any

from google.adk.runners import InMemoryRunner
from google.genai import types
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.orchestrator import build_root_agent
from app.api.errors import SessionNotFoundError, UpstreamTimeoutError
from app.db.models import AgentTrace, Message, Session
from app.settings import settings
from app.srop.state import SessionState

# ADK agent name → DB routed_to value. The names on the left are what we'll
# see in `function_call.name` events when the root LLM dispatches a sub-agent
# via AgentTool. Anything else (or nothing) → "smalltalk".
_AGENT_NAME_TO_ROUTED: dict[str, str] = {
    "knowledge_agent": "knowledge",
    "account_agent": "account",
}

# Citation pattern emitted by the knowledge agent (e.g. [chunk_f737e3f55af36260]).
# AgentTool nests sub-agent events outside the parent stream, so structured
# search_docs results don't bubble up — chunk IDs reach us as text citations
# in the sub-agent's response and in the final assistant message.
_CHUNK_ID_RE = re.compile(r"chunk_[A-Za-z0-9_-]+")


@dataclass
class PipelineResult:
    content: str
    routed_to: str
    trace_id: str


# --------------------------------------------------------------------------- #
# Event parsing helpers
# --------------------------------------------------------------------------- #


def _extract_chunk_ids(obj: Any) -> list[str]:
    """Recursively harvest chunk IDs from any nested structure.

    Catches three sources:
      - Structured `chunk_id` keys (in case ADK ever surfaces them).
      - String values matching the citation pattern, anywhere in the tree.
      - Bare strings passed in directly (e.g. final assistant text).
    """
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "chunk_id" and isinstance(v, str):
                found.append(v)
            else:
                found.extend(_extract_chunk_ids(v))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_extract_chunk_ids(item))
    elif isinstance(obj, str):
        found.extend(_CHUNK_ID_RE.findall(obj))
    return found


@dataclass
class _ParsedEvents:
    final_text: str
    routed_to: str
    tool_calls: list[dict[str, Any]]
    chunk_ids: list[str]


def _parse_events(events: list) -> _ParsedEvents:
    """Walk the ADK event stream and pull out everything we need for the trace.

    - routed_to: first AgentTool dispatch wins; "smalltalk" if none.
    - tool_calls: every function_call paired with its function_response.
    - chunk_ids: harvested from any search_docs response.
    - final_text: concatenated text from final-response events.
    """
    routed_to = "smalltalk"
    routed_locked = False
    tool_calls: list[dict[str, Any]] = []
    chunk_ids: list[str] = []
    final_text_parts: list[str] = []

    # call_id → {tool_name, args, result=None}; drained when response arrives.
    pending: dict[str, dict[str, Any]] = {}

    for event in events:
        content = getattr(event, "content", None)
        if content is None:
            continue
        parts = getattr(content, "parts", None) or []

        for part in parts:
            fc = getattr(part, "function_call", None)
            if fc is not None:
                name = getattr(fc, "name", "") or ""
                args = dict(getattr(fc, "args", {}) or {})
                call_id = getattr(fc, "id", None) or f"{name}:{len(pending)}"
                pending[call_id] = {"tool_name": name, "args": args, "result": None}

                if not routed_locked and name in _AGENT_NAME_TO_ROUTED:
                    routed_to = _AGENT_NAME_TO_ROUTED[name]
                    routed_locked = True
                continue

            fr = getattr(part, "function_response", None)
            if fr is not None:
                name = getattr(fr, "name", "") or ""
                response = getattr(fr, "response", None) or {}
                call_id = getattr(fr, "id", None)

                matched: dict[str, Any] | None = None
                if call_id and call_id in pending:
                    matched = pending.pop(call_id)
                else:
                    # Fallback: oldest pending call with matching name.
                    for pid, pc in list(pending.items()):
                        if pc["tool_name"] == name:
                            matched = pending.pop(pid)
                            break
                if matched is None:
                    matched = {"tool_name": name, "args": {}, "result": None}

                matched["result"] = response
                tool_calls.append(matched)

                # Sub-agent events don't bubble through AgentTool dispatch, so
                # chunk citations arrive embedded in the response text. Harvest
                # from every function_response, not just search_docs.
                chunk_ids.extend(_extract_chunk_ids(response))
                continue

            text = getattr(part, "text", None)
            is_final = getattr(event, "is_final_response", lambda: False)
            if text and is_final():
                final_text_parts.append(text)

    # Any function_call we never saw a response for — still record it.
    tool_calls.extend(pending.values())

    final_text = "".join(final_text_parts).strip()
    # Final assistant text may include citations (root often quotes the
    # sub-agent's answer back). Harvest there too, then dedupe in order.
    chunk_ids.extend(_extract_chunk_ids(final_text))
    chunk_ids = list(dict.fromkeys(chunk_ids))

    return _ParsedEvents(
        final_text=final_text,
        routed_to=routed_to,
        tool_calls=tool_calls,
        chunk_ids=chunk_ids,
    )


# --------------------------------------------------------------------------- #
# ADK runner
# --------------------------------------------------------------------------- #


async def _run_agent(state: SessionState, user_message: str) -> tuple[list, int]:
    """Run the root agent for one turn under a timeout. Returns (events, latency_ms)."""
    root_agent = build_root_agent(state)
    runner = InMemoryRunner(agent=root_agent)

    adk_session = await runner.session_service.create_session(
        app_name=runner.app_name,
        user_id=state.user_id,
    )
    new_message = types.Content(
        role="user",
        parts=[types.Part(text=user_message)],
    )
    events: list = []

    async def _consume() -> None:
        async for event in runner.run_async(
            user_id=state.user_id,
            session_id=adk_session.id,
            new_message=new_message,
        ):
            events.append(event)

    started = time.perf_counter()
    try:
        await asyncio.wait_for(_consume(), timeout=settings.llm_timeout_seconds)
    except asyncio.TimeoutError as e:
        raise UpstreamTimeoutError(
            f"LLM did not respond within {settings.llm_timeout_seconds}s"
        ) from e
    latency_ms = int((time.perf_counter() - started) * 1000)
    return events, latency_ms


# --------------------------------------------------------------------------- #
# Public entrypoint
# --------------------------------------------------------------------------- #


async def run(
    session_id: str,
    user_message: str,
    db: AsyncSession,
) -> PipelineResult:
    """Execute one turn end-to-end: load → run → parse → persist → return."""
    trace_id = str(uuid.uuid4())

    # Phase 1: load session, hydrate state from JSON column.
    session_row = await db.get(Session, session_id)
    if session_row is None:
        raise SessionNotFoundError(f"session {session_id} does not exist")
    state = SessionState.from_db_dict(session_row.state or {})

    # Phases 2-3: build the root, run it under a timeout, collect events.
    events, latency_ms = await _run_agent(state, user_message)

    # Phase 4: parse routing decision, tool calls, chunk ids, final text.
    parsed = _parse_events(events)

    # Phase 5: mutate state with what we learned this turn.
    state.turn_count += 1
    state.last_agent = parsed.routed_to  # type: ignore[assignment]

    # Phase 6: persist messages + trace + state, atomically.
    user_msg = Message(
        message_id=str(uuid.uuid4()),
        session_id=session_id,
        role="user",
        content=user_message,
        trace_id=trace_id,
    )
    assistant_msg = Message(
        message_id=str(uuid.uuid4()),
        session_id=session_id,
        role="assistant",
        content=parsed.final_text,
        trace_id=trace_id,
    )
    trace_row = AgentTrace(
        trace_id=trace_id,
        session_id=session_id,
        routed_to=parsed.routed_to,
        tool_calls=parsed.tool_calls,
        retrieved_chunk_ids=parsed.chunk_ids,
        latency_ms=latency_ms,
    )
    session_row.state = state.to_db_dict()  # reassign to mark JSON dirty

    db.add_all([user_msg, assistant_msg, trace_row])
    try:
        await db.commit()
    except Exception:
        await db.rollback()
        raise

    return PipelineResult(
        content=parsed.final_text,
        routed_to=parsed.routed_to,
        trace_id=trace_id,
    )