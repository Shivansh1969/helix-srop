"""
Test fixtures.

- `client`: async test client backed by an in-memory SQLite, with a fresh
  AsyncSession per request (matches production behavior).
- `mock_adk`: patches `app.srop.pipeline._run_agent` to fake ADK events
  without touching the real Gemini API. The pipeline itself runs for real,
  including state load/save, message persistence, and trace writes.
"""
from __future__ import annotations

from typing import Callable

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.db.models import Base
from app.db.session import get_db
from app.main import app


TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"


@pytest_asyncio.fixture
async def engine():
    """One in-memory engine per test, dropped after."""
    eng = create_async_engine(
        TEST_DATABASE_URL,
        echo=False,
        # In-memory SQLite needs StaticPool to share state across sessions
        # within the same engine; default pooling creates new DBs per-session.
        connect_args={"check_same_thread": False},
    )
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield eng
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await eng.dispose()


@pytest_asyncio.fixture
async def client(engine):
    """Async test client with a per-request session factory.

    Each FastAPI request opens a fresh AsyncSession against the test engine —
    same lifecycle as production, no shared-session weirdness across calls.
    """
    SessionLocal = async_sessionmaker(engine, expire_on_commit=False)

    async def _override_get_db():
        async with SessionLocal() as s:
            yield s

    app.dependency_overrides[get_db] = _override_get_db
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()


# --------------------------------------------------------------------------- #
# ADK-boundary mock
# --------------------------------------------------------------------------- #


class _FakeFunctionCall:
    def __init__(self, name: str, args: dict | None = None, id: str | None = None):
        self.name = name
        self.args = args or {}
        self.id = id


class _FakeFunctionResponse:
    def __init__(self, name: str, response: dict, id: str | None = None):
        self.name = name
        self.response = response
        self.id = id


class _FakePart:
    def __init__(
        self,
        function_call: _FakeFunctionCall | None = None,
        function_response: _FakeFunctionResponse | None = None,
        text: str | None = None,
    ):
        self.function_call = function_call
        self.function_response = function_response
        self.text = text


class _FakeContent:
    def __init__(self, parts: list[_FakePart]):
        self.parts = parts


class _FakeEvent:
    def __init__(self, parts: list[_FakePart], is_final: bool = False):
        self.content = _FakeContent(parts)
        self._is_final = is_final

    def is_final_response(self) -> bool:
        return self._is_final


def _events_for(routed_to: str, final_text: str) -> list[_FakeEvent]:
    """Build a minimal but realistic event stream for a given routing decision."""
    if routed_to == "smalltalk":
        return [_FakeEvent([_FakePart(text=final_text)], is_final=True)]

    agent_name = f"{routed_to}_agent"
    call_id = "call_1"
    # Knowledge responses include chunk citations the parser will harvest.
    if routed_to == "knowledge":
        sub_response = {
            "result": (
                "To rotate a deploy key, follow these steps "
                "[chunk_test_001]. Then verify [chunk_test_002]."
            )
        }
    else:
        sub_response = {"result": "Your last 3 builds are listed above."}

    return [
        _FakeEvent(
            [_FakePart(function_call=_FakeFunctionCall(agent_name, {"request": "..."}, call_id))]
        ),
        _FakeEvent(
            [_FakePart(function_response=_FakeFunctionResponse(agent_name, sub_response, call_id))]
        ),
        _FakeEvent([_FakePart(text=final_text)], is_final=True),
    ]


@pytest.fixture
def mock_adk(monkeypatch) -> Callable[[str, str], None]:
    """Replace `_run_agent` with a fake that returns canned events.

    Returns a `set_response(routed_to, final_text)` function the test calls
    to control what the next pipeline turn will see.
    """
    state = {"routed_to": "smalltalk", "final_text": "Hello!"}

    async def fake_run_agent(session_state, user_message):
        # The pipeline expects (events, latency_ms).
        events = _events_for(state["routed_to"], state["final_text"])
        return events, 12

    monkeypatch.setattr("app.srop.pipeline._run_agent", fake_run_agent)

    def set_response(routed_to: str, final_text: str) -> None:
        state["routed_to"] = routed_to
        state["final_text"] = final_text

    return set_response
