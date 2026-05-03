"""
Account tools — used by AccountAgent.

These tools query the DB for user-specific data.
Mock data is acceptable for the take-home; the integration matters.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone


@dataclass
class BuildSummary:
    build_id: str
    pipeline: str
    status: str  # passed | failed | cancelled
    branch: str
    started_at: datetime
    duration_seconds: int


@dataclass
class AccountStatus:
    user_id: str
    plan_tier: str
    concurrent_builds_used: int
    concurrent_builds_limit: int
    storage_used_gb: float
    storage_limit_gb: float


# Plan-tier → (concurrent_build_limit, storage_limit_gb).
# In a real system this comes from the DB; mocked here for the take-home.
_PLAN_LIMITS: dict[str, tuple[int, float]] = {
    "free": (1, 5.0),
    "pro": (10, 50.0),
    "enterprise": (50, 500.0),
}


async def get_recent_builds(user_id: str, limit: int = 5) -> list[BuildSummary]:
    """
    Return the most recent builds for a user, newest first.

    Mock data: returns a deterministic set of 4 fictional builds keyed off
    the user_id so each call is reproducible during the demo.
    """
    now = datetime.now(timezone.utc)
    builds = [
        BuildSummary(
            build_id=f"build_{user_id}_104",
            pipeline="api-server-ci",
            status="passed",
            branch="main",
            started_at=now - timedelta(hours=1, minutes=12),
            duration_seconds=187,
        ),
        BuildSummary(
            build_id=f"build_{user_id}_103",
            pipeline="api-server-ci",
            status="failed",
            branch="feature/oauth-refresh",
            started_at=now - timedelta(hours=3),
            duration_seconds=94,
        ),
        BuildSummary(
            build_id=f"build_{user_id}_102",
            pipeline="docs-deploy",
            status="passed",
            branch="main",
            started_at=now - timedelta(hours=6),
            duration_seconds=42,
        ),
        BuildSummary(
            build_id=f"build_{user_id}_101",
            pipeline="api-server-ci",
            status="cancelled",
            branch="feature/oauth-refresh",
            started_at=now - timedelta(hours=8, minutes=20),
            duration_seconds=12,
        ),
    ]
    return builds[:limit]


async def get_account_status(user_id: str) -> AccountStatus:
    """
    Return current account status (plan, usage limits).

    Mock: defaults every user to 'pro'. The pipeline (Block 7) will inject
    the real plan_tier from SessionState into the agent's context so the
    LLM can reason about it; this tool just reports current usage.
    """
    plan_tier = "pro"
    concurrent_limit, storage_limit = _PLAN_LIMITS[plan_tier]
    return AccountStatus(
        user_id=user_id,
        plan_tier=plan_tier,
        concurrent_builds_used=2,
        concurrent_builds_limit=concurrent_limit,
        storage_used_gb=4.7,
        storage_limit_gb=storage_limit,
    )