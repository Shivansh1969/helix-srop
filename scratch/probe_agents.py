"""
Probe each sub-agent standalone to verify tools wire up correctly.
"""
import asyncio
import os
from pathlib import Path

# Inline .env loader (same as smoke_adk.py)
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

from google.adk.runners import InMemoryRunner
from google.genai import types

from app.agents.knowledge import knowledge_agent
from app.agents.account import account_agent


async def run_agent(agent, query: str) -> None:
    runner = InMemoryRunner(agent=agent)
    session = await runner.session_service.create_session(
        app_name=runner.app_name, user_id="u_demo",
    )
    print(f"\n=== {agent.name} ===")
    print(f"Q: {query}")
    events = runner.run_async(
        user_id="u_demo",
        session_id=session.id,
        new_message=types.Content(
            role="user", parts=[types.Part(text=query)],
        ),
    )
    async for event in events:
        if event.is_final_response():
            print(f"A: {event.content.parts[0].text}")


async def main() -> None:
    await run_agent(
        knowledge_agent,
        "How do I rotate a deploy key?",
    )
    await run_agent(
        account_agent,
        "Show my recent builds. My user_id is u_demo.",
    )


if __name__ == "__main__":
    asyncio.run(main())