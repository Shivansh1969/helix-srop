"""
Probe the root orchestrator: verify routing decisions for three intents.
"""
import asyncio
import os
from pathlib import Path

env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

from google.adk.runners import InMemoryRunner
from google.genai import types

from app.agents.orchestrator import root_agent


async def probe(query: str) -> None:
    runner = InMemoryRunner(agent=root_agent)
    session = await runner.session_service.create_session(
        app_name=runner.app_name, user_id="u_demo",
    )
    print(f"\n=== Q: {query} ===")

    tool_calls: list[str] = []
    final_text = ""

    events = runner.run_async(
        user_id="u_demo",
        session_id=session.id,
        new_message=types.Content(
            role="user", parts=[types.Part(text=query)],
        ),
    )
    async for event in events:
        # Capture every function_call seen in the stream.
        if event.content and event.content.parts:
            for part in event.content.parts:
                fc = getattr(part, "function_call", None)
                if fc and fc.name:
                    tool_calls.append(fc.name)
        if event.is_final_response() and event.content and event.content.parts:
            final_text = event.content.parts[0].text or ""

    routed = tool_calls[0] if tool_calls else "(none — handled inline)"
    print(f"  routed_to:    {routed}")
    print(f"  full call chain: {tool_calls}")
    print(f"  answer: {final_text.strip()}")


async def main() -> None:
    await probe("How do I rotate a deploy key?")
    await probe("Show me my recent builds. My user_id is u_demo.")
    await probe("Hi there! How are you today?")


if __name__ == "__main__":
    asyncio.run(main())