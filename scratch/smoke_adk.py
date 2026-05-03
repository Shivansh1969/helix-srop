"""
Smoke test (Anthropic edition): confirms ADK is installed, LiteLLM bridge works,
the Anthropic key is valid, and an LlmAgent can call a tool.

Run:
    uv run python scratch/smoke_adk.py

Success looks like a final line containing "42".
"""
import asyncio
import os
from pathlib import Path

# Tiny inline .env loader (no extra dep needed)
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

if not os.environ.get("GROQ_API_KEY"):
    raise SystemExit(
        "GROQ_API_KEY not set. Add it to .env:\n"
        "    GROQ_API_KEY=gsk_...\n"
    )

from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.adk.models.lite_llm import LiteLlm
from google.genai import types


def add(a: int, b: int) -> int:
    """Add two integers and return the sum."""
    return a + b


agent = LlmAgent(
    name="math_agent",
    # LiteLlm wraps Anthropic (or any non-Google provider) so ADK can talk to it.
    model=LiteLlm(model=os.environ.get("ADK_MODEL", "anthropic/claude-haiku-4-5-20251001")),
    instruction="You are a calculator. Use the add tool for any addition.",
    tools=[add],
)

runner = InMemoryRunner(agent=agent)


async def main() -> None:
    session = await runner.session_service.create_session(
        app_name=runner.app_name,
        user_id="u1",
    )
    response = runner.run_async(
        user_id="u1",
        session_id=session.id,
        new_message=types.Content(
            role="user",
            parts=[types.Part(text="What is 17 + 25?")],
        ),
    )
    async for event in response:
        if event.is_final_response():
            print("FINAL:", event.content.parts[0].text)


if __name__ == "__main__":
    asyncio.run(main())