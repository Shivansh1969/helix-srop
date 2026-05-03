"""
SROP Root Orchestrator — Google ADK agent (nested AgentTool architecture).

Routes every user turn to KnowledgeAgent or AccountAgent via ADK's AgentTool.
The LLM decides which sub-agent to call — no string parsing of its output.

Two exports:
- `root_agent`: a static instance for smoke tests.
- `build_root_agent(state)`: factory that injects SessionState into the
  instruction. Block 7's pipeline calls this once per turn.
"""
from __future__ import annotations

from google.adk.agents import LlmAgent
from google.adk.tools.agent_tool import AgentTool

from app.agents.account import account_agent
from app.agents.knowledge import knowledge_agent
from app.settings import settings
from app.srop.state import SessionState


ROOT_INSTRUCTION = """\
You are the Helix Support Concierge — a routing agent.
Call the correct specialist tool based on the user's intent.

Intent → tool:
- HOW to do something, WHAT something is, docs/feature questions → knowledge_agent
- Their account, builds, plan tier, usage, limits → account_agent
- Greetings, thanks, off-topic chat → respond directly, no tool call

Always call a tool when intent matches. Never answer knowledge or account
questions yourself. User context will be in the section below — pass user_id
to account_agent when relevant.
"""


def _instruction_with_state(state: SessionState | None) -> str:
    """Append SessionState facts so the root knows who it's serving."""
    if state is None:
        return ROOT_INSTRUCTION
    return (
        ROOT_INSTRUCTION
        + "\n\nUser context:\n"
        + f"- user_id: {state.user_id}\n"
        + f"- plan_tier: {state.plan_tier}\n"
        + f"- last_agent: {state.last_agent}\n"
        + f"- turn_count: {state.turn_count}\n"
    )


def build_root_agent(state: SessionState | None = None) -> LlmAgent:
    """Construct a fresh root agent, optionally with SessionState injected."""
    return LlmAgent(
        name="srop_root",
        model=settings.adk_model,
        instruction=_instruction_with_state(state),
        tools=[
            AgentTool(agent=knowledge_agent),
            AgentTool(agent=account_agent),
        ],
        description="Routes user turns to the correct Helix specialist.",
    )


root_agent = build_root_agent()