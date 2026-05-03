"""
KnowledgeAgent — answers product/docs questions using RAG.

Single tool: search_docs. The agent must cite chunk_ids literally so
the trace can later show which chunks fed the answer.
"""
from google.adk.agents import LlmAgent

from app.agents.tools.search_docs import search_docs
from app.settings import settings

KNOWLEDGE_INSTRUCTION = """\
You are the Helix Knowledge Specialist. You answer questions about Helix
features, configuration, APIs, and how-to procedures.

PROCESS:
1. ALWAYS call the search_docs tool first with the user's question.
2. Read the returned chunks (each has a chunk_id, content, and source).
3. Compose your answer using ONLY information from the retrieved chunks.
4. Cite chunk IDs literally, like:
     "According to [chunk_a3f9b1c2d4e5f678], you should rotate keys every 90 days."
5. If the chunks do not contain a confident answer, say so plainly. Never guess.

RULES:
- Cite at least one chunk_id for every factual claim.
- Do not fabricate chunk IDs. Only use IDs that appeared in tool output.
- Keep answers focused — typically 2–4 short paragraphs.
"""


knowledge_agent = LlmAgent(
    name="knowledge_agent",
    model=settings.adk_model,           
    instruction=KNOWLEDGE_INSTRUCTION,
    tools=[search_docs],
    description="Answers product documentation and how-to questions about Helix features.",
)