"""Quick sanity check that search_docs returns sensible results."""
import asyncio
from app.agents.tools.search_docs import search_docs


async def main() -> None:
    results = await search_docs("how do I rotate a deploy key", k=3)
    for r in results:
        print(f"{r.score:.3f}  {r.metadata.get('source')}  [{r.chunk_id}]")
        print(f"  {r.content[:160].strip()}...")
        print()


if __name__ == "__main__":
    asyncio.run(main())