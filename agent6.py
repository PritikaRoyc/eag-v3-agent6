import uuid
import httpx
import asyncio
from pathlib import Path
from contextlib import asynccontextmanager
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import action
import memory
import perception
import decision
from schemas import Goal, Observation
from memory import Memory
from action import ArtifactStore

MAX_ITERATIONS = 12
STATE_DIR = Path("state")
STATE_DIR.mkdir(exist_ok=True)

async def ensure_gateway():
    try:
        async with httpx.AsyncClient() as client:
            await client.get("http://localhost:8101/health", timeout=5.0)
    except Exception:
        raise RuntimeError("Gateway V3 not running. Start it first.")

@asynccontextmanager
async def mcp_session():
    server_params = StdioServerParameters(
        command="uv",
        args=["run", "mcp_server.py"],
        env=None
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session

async def load_tools(session) -> list[dict]:
    res = await session.list_tools()
    mcp_tools = []
    for tool in getattr(res, "tools", []):
        schema = getattr(tool, "inputSchema", {})
        if hasattr(schema, "model_dump"):
            schema = schema.model_dump()
        mcp_tools.append({
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": schema
            }
        })
    return mcp_tools

async def run(query: str) -> str:
    await ensure_gateway()
    run_id = uuid.uuid4().hex[:8]
    history = []
    prior_goals = []

    memory_store = Memory(STATE_DIR / "memory.json")
    artifacts = ArtifactStore(STATE_DIR / "artifacts")

    # Durable memory: classify user query so any facts/preferences survive.
    await memory_store.remember(query, source="user_query", run_id=run_id)

    async with mcp_session() as session:
        mcp_tools = await load_tools(session)
        for it in range(1, MAX_ITERATIONS + 1):
            print(f"\n─── iter {it} ───")
            hits = memory_store.read(query, history)
            print(f"[memory.read] {len(hits)} hits")

            obs = await perception.observe(query, hits, history, prior_goals, run_id)
            prior_goals = obs.goals
            for g in obs.goals:
                tag = "done" if g.done else "open"
                print(f"[perception] [{tag}] {g.text}" + (f"  attach={g.attach_artifact_id}" if g.attach_artifact_id else ""))

            if obs.all_done:
                print(f"\n[done] all {len(obs.goals)} goals satisfied")
                break

            goal = obs.next_unfinished()
            attached = []
            if goal.attach_artifact_id and artifacts.exists(goal.attach_artifact_id):
                attached.append((goal.attach_artifact_id, artifacts.get_bytes(goal.attach_artifact_id)))
                print(f"[attach] {goal.attach_artifact_id}")

            out = await decision.next_step(goal, hits, attached, history, mcp_tools)

            if out.is_answer:
                print(f"[decision] ANSWER: {out.answer[:200]}")
                history.append({"iter": it, "kind": "answer", "goal_id": goal.id, "text": out.answer})
                continue

            print(f"[decision] TOOL_CALL: {out.tool_call.name}({out.tool_call.arguments})")
            result_text, art_id = await action.execute(session, out.tool_call, artifacts)
            print(f"[action] → {result_text[:120]}")
            memory_store.record_outcome(tool_call=out.tool_call, result_text=result_text, artifact_id=art_id, run_id=run_id, goal_id=goal.id)
            history.append({
                "iter": it,
                "kind": "action",
                "goal_id": goal.id,
                "tool": out.tool_call.name,
                "arguments": out.tool_call.arguments,
                "result_descriptor": result_text[:300],
                "artifact_id": art_id
            })

    return final_answer_from(history)

def final_answer_from(history) -> str:
    # Return the last "answer" event's text, else a concatenation of all answers.
    answers = [h["text"] for h in history if h["kind"] == "answer"]
    return "\n\n".join(answers) if answers else "(no answer produced)"

if __name__ == "__main__":
    import sys
    print("FINAL:", asyncio.run(run(" ".join(sys.argv[1:]))))
