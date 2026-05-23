import json
import asyncio
from schemas import Goal, MemoryItem, DecisionOutput, ToolCall
from gateway import chat

SYSTEM_PROMPT = """You are the Decision role. For the single goal given, respond with EXACTLY ONE of:
(a) a final answer in plain text, OR
(b) exactly one tool_call selected from the provided tools.
Never both. Never narrate.

Rules:
- Strings starting with "art:" are internal artifact handles, not file paths or URLs. Never pass them as tool arguments. If you need artifact bytes, they will be provided in the ATTACHED ARTIFACTS section.
- For extraction, listing, comparison, selection goals, answers must be substantive: at least three sentences or a numbered list with concrete items. Do not return meta-answers like 'the page has been fetched'."""

def next_step(goal: Goal, hits: list[MemoryItem], attached: list[tuple[str, bytes]], history: list[dict], mcp_tools: list[dict]) -> DecisionOutput:
    # 2. User prompt sections
    memory_hits_str = "\n".join(f"- {h.descriptor}" for h in hits) if hits else "(none)"
    history_compressed = json.dumps(history[-8:], indent=2)

    attached_strs = []
    for art_id, b in attached:
        n = len(b)
        decoded_text = b.decode("utf-8", errors="replace")
        truncated = decoded_text[:61440]  # truncate to 60KB
        attached_strs.append(f"--- {art_id} ({n} bytes) ---\n{truncated}")
    attached_artifacts_str = "\n\n".join(attached_strs) if attached_strs else "(none)"

    prompt = f"""CURRENT GOAL: {goal.text}

MEMORY HITS:
{memory_hits_str}

RECENT HISTORY:
{history_compressed}

ATTACHED ARTIFACTS:
{attached_artifacts_str}"""

    # 3. Gateway call
    try:
        res = asyncio.run(chat(
            messages=[{"role": "user", "content": prompt}],
            system=SYSTEM_PROMPT,
            tools=mcp_tools,
            tool_choice="auto",
            auto_route="decision",
            temperature=0.3
        ))
    except Exception as e:
        return DecisionOutput(answer=f"ERROR calling gateway: {e}")

    tool_calls = res.get("tool_calls", [])
    if tool_calls:
        tc = tool_calls[0]
        return DecisionOutput(
            tool_call=ToolCall(
                name=tc.get("name", ""),
                arguments=tc.get("arguments", {})
            )
        )
    return DecisionOutput(answer=res.get("text", ""))
