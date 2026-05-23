import uuid
import json
import asyncio
from typing import Optional, Literal
from pydantic import BaseModel

from schemas import Goal, Observation, MemoryItem
from gateway import chat

SYSTEM_PROMPT = """You are the Perception role of a 4-role agent. Your job each iteration:
1. If PRIOR GOALS is empty, decompose QUERY into 1-5 bounded goals (each a short imperative).
2. Otherwise, preserve the exact ORDER and TEXT of every prior goal. Do not insert, drop, or reorder.
3. For each prior goal, set done=true the moment RECENT HISTORY contains an action or answer that satisfies it. Once done, stays done.
4. For the FIRST goal where done=false, decide if it needs raw bytes from a previously-fetched artifact. If yes, set artifact_index to one of the integers shown in AVAILABLE ARTIFACTS. If no, omit.
Return strictly: {"goals":[{"text":..., "done":..., "artifact_index": <int|null>}]}.
Do not invent artifact handles. Only the integers shown in AVAILABLE ARTIFACTS are valid."""

class PerceptionGoal(BaseModel):
    text: str
    done: bool
    artifact_index: Optional[int] = None

class PerceptionOutput(BaseModel):
    goals: list[PerceptionGoal]

def observe(query: str, hits: list[MemoryItem], history: list[dict], prior_goals: list[Goal], run_id: str) -> Observation:
    # 1. Build artifact menu
    art_menu_lines = []
    menu_art_ids = []
    idx = 0
    for hit in hits:
        if hit.artifact_id:
            art_menu_lines.append(f"[{idx}] descriptor={hit.descriptor} source={hit.source}")
            menu_art_ids.append(hit.artifact_id)
            idx += 1
    
    if art_menu_lines:
        art_menu_str = "AVAILABLE ARTIFACTS:\n  " + "\n  ".join(art_menu_lines)
    else:
        art_menu_str = "AVAILABLE ARTIFACTS:\n  (none)"

    # 2. Build sections
    memory_hits_str = "\n".join(f"- {h.descriptor}" for h in hits) if hits else "(none)"
    history_compressed = json.dumps(history[-8:], indent=2)
    prior_goals_list = [{"text": g.text, "done": g.done} for g in prior_goals]
    prior_goals_str = json.dumps(prior_goals_list, indent=2) if prior_goals_list else "[]"

    prompt = f"""QUERY: {query}

MEMORY HITS:
{memory_hits_str}

{art_menu_str}

RECENT HISTORY:
{history_compressed}

PRIOR GOALS:
{prior_goals_str}"""

    # 4. Gateway call
    try:
        res = asyncio.run(chat(
            messages=[{"role": "user", "content": prompt}],
            system=SYSTEM_PROMPT,
            response_format={"type": "json_schema", "schema": PerceptionOutput.model_json_schema()},
            auto_route="perception",
            provider="g",
            temperature=1.0
        ))
        parsed = res.get("parsed")
        if not parsed:
            parsed = json.loads(res.get("text", "{}"))
    except Exception:
        parsed = {"goals": []}

    # 5. Post-process
    returned_goals = parsed.get("goals", [])
    new_goals = []
    for i, rg in enumerate(returned_goals):
        if i < len(prior_goals):
            gid = prior_goals[i].id
            # STICKY DONE
            gdone = prior_goals[i].done or rg.get("done", False)
        else:
            gid = uuid.uuid4().hex[:8]
            gdone = rg.get("done", False)

        art_idx = rg.get("artifact_index")
        attach_artifact_id = None
        if art_idx is not None and isinstance(art_idx, int):
            if 0 <= art_idx < len(menu_art_ids):
                attach_artifact_id = menu_art_ids[art_idx]

        new_goals.append(Goal(
            id=gid,
            text=rg.get("text", ""),
            done=gdone,
            attach_artifact_id=attach_artifact_id
        ))

    # FORCE-ATTACH SAFETY NET
    first_unfinished = None
    for g in new_goals:
        if not g.done:
            first_unfinished = g
            break

    if first_unfinished and first_unfinished.attach_artifact_id is None:
        text_lower = first_unfinished.text.lower()
        safety_keywords = {"synthesise", "synthesize", "extract", "list the", "compare", "decide", "summarise", "summarize"}
        if any(kw in text_lower for kw in safety_keywords):
            art_hits = [hit for hit in hits if hit.artifact_id]
            if art_hits:
                most_recent_art_id = max(art_hits, key=lambda x: x.created_at).artifact_id
                first_unfinished.attach_artifact_id = most_recent_art_id

    return Observation(goals=new_goals)
