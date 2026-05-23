import re
import json
import uuid
import asyncio
from pathlib import Path
from datetime import datetime
from typing import Literal, Optional
from pydantic import BaseModel, Field

from schemas import MemoryItem, ToolCall
from gateway import chat

STOPWORDS = {"the", "a", "an", "is", "on", "of", "to", "in", "for", "and", "or", "my", "me", "i", "with", "that", "this", "at", "by"}

class MemoryClassification(BaseModel):
    kind: Literal["fact", "preference", "tool_outcome", "scratchpad", "none"]
    keywords: list[str]
    descriptor: str
    value: dict

class Memory:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.items: list[MemoryItem] = []
        self._load()

    def _load(self):
        if not self.path.exists():
            self.items = []
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.items = [MemoryItem.model_validate(x) for x in data]
        except Exception:
            self.items = []

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps([item.model_dump(mode="json") for item in self.items], indent=2), encoding="utf-8")

    def _tokenize(self, text: str) -> set[str]:
        return {t for t in re.findall(r"[a-zA-Z0-9]+", text.lower()) if t not in STOPWORDS}

    def read(self, query: str, history: list[dict], kinds: list[str] | None = None, top_k: int = 8) -> list[MemoryItem]:
        query_tokens = self._tokenize(query)
        scored_items = []
        for item in self.items:
            if kinds is not None and item.kind not in kinds:
                continue
            item_keywords = {k.lower() for k in item.keywords}
            descriptor_tokens = self._tokenize(item.descriptor)
            item_tokens = item_keywords | descriptor_tokens
            score = len(query_tokens & item_tokens)
            if score > 0:
                scored_items.append((item, score))
        scored_items.sort(key=lambda x: (x[1], x[0].created_at), reverse=True)
        return [item for item, _ in scored_items[:top_k]]

    def filter(self, kinds=None, goal_id=None, recent: int | None = None) -> list[MemoryItem]:
        filtered = self.items
        if kinds is not None:
            if isinstance(kinds, str):
                kinds = [kinds]
            filtered = [item for item in filtered if item.kind in kinds]
        if goal_id is not None:
            filtered = [item for item in filtered if item.goal_id == goal_id]
        filtered = sorted(filtered, key=lambda x: x.created_at, reverse=True)
        if recent is not None:
            filtered = filtered[:recent]
        return filtered

    def record_outcome(self, *, tool_call: ToolCall, result_text: str, artifact_id: str | None, run_id: str, goal_id: str | None) -> MemoryItem:
        arg_tokens = []
        for v in tool_call.arguments.values():
            for tok in re.findall(r"[a-zA-Z0-9]+", str(v).lower()):
                if tok not in STOPWORDS:
                    arg_tokens.append(tok)
        keywords = [tool_call.name] + [t for t in arg_tokens if t != tool_call.name]
        item = MemoryItem(
            id=f"mem:{uuid.uuid4().hex[:16]}",
            kind="tool_outcome",
            keywords=keywords,
            descriptor=result_text[:120],
            value={
                "tool": tool_call.name,
                "args": tool_call.arguments,
                "result_preview": result_text[:300]
            },
            artifact_id=artifact_id,
            source="action",
            run_id=run_id,
            goal_id=goal_id
        )
        self.items.append(item)
        self._save()
        return item

    async def remember(self, raw_text: str, *, source: str, run_id: str, goal_id: str | None = None) -> MemoryItem | None:
        try:
            res = await chat(
                messages=[{"role": "user", "content": raw_text}],
                system="Classify this user text. If it contains a durable fact (name, date, address, identity), kind=fact. If it expresses a stated preference, kind=preference. If it's purely a request with no information to remember, return kind=none.",
                response_format={"type": "json_schema", "schema": MemoryClassification.model_json_schema()},
                auto_route="memory",
                provider="g",
                temperature=1.0
            )
            parsed = res.get("parsed")
            if not parsed:
                parsed = json.loads(res.get("text", "{}"))
        except Exception:
            return None

        kind = parsed.get("kind")
        if not kind or kind == "none":
            return None

        item = MemoryItem(
            id=f"mem:{uuid.uuid4().hex[:16]}",
            kind=kind,
            keywords=parsed.get("keywords", []),
            descriptor=parsed.get("descriptor", ""),
            value=parsed.get("value", {}),
            source=source,
            run_id=run_id,
            goal_id=goal_id
        )
        self.items.append(item)
        self._save()
        return item
