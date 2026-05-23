from datetime import datetime
from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator

ARTIFACT_THRESHOLD_BYTES = 4096

class MemoryItem(BaseModel):
    id: str
    kind: Literal["fact", "preference", "tool_outcome", "scratchpad"]
    keywords: list[str]
    descriptor: str
    value: dict
    artifact_id: Optional[str] = None
    source: str
    run_id: str
    goal_id: Optional[str] = None
    confidence: float = 1.0
    created_at: datetime = Field(default_factory=datetime.utcnow)

class Artifact(BaseModel):
    id: str  # format "art:<sha256-prefix>"
    content_type: str
    size_bytes: int
    source: str
    descriptor: str

class Goal(BaseModel):
    id: str
    text: str
    done: bool = False
    attach_artifact_id: Optional[str] = None

class Observation(BaseModel):
    goals: list[Goal]

    @property
    def all_done(self) -> bool:
        return all(g.done for g in self.goals)

    def next_unfinished(self) -> Optional[Goal]:
        for g in self.goals:
            if not g.done:
                return g
        return None

class ToolCall(BaseModel):
    name: str
    arguments: dict

class DecisionOutput(BaseModel):
    answer: Optional[str] = None
    tool_call: Optional[ToolCall] = None

    @property
    def is_answer(self) -> bool:
        return self.answer is not None

    @model_validator(mode='after')
    def validate_exactly_one(self) -> 'DecisionOutput':
        has_answer = self.answer is not None
        has_tool_call = self.tool_call is not None
        if has_answer == has_tool_call:
            raise ValueError("Exactly one of 'answer' or 'tool_call' must be populated.")
        return self
