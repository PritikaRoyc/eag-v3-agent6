import hashlib
import json
from pathlib import Path
from mcp import ClientSession
from schemas import Artifact, ToolCall, ARTIFACT_THRESHOLD_BYTES

class ArtifactStore:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, blob: bytes, *, content_type: str, source: str, descriptor: str) -> str:
        h = hashlib.sha256(blob).hexdigest()[:16]
        art_id = f"art:{h}"
        bin_path = self.root / f"{art_id}.bin"
        json_path = self.root / f"{art_id}.json"
        if not bin_path.exists():
            bin_path.write_bytes(blob)
            meta = Artifact(id=art_id, content_type=content_type, size_bytes=len(blob), source=source, descriptor=descriptor)
            json_path.write_text(meta.model_dump_json(), encoding="utf-8")
        return art_id

    def get_bytes(self, artifact_id: str) -> bytes:
        return (self.root / f"{artifact_id}.bin").read_bytes()

    def get_meta(self, artifact_id: str) -> Artifact:
        data = json.loads((self.root / f"{artifact_id}.json").read_text(encoding="utf-8"))
        return Artifact.model_validate(data)

    def exists(self, artifact_id: str) -> bool:
        return (self.root / f"{artifact_id}.bin").exists()

async def execute(session: ClientSession, tool_call: ToolCall, artifacts: ArtifactStore) -> tuple[str, str | None]:
    # TINY-tier models occasionally hallucinate art: handles as file paths.
    for k in ("path", "url", "file_path"):
        val = tool_call.arguments.get(k)
        if isinstance(val, str) and val.startswith("art:"):
            return (f"ERROR: artifact handle passed as path/url: {val}. Use ATTACHED ARTIFACTS section.", None)

    res = await session.call_tool(tool_call.name, arguments=tool_call.arguments)
    text = "".join(getattr(b, "text", "") for b in getattr(res, "content", []))
    text_bytes = text.encode("utf-8")
    if len(text_bytes) > ARTIFACT_THRESHOLD_BYTES:
        art_id = artifacts.put(text_bytes, content_type="text/plain", source=tool_call.name, descriptor=f"Outcome of {tool_call.name}")
        return (f"[artifact {art_id}, {len(text_bytes)} bytes] preview: {text[:300]}", art_id)
    return (text, None)
