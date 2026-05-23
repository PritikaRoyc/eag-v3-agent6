import httpx

async def chat(*, messages, response_format=None, tools=None, tool_choice=None, auto_route=None, provider=None, temperature=None, system=None) -> dict:
    body = {
        "messages": messages,
        "response_format": response_format,
        "tools": tools,
        "tool_choice": tool_choice,
        "auto_route": auto_route,
        "provider": provider,
        "temperature": temperature,
        "system": system,
    }
    body = {k: v for k, v in body.items() if v is not None}
    async with httpx.AsyncClient() as client:
        r = await client.post("http://localhost:8101/v1/chat", json=body, timeout=60.0)
        r.raise_for_status()
        return r.json()
