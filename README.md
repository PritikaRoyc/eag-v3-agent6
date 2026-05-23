# Agent6: MCP Perception-Decision-Action-Memory Loop

Agent6 is a python-based agent architecture built on top of the LLM Gateway V3, employing a robust, structured 4-role agent loop: **Memory**, **Perception**, **Decision**, and **Action**.

## Setup

Follow these steps to configure and run the Agent6 codebase:

1. **Synchronize Dependencies**:
   Install the required environment packages using `uv`:
   ```bash
   uv sync
   ```

2. **Configure Environment Variables**:
   Copy the example environment configuration and edit the key values:
   ```bash
   cp .env.example .env
   ```
   Ensure at least `GEMINI_API_KEY`, `NVIDIA_API_KEY`, or `GROQ_API_KEY` is configured. To prevent 404 errors during fallback, make sure the model configurations exist (for example, `NVIDIA_MODEL=nvidia/llama-3.1-nemotron-70b-instruct`).

3. **Install MCP Server Dependencies**:
   Initialize Playwright/Chromium dependencies for Crawl4AI:
   ```bash
   uv run playwright install chromium
   ```

4. **Start LLM Gateway V3**:
   Launch the local LLM Gateway V3 server on port `8101`:
   ```bash
   cd llm_gatewayV3
   ./run.sh
   ```

---

## How to Run

Execute the agent by running the following commands for each query type:

### Query A: Claude Shannon Info
```bash
uv run python agent6.py "Fetch https://en.wikipedia.org/wiki/Claude_Shannon and tell me his birth date, death date, and three key contributions to information theory."
```

### Query B: Tokyo Activities & Weather Recommendation
```bash
uv run python agent6.py "Find 3 family-friendly things to do in Tokyo this weekend. Check Saturday's weather forecast there and tell me which one is most appropriate."
```

### Query C: Birthday Remember & Recall
Run the memory-write first:
```bash
uv run python agent6.py "My mom's birthday is 15 May 2026. Remember that and give me a calendar reminder for two weeks before and on the day."
```
Immediately follow with the memory-recall query:
```bash
uv run python agent6.py "When is mom's birthday?"
```

### Query D: Asyncio Best Practices Synthesis
```bash
uv run python agent6.py "Search for 'Python asyncio best practices', read the top 3 results, and give me a short numbered list of the advice they agree on."
```

---

## Architecture

```mermaid
graph TD
    M[(Memory)] -->|Read Hits: list[MemoryItem]| P[Perception]
    P -->|Observe Goals: Observation| D[Decision]
    D -->|ToolCall or Answer| A[Action]
    A -->|Outcome / Artifact| M
    A -.->|Optional Attach| D
```

### Memory Role
The Memory role serves as a semantic and keyword-indexed vector-like storage using standard Python `json` persistence. Every query and tool outcome is recorded as a `MemoryItem` containing keyword sets, kinds (`fact`, `preference`, `tool_outcome`, `scratchpad`), and structured values. In each iteration, the agent reads relevant `MemoryItem` history matching current search queries, allowing past information to carry over seamlessly across iterations and runs.

### Perception Role
The Perception role accepts the current query, history, memory hits, and the `prior_goals`. Its system prompt instructs it to maintain goal consistency: it decomposes queries into 1-5 bounded `Goal` objectives, keeps their exact text and order across iterations, marks goals as `done=True` when satisfied in recent history, and maps `Goal.attach_artifact_id` if the first unfinished goal requires raw artifact data. It outputs an `Observation` containing the list of `Goal` items.

### Decision Role
The Decision role is responsible for routing the agent toward the next step. Given the single current unfinished `Goal`, relevant memory hits, recent history, and any attached raw artifact content, it formats these contexts and runs a chat completion via the LLM Gateway. Its contract returns a `DecisionOutput` containing *either* a final plaintext `answer` *or* a single `ToolCall` targeting one of the registered MCP tools.

### Action Role
The Action role handles execution of the selected `ToolCall` against the active MCP server session. It executes the tool, receives the output string, and stores it in the `ArtifactStore` if the content length exceeds `ARTIFACT_THRESHOLD_BYTES` (4096 bytes). Finally, it records the outcome back into `Memory` as a `tool_outcome` `MemoryItem` along with the created `artifact_id`, thus completing the cycle.

### Artifact Store & Agent Loop
The Agent Loop coordinates the lifecycle. It runs up to `MAX_ITERATIONS` iterations, calling `Memory.read`, feeding it to `Perception.observe`, checking if `Observation.all_done` is true, and retrieving the next unfinished goal. If this goal has an `attach_artifact_id` and the raw artifact bytes are present in the `ArtifactStore` (an on-disk file database located at `state/artifacts`), it extracts and decodes them, passing them along to the `Decision.next_step` model endpoint.

---

## Anti-Hallucination Tricks

To combat model hallucination and ensure absolute system safety, Agent6 implements five distinct tricks:

1. **Positional Identity**: Prior goals from previous iterations are strictly matched and preserved by order index in `perception.py`. The LLM cannot drop, insert, or reorder them, eliminating drift.
2. **Indexed Artifact Refs**: Instead of letting the LLM invent raw artifact strings or file paths, the Perception module presents an integer menu of available artifacts (`AVAILABLE ARTIFACTS`). The LLM selects the integer index, which is translated back to the cryptographic `artifact_id` programmatically.
3. **Sticky-Done**: Once a goal is marked `done=True` by the Perception model, it remains done forever. The code programmatically enforces that `prior_goals[i].done` overrides any transient `done=False` returned by the model.
4. **Force-Attach Safety Net**: If the first unfinished goal text contains terms like `list`, `summarize`, or `synthesise` but the Perception LLM fails to request the artifact, `perception.py` programmatically identifies the failure and attaches the most recent artifact automatically.
5. **Artifact-Handle Guard in Action**: The Decision role's system prompt forbids passing `art:...` tags directly to tools. Furthermore, the Action module validates arguments programmatically to prevent passing artifact tags to external APIs (e.g., passing `art:` as a search query).

---

## Prompts

### Perception System Prompt
```
You are the Perception role of a 4-role agent. Your job each iteration:
1. If PRIOR GOALS is empty, decompose QUERY into 1-5 bounded goals (each a short imperative).
2. Otherwise, preserve the exact ORDER and TEXT of every prior goal. Do not insert, drop, or reorder.
3. For each prior goal, set done=true the moment RECENT HISTORY contains an action or answer that satisfies it. Once done, stays done.
4. For the FIRST goal where done=false, decide if it needs raw bytes from a previously-fetched artifact. If yes, set artifact_index to one of the integers shown in AVAILABLE ARTIFACTS. If no, omit.
Return strictly: {"goals":[{"text":..., "done":..., "artifact_index": <int|null>}]}.
Do not invent artifact handles. Only the integers shown in AVAILABLE ARTIFACTS are valid.
```

### Decision System Prompt
```
You are the Decision role. For the single goal given, respond with EXACTLY ONE of:
(a) a final answer in plain text, OR
(b) exactly one tool_call selected from the provided tools.
Never both. Never narrate.

Rules:
- Strings starting with "art:" are internal artifact handles, not file paths or URLs. Never pass them as tool arguments. If you need artifact bytes, they will be provided in the ATTACHED ARTIFACTS section.
- For extraction, listing, comparison, selection goals, answers must be substantive: at least three sentences or a numbered list with concrete items. Do not return meta-answers like 'the page has been fetched'.
```

---

## PoP Boundary Schema JSONs

### 1. Observation
```json
{
  "goals": [
    {
      "id": "g1",
      "text": "Search for Python asyncio best practices",
      "done": true,
      "attach_artifact_id": null
    },
    {
      "id": "g2",
      "text": "Read the top 3 results",
      "done": false,
      "attach_artifact_id": "art:1234abcd"
    }
  ]
}
```

### 2. DecisionOutput
```json
{
  "answer": null,
  "tool_call": {
    "name": "web_search",
    "arguments": {
      "query": "Python asyncio best practices"
    }
  }
}
```

### 3. MemoryItem (fact)
```json
{
  "id": "mem_fact_1",
  "kind": "fact",
  "keywords": [
    "mom",
    "birthday",
    "15 May 2026"
  ],
  "descriptor": "Mom's birthday is 15 May 2026",
  "value": {
    "birthday": "2026-05-15"
  },
  "artifact_id": null,
  "source": "user_query",
  "run_id": "run12345",
  "goal_id": null,
  "confidence": 1.0,
  "created_at": "2026-05-23T13:09:00"
}
```

### 4. MemoryItem (tool_outcome)
```json
{
  "id": "mem_out_1",
  "kind": "tool_outcome",
  "keywords": [
    "web_search",
    "asyncio"
  ],
  "descriptor": "web_search outcome: found asyncio articles",
  "value": {
    "query": "Python asyncio best practices",
    "results_count": 5
  },
  "artifact_id": "art:2764479778c88489",
  "source": "action",
  "run_id": "run12345",
  "goal_id": "g1",
  "confidence": 1.0,
  "created_at": "2026-05-23T13:09:10"
}
```

---

## Captured Runs

### Query A Trace
```
[05/23/26 10:34:27] INFO     Processing request of type            server.py:727
                             ListToolsRequest                                   
[05/23/26 10:34:42] INFO     Processing request of type            server.py:727
                             CallToolRequest                                    

─── iter 1 ───
[memory.read] 0 hits
[perception] [open] Fetch information about Claude Shannon from the provided URL
[perception] [open] Identify his birth date and death date
[perception] [open] List three key contributions to information theory
[decision] TOOL_CALL: web_search({'max_results': 5, 'query': 'Claude Shannon biography'})
[action] → [artifact art:6e854a952096c9e3, 10485 bytes] preview: {
  "title": "A Mind at Play - Wikipedia",
  "url": "https://en.wi

─── iter 2 ───
[memory.read] 1 hits
[perception] [open] Fetch information about Claude Shannon from the provided URL  attach=art:6e854a952096c9e3
[perception] [open] Identify his birth date and death date
[perception] [open] List three key contributions to information theory
[attach] art:6e854a952096c9e3
[decision] ANSWER: Claude Shannon (1916–2001) was an American mathematician, electrical engineer, and cryptographer widely recognized as the "father of information theory." Born in Petoskey, Michigan, he laid the theore

─── iter 3 ───
[memory.read] 1 hits
[perception] [done] Fetch information about Claude Shannon from the provided URL
[perception] [done] Identify his birth date and death date
[perception] [done] List three key contributions to information theory

[done] all 3 goals satisfied
FINAL: Claude Shannon (1916–2001) was an American mathematician, electrical engineer, and cryptographer widely recognized as the "father of information theory." Born in Petoskey, Michigan, he laid the theoretical foundations for digital circuits and modern communication systems through seminal works such as "A Symbolic Analysis of Relay and Switching Circuits" and "A Mathematical Theory of Communication." Beyond his academic contributions, he was known for his wide-ranging interests, including a love for music, poetry, and mechanical tinkering, and he spent much of his career at institutions like MIT.
```

### Query B Trace
```
[05/23/26 11:46:45] INFO     Processing request of type            server.py:727
                             ListToolsRequest                                   
[05/23/26 11:46:53] INFO     Processing request of type            server.py:727
                             CallToolRequest                                    

─── iter 1 ───
[memory.read] 0 hits
[perception] [open] Identify 3 family-friendly activities in Tokyo.
[perception] [open] Retrieve Tokyo's weather forecast for this Saturday.
[perception] [open] Recommend the most suitable activity based on the weather.
[decision] ANSWER: 1. **Tokyo Disneyland & Tokyo DisneySea** – These world‑class theme parks offer a mix of classic Disney magic and uniquely Japanese attractions, with rides, parades, character meet‑and‑greets, and the

─── iter 2 ───
[memory.read] 0 hits
[perception] [done] Identify 3 family-friendly activities in Tokyo.
[perception] [open] Retrieve Tokyo's weather forecast for this Saturday.
[perception] [open] Recommend the most suitable activity based on the weather.
[decision] TOOL_CALL: web_search({'max_results': 5, 'query': 'Tokyo weather forecast Saturday'})
[action] → [artifact art:73cfbd155dd052f1, 9946 bytes] preview: {
  "title": "Japan Meteorological Agency | Weather forecast",
  "u

─── iter 3 ───
[memory.read] 1 hits
[perception] [done] Identify 3 family-friendly activities in Tokyo.
[perception] [open] Retrieve Tokyo's weather forecast for this Saturday.  attach=art:73cfbd155dd052f1
[perception] [open] Recommend the most suitable activity based on the weather.
[attach] art:73cfbd155dd052f1
[decision] ANSWER: ERROR calling gateway: Server error '503 Service Unavailable' for url 'http://localhost:8101/v1/chat'
For more information check: https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/503

─── iter 4 ───
[memory.read] 1 hits
[perception] [done] Identify 3 family-friendly activities in Tokyo.
[perception] [open] Retrieve Tokyo's weather forecast for this Saturday.  attach=art:73cfbd155dd052f1
[perception] [open] Recommend the most suitable activity based on the weather.
[attach] art:73cfbd155dd052f1
[decision] ANSWER: The weather forecast for Tokyo this coming Saturday, May 30, 2026, is expected to be cloudy with a maximum temperature of 29°C and a minimum of 20°C. There is a 30% probability of precipitation throug

─── iter 5 ───
[memory.read] 1 hits
[perception] [done] Identify 3 family-friendly activities in Tokyo.
[perception] [done] Retrieve Tokyo's weather forecast for this Saturday.
[perception] [open] Recommend the most suitable activity based on the weather.
[decision] ANSWER: Based on the forecast—cloudy skies, comfortable highs around 29 °C, lows near 20 °C, and a 30 % chance of rain—the safest bet is to choose an activity that can be enjoyed mostly indoors. Tokyo’s Odaib

─── iter 6 ───
[memory.read] 1 hits
[perception] [done] Identify 3 family-friendly activities in Tokyo.
[perception] [done] Retrieve Tokyo's weather forecast for this Saturday.
[perception] [done] Recommend the most suitable activity based on the weather.

[done] all 3 goals satisfied
FINAL: 1. **Tokyo Disneyland & Tokyo DisneySea** – These world‑class theme parks offer a mix of classic Disney magic and uniquely Japanese attractions, with rides, parades, character meet‑and‑greets, and themed restaurants that delight children and adults alike.

2. **Ueno Zoo and Ueno Park** – Located in the heart of the city, Ueno Zoo lets families see pandas, elephants, and many other animals, while the surrounding park provides spacious lawns, paddle‑boat rentals on Shinobazu Pond, and several kid‑friendly museums such as the National Museum of Nature and Science.

3. **Odaiba’s interactive attractions** – The artificial island of Odaiba hosts family‑focused sites like the giant indoor amusement space **TeamLab Borderless** (a dazzling digital art museum), the **Miraikan** (National Museum of Emerging Science and Innovation) with hands‑on robotics demos, and the **Palette Town** Ferris wheel offering panoramic city views.

ERROR calling gateway: Server error '503 Service Unavailable' for url 'http://localhost:8101/v1/chat'
For more information check: https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/503

The weather forecast for Tokyo this coming Saturday, May 30, 2026, is expected to be cloudy with a maximum temperature of 29°C and a minimum of 20°C. There is a 30% probability of precipitation throughout the day.

Based on the forecast—cloudy skies, comfortable highs around 29 °C, lows near 20 °C, and a 30 % chance of rain—the safest bet is to choose an activity that can be enjoyed mostly indoors. Tokyo’s Odaib district offers several perfect options: the **Miraikan (National Museum of Emerging Science and Innovation)** provides hands‑on exhibits and demonstrations that stay dry, and the nearby **TeamLab Borderless** (or its successor digital‑art space) delivers an immersive, climate‑controlled experience. If you prefer a theme‑park vibe, **Tokyo DisneySea** has many indoor attractions and covered walkways, allowing you to enjoy the magic without worrying about a brief shower.
```

### Query C Trace
```
================================================================================
COMMAND 1: uv run python agent6.py "My mom's birthday is 15 May 2026. Remember that and give me a calendar reminder for two weeks before and on the day."
================================================================================

─── iter 1 ───
[memory.read] 1 hits
[perception] [open] Store mom's birthday as 15 May 2026
[perception] [open] Create reminder for 1 May 2026
[perception] [open] Create reminder for 15 May 2026
[decision] TOOL_CALL: create_file({'content': '15 May 2026', 'path': 'mom_birthday.txt'})
[action] → {
  "ok": true,
  "path": "mom_birthday.txt",
  "size_bytes": 11
}

─── iter 2 ───
[memory.read] 2 hits
[perception] [done] Store mom's birthday as 15 May 2026
[perception] [open] Create reminder for 1 May 2026
[perception] [open] Create reminder for 15 May 2026
[decision] TOOL_CALL: create_file({'content': 'Reminder: 1 May 2026 - Event scheduled.', 'path': 'reminder_2026-05-01.txt'})
[action] → {
  "ok": true,
  "path": "reminder_2026-05-01.txt",
  "size_bytes": 39
}

─── iter 3 ───
[memory.read] 3 hits
[perception] [done] Store mom's birthday as 15 May 2026
[perception] [done] Create reminder for 1 May 2026
[perception] [open] Create reminder for 15 May 2026
[decision] TOOL_CALL: create_file({'content': 'Reminder: 15 May 2026 - Event scheduled.', 'path': 'reminder_2026-05-15.txt'})
[action] → {
  "ok": true,
  "path": "reminder_2026-05-15.txt",
  "size_bytes": 40
}

─── iter 4 ───
[memory.read] 4 hits
[perception] [done] Store mom's birthday as 15 May 2026
[perception] [done] Create reminder for 1 May 2026
[perception] [done] Create reminder for 15 May 2026

[done] all 3 goals satisfied
FINAL: (no answer produced)


================================================================================
COMMAND 2: uv run python agent6.py "When is mom's birthday?"
================================================================================

─── iter 1 ───
[memory.read] 4 hits
[perception] [open] Find mom's birthday date.
[decision] ANSWER: Your mom’s birthday is on **15 May 2026**. This date was stored in the file `mom_birthday.txt` that contains the plain text “15 May 2026”. You can use this information to set a reminder or plan a celebration for that day.

─── iter 2 ───
[memory.read] 4 hits
[perception] [done] Find mom's birthday date.

[done] all 1 goals satisfied
FINAL: Your mom’s birthday is on **15 May 2026**. This date was stored in the file `mom_birthday.txt` that contains the plain text “15 May 2026”. You can use this information to set a reminder or plan a celebration for that day.
```

### Query D Trace
```
[05/23/26 13:07:11] INFO     Processing request of type            server.py:727
                             ListToolsRequest                                   
[05/23/26 13:07:16] INFO     Processing request of type            server.py:727
                             CallToolRequest                                    

─── iter 1 ───
[memory.read] 0 hits
[perception] [open] Search for 'Python asyncio best practices'
[perception] [open] Read the top 3 results
[perception] [open] Extract common advice
[perception] [open] Present a short numbered list of the agreed-upon advice
[decision] TOOL_CALL: web_search({'max_results': 5, 'query': 'Python asyncio best practices'})
[action] → [artifact art:2764479778c88489, 9835 bytes] preview: {
  "title": "Asyncio Best Practices and Common Pitfalls",
  "url":

─── iter 2 ───
[memory.read] 1 hits
[perception] [done] Search for 'Python asyncio best practices'
[perception] [open] Read the top 3 results  attach=art:2764479778c88489
[perception] [open] Extract common advice
[perception] [open] Present a short numbered list of the agreed-upon advice
[attach] art:2764479778c88489
[decision] ANSWER: **Top 3 search results for “Python asyncio best practices”:**

1. **Asyncio Best Practices and Common Pitfalls** – https://shanechang.com/p/python-asyncio-best-practices-pitfalls  
   *Snippet:* “Lear

─── iter 3 ───
[memory.read] 1 hits
[perception] [done] Search for 'Python asyncio best practices'
[perception] [done] Read the top 3 results  attach=art:2764479778c88489
[perception] [open] Extract common advice  attach=art:2764479778c88489
[perception] [open] Present a short numbered list of the agreed-upon advice
[attach] art:2764479778c88489
[decision] ANSWER: ERROR calling gateway: Server error '503 Service Unavailable' for url 'http://localhost:8101/v1/chat'
For more information check: https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/503

─── iter 4 ───
[memory.read] 1 hits
[perception] [done] Search for 'Python asyncio best practices'
[perception] [done] Read the top 3 results
[perception] [open] Extract common advice  attach=art:2764479778c88489
[perception] [open] Present a short numbered list of the agreed-upon advice
[attach] art:2764479778c88489
[decision] ANSWER: ERROR calling gateway: Server error '503 Service Unavailable' for url 'http://localhost:8101/v1/chat'
For more information check: https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/503

─── iter 5 ───
[memory.read] 1 hits
[perception] [done] Search for 'Python asyncio best practices'
[perception] [done] Read the top 3 results
[perception] [open] Extract common advice  attach=art:2764479778c88489
[perception] [open] Present a short numbered list of the agreed-upon advice
[attach] art:2764479778c88489
[decision] ANSWER: Based on the provided documentation and community guidelines, here is the common advice for working with Python's `asyncio` library:

1.  **Use `asyncio.run()` as the Entry Point:** Always use `asynci

─── iter 6 ───
[memory.read] 1 hits
[perception] [done] Search for 'Python asyncio best practices'
[perception] [done] Read the top 3 results
[perception] [done] Extract common advice
[perception] [done] Present a short numbered list of the agreed-upon advice

[done] all 4 goals satisfied
FINAL: **Top 3 search results for “Python asyncio best practices”:**

1. **Asyncio Best Practices and Common Pitfalls** – https://shanechang.com/p/python-asyncio-best-practices-pitfalls  
   *Snippet:* “Learn the essential best practices and avoid common mistakes when working with Python's asyncio library… Use `asyncio.run()` as your main entry point, prefer async context managers, and handle cancellation gracefully.”

2. **Asyncio best practices – Async‑SIG – Discussions on Python.org** – https://discuss.python.org/t/asyncio-best-practices/12576  
   *Snippet:* “A community‑driven catalogue of patterns for writing asynchronous code… Covers proper async/await usage, avoiding long‑running loops in coroutines, and leveraging tasks for better scheduling.”

3. **Developing with asyncio — Python 3.14.5 documentation** – https://docs.python.org/3/library/asyncio-dev.html  
   *Snippet:* “Official documentation listing common pitfalls and best‑practice guidelines… Includes sections on debug mode, concurrency, running blocking code, and asynchronous generator best practices.”

ERROR calling gateway: Server error '503 Service Unavailable' for url 'http://localhost:8101/v1/chat'
For more information check: https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/503

ERROR calling gateway: Server error '503 Service Unavailable' for url 'http://localhost:8101/v1/chat'
For more information check: https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/503

Based on the provided documentation and community guidelines, here is the common advice for working with Python's `asyncio` library:

1.  **Use `asyncio.run()` as the Entry Point:** Always use `asyncio.run()` to start your main coroutine. This function handles the proper setup and teardown of the event loop and ensures that resources are cleaned up correctly when the program finishes or encounters an exception.
2.  **Avoid Blocking the Event Loop:** Do not run long-running synchronous code or blocking I/O operations directly inside an `async` function, as this will halt the entire event loop. For heavy computations or blocking calls, offload the work to a separate thread or process, or break the task into smaller chunks scheduled on the loop.
3.  **Use Tasks for Concurrency:** Simply calling `await` on multiple coroutines sequentially will result in synchronous execution. To achieve true concurrency, use `asyncio.create_task()` or `asyncio.gather()` to schedule multiple coroutines to run on the event loop simultaneously.
4.  **Manage Resources with Context Managers:** Prefer using `async with` (async context managers) for managing resources like network connections or file handles to ensure they are closed properly, even if errors occur.
5.  **Enable Debug Mode During Development:** Use `asyncio`'s debug mode (e.g., by passing `debug=True` to `asyncio.run()` or setting the `PYTHONASYNCIODEBUG` environment variable) to catch common mistakes, such as never-awaited coroutines or tasks that take too long to execute.
6.  **Handle Cancellation Gracefully:** Always be prepared to catch `asyncio.CancelledError` within your tasks to perform necessary cleanup before the task terminates.
```

---

## Demo Video

[Link to YouTube Walkthrough (Placeholder)](https://www.youtube.com/watch?v=placeholder)
