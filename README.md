# Medora — Medical AI Assistant

A **multimodal medical AI assistant** that accepts text, images, and PDF reports in **Arabic and English**. Powered by a **LangGraph ReAct manager agent** that intelligently routes requests to specialist tools based on the user's intent — not just file type. Every interaction auto-extracts medical insights into a persistent user profile, and conversational memory is injected into every subsequent query for deeply personalized responses. Full **chat history** is persisted per user, enabling natural follow-up questions and multi-turn conversations.

---

## Key Features

- **Manager Agent with Direct-Answer + Tools** — a LangGraph ReAct agent that answers common medical questions directly using Gemini's knowledge, and only delegates to specialist tools when external data is needed (web search, image analysis, PDF analysis, patient history). Can call multiple tools in parallel.
- **4 Specialist Tools** — search medical information (Tavily), analyze medical images, analyze PDF reports, retrieve patient context
- **Multimodal input** — analyze medical images (X-rays, wounds, skin conditions), extract and summarize PDF lab reports, or answer free-text medical questions
- **Auto-enriching user profile** — every agent response is mined for diseases, findings, and medications; extracted insights are persisted and fed back into future queries
- **Chat history** — full conversation history is persisted per user in the database. The manager agent receives the last 20 turns as context, enabling natural follow-up questions like "What are its symptoms?" after asking about a condition.
- **Conversational memory** — the patient context tool retrieves the latest summary and all profile insights, giving the assistant long-term patient context
- **Two-tier routing** — simple messages (greetings, thanks, acknowledgments) get instant direct responses without calling any LLM. Medical questions go through the full agent pipeline with chat history.
- **Pre-generation safety validation** — the validator agent blocks prompt-injection attacks and non-medical spam before they reach the manager agent
- **Post-generation guardrail** — a safety reviewer softens definitive diagnostic claims, removes dosage recommendations, and appends an AI disclaimer
- **Advanced context-engineered prompts** — every agent uses structured role framing, few-shot examples, decision trees, explicit safety boundaries, and structured output schemas
- **Full Arabic + English support** — Gemini detects language automatically; the Streamlit UI includes RTL CSS for Arabic display
- **Docker Compose stack** — PostgreSQL, FastAPI backend, and Streamlit frontend start with a single command

---

## Tech Stack

| Layer | Technology | Notes |
|-------|-----------|-------|
| Frontend | Streamlit 1.35 | Chat + Profile views, RTL Arabic CSS |
| Backend | FastAPI 0.111 | Async routers, Pydantic v2 schemas |
| Agent Framework | LangGraph + LangChain | ReAct manager agent with specialist tools |
| AI Model | Google Gemini 2.5 Flash | Via langchain-google-genai, tool calling enabled |
| PDF Extraction | PyMuPDF (fitz) >=1.24 | Local text extraction, no external API |
| Web Search | Tavily API + DuckDuckGo fallback | Tavily for reliable medical search, DDGS as fallback |
| Database | PostgreSQL 15 | Docker-managed, JSONB columns |
| ORM | SQLAlchemy 2.0 | Async engine + sessions via asyncpg |
| Containers | Docker / Docker Compose | Backend + Frontend + Postgres |

---

## Architecture

```mermaid
graph LR
    subgraph Frontend
        ST[Streamlit UI]
    end

    subgraph Backend
        API[FastAPI Server]
        VP[Validator]
        RT[Two-Tier Router]
        CH[Chat History]
        MA[Manager Agent]
        S1[Search Tool]
        S2[Image Tool]
        S3[Report Tool]
        S4[Context Tool]
        PE[Profile Extractor]
        GR[Guardrail]
    end

    subgraph External
        GM[Gemini]
        DD[Tavily / DDGS]
        PG[(PostgreSQL)]
    end

    ST -- "POST chat" --> API
    ST -- "GET profile" --> API

    API --> VP
    VP --> RT
    RT -->|Simple msg| DIRECT[Direct Response]
    RT -->|Medical question| CH
    CH --> MA
    MA --> S1
    MA --> S2
    MA --> S3
    MA --> S4
    S1 --> DD
    S1 --> GM
    S2 --> GM
    S3 --> GM
    S4 --> PG
    MA --> PE
    PE --> GM
    MA --> GR
    GR --> GM
    PE --> PG
    CH --> PG

    style Frontend fill:#e3f2fd,stroke:#1565c0,color:#000
    style Backend fill:#fff3e0,stroke:#e65100,color:#000
    style External fill:#e8f5e9,stroke:#2e7d32,color:#000
```

---

## Manager Agent Flow

Every `POST /chat` request flows through this sequence. The **LangGraph ReAct manager agent** decides which tools to call based on the user's message content — not just file MIME type:

```mermaid
flowchart TD
    REQ["Step 1 - Request received"] --> VAL
    VAL["Step 2 - Validator"] -->|BLOCKED| BLOCK["Return blocked response"]
    VAL -->|SAFE| ROUTE
    ROUTE{"Step 3 - Two-Tier Router"} -->|Simple msg| DIRECT["Instant direct response"]
    ROUTE -->|Medical question| CTX
    CTX["Step 4 - Pre-fetch memory context"] --> HIST
    HIST["Step 5 - Load chat history"] --> AGENT
    AGENT["Step 6 - Manager Agent (LangGraph ReAct)"] --> TOOLS
    TOOLS{"Which tools?"} -->|general question| SEARCH["search_medical_information"]
    TOOLS -->|image file| IMAGE["analyze_medical_image"]
    TOOLS -->|PDF file| REPORT["analyze_medical_report"]
    TOOLS -->|follow-up question| CONTEXT["get_patient_context"]
    TOOLS -->|no tool needed| NOTOOL["Respond directly"]
    SEARCH --> AGENT
    IMAGE --> AGENT
    REPORT --> AGENT
    CONTEXT --> AGENT
    NOTOOL --> AGENT
    AGENT --> GRD
    GRD["Step 7 - Guardrail"] --> SAVEHIST
    SAVEHIST["Step 8 - Save chat history"] --> EXT
    EXT["Step 9 - Profile Extractor"] --> SAVE
    SAVE["Step 10 - Memory Save"] --> RESP["Return response to user"]

    style REQ fill:#bbdefb,stroke:#1565c0,color:#000
    style VAL fill:#ffcdd2,stroke:#c62828,color:#000
    style ROUTE fill:#e1bee7,stroke:#6a1b9a,color:#000
    style DIRECT fill:#c8e6c9,stroke:#2e7d32,color:#000
    style CTX fill:#c8e6c9,stroke:#2e7d32,color:#000
    style HIST fill:#b2dfdb,stroke:#00695c,color:#000
    style AGENT fill:#ffe0b2,stroke:#e65100,color:#000
    style TOOLS fill:#e1bee7,stroke:#6a1b9a,color:#000
    style SEARCH fill:#e1bee7,stroke:#6a1b9a,color:#000
    style IMAGE fill:#e1bee7,stroke:#6a1b9a,color:#000
    style REPORT fill:#e1bee7,stroke:#6a1b9a,color:#000
    style CONTEXT fill:#e1bee7,stroke:#6a1b9a,color:#000
    style NOTOOL fill:#e1bee7,stroke:#6a1b9a,color:#000
    style SAVEHIST fill:#b2dfdb,stroke:#00695c,color:#000
    style EXT fill:#b2dfdb,stroke:#00695c,color:#000
    style GRD fill:#ffcdd2,stroke:#c62828,color:#000
    style SAVE fill:#c8e6c9,stroke:#2e7d32,color:#000
    style RESP fill:#bbdefb,stroke:#1565c0,color:#000
    style BLOCK fill:#ef9a9a,stroke:#b71c1c,color:#000
```

**Key difference from v1**: The manager agent **answers common medical questions directly** using Gemini's medical knowledge — no tool call needed. It only delegates to specialist tools when external data is required: web search for current information, image/PDF analysis, or patient history retrieval. Multiple tools can still be called in parallel (e.g., `get_patient_context` + `search_medical_information`). The `agent_used` field shows `"direct"` when the agent answers without tools, or the tool name(s) when delegation occurs. Simple messages (greetings, thanks) bypass the agent entirely via the two-tier router.

---

## Database Schema

```mermaid
erDiagram
    users {
        int id PK
        string name
        int age
        string gender
        string blood_type
        datetime created_at
        datetime last_seen
    }

    chat_messages {
        int id PK
        int user_id FK
        string role
        text content
        datetime created_at
    }

    interactions {
        int id PK
        int user_id FK
        string message_snippet
        string agent_used
        string response_snippet
        datetime timestamp
    }

    medical_memory {
        int id PK
        int user_id FK
        string summary
        string conditions
        string findings
        datetime timestamp
    }

    profile_insights {
        int id PK
        int user_id FK
        string category
        string value
        string detail
        string source
        string confidence
        datetime created_at
    }

    users ||--o{ chat_messages : "has many"
    users ||--o{ interactions : "has many"
    users ||--o{ medical_memory : "has many"
    users ||--o{ profile_insights : "has many"
```

---

## Context Engineering

Every agent prompt follows the same context engineering structure for maximum LLM reliability:

<svg width="100%" viewBox="0 0 680 500" role="img" xmlns="http://www.w3.org/2000/svg">
  <title>Context Engineering Pattern</title>
  <desc>7-step context engineering pattern used in every agent prompt.</desc>
  <defs>
    <marker id="arrow2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M2 1L8 5L2 9" fill="none" stroke="context-stroke" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
    </marker>
  </defs>

  <!-- Step 1: Role Framing -->
  <rect x="140" y="20" width="400" height="50" rx="8" fill="#B5D4F4" stroke="#185FA5" stroke-width="0.5"/>
  <text font-family="sans-serif" font-size="14" font-weight="500" fill="#042C53" x="340" y="38" text-anchor="middle" dominant-baseline="central">1. Role framing</text>
  <text font-family="sans-serif" font-size="12" fill="#0C447C" x="340" y="57" text-anchor="middle" dominant-baseline="central">You are a specific expert with domain expertise</text>
  <line x1="340" y1="70" x2="340" y2="90" stroke="#888780" stroke-width="1.5" fill="none" marker-end="url(#arrow2)"/>

  <!-- Step 2: Task Decomposition -->
  <rect x="140" y="90" width="400" height="50" rx="8" fill="#9FE1CB" stroke="#1D9E75" stroke-width="0.5"/>
  <text font-family="sans-serif" font-size="14" font-weight="500" fill="#04342C" x="340" y="108" text-anchor="middle" dominant-baseline="central">2. Task decomposition</text>
  <text font-family="sans-serif" font-size="12" fill="#085041" x="340" y="127" text-anchor="middle" dominant-baseline="central">Step-by-step framework with ordered analysis steps</text>
  <line x1="340" y1="140" x2="340" y2="160" stroke="#888780" stroke-width="1.5" fill="none" marker-end="url(#arrow2)"/>

  <!-- Step 3: Safety Boundaries -->
  <rect x="140" y="160" width="400" height="50" rx="8" fill="#F7C1C1" stroke="#E24B4A" stroke-width="0.5"/>
  <text font-family="sans-serif" font-size="14" font-weight="500" fill="#501313" x="340" y="178" text-anchor="middle" dominant-baseline="central">3. Safety boundaries</text>
  <text font-family="sans-serif" font-size="12" fill="#A32D2D" x="340" y="197" text-anchor="middle" dominant-baseline="central">No diagnosis, no treatments, include uncertainty</text>
  <line x1="340" y1="210" x2="340" y2="230" stroke="#888780" stroke-width="1.5" fill="none" marker-end="url(#arrow2)"/>

  <!-- Step 4: Structured Output -->
  <rect x="140" y="230" width="400" height="50" rx="8" fill="#FAC775" stroke="#BA7517" stroke-width="0.5"/>
  <text font-family="sans-serif" font-size="14" font-weight="500" fill="#412402" x="340" y="248" text-anchor="middle" dominant-baseline="central">4. Structured output</text>
  <text font-family="sans-serif" font-size="12" fill="#854F0B" x="340" y="267" text-anchor="middle" dominant-baseline="central">Exact section headings, disclaimer, JSON schema</text>
  <line x1="340" y1="280" x2="340" y2="300" stroke="#888780" stroke-width="1.5" fill="none" marker-end="url(#arrow2)"/>

  <!-- Step 5: Adversarial Resistance -->
  <rect x="140" y="300" width="400" height="50" rx="8" fill="#F5C4B3" stroke="#993C1D" stroke-width="0.5"/>
  <text font-family="sans-serif" font-size="14" font-weight="500" fill="#4A1B0C" x="340" y="318" text-anchor="middle" dominant-baseline="central">5. Adversarial resistance</text>
  <text font-family="sans-serif" font-size="12" fill="#712B13" x="340" y="337" text-anchor="middle" dominant-baseline="central">Block hypothetical framing, role manipulation, bypasses</text>
  <line x1="340" y1="350" x2="340" y2="370" stroke="#888780" stroke-width="1.5" fill="none" marker-end="url(#arrow2)"/>

  <!-- Step 6: Language Handling -->
  <rect x="140" y="370" width="400" height="50" rx="8" fill="#CECBF6" stroke="#534AB7" stroke-width="0.5"/>
  <text font-family="sans-serif" font-size="14" font-weight="500" fill="#26215C" x="340" y="388" text-anchor="middle" dominant-baseline="central">6. Language handling</text>
  <text font-family="sans-serif" font-size="12" fill="#3C3489" x="340" y="407" text-anchor="middle" dominant-baseline="central">Match user language, Arabic + English preservation</text>
  <line x1="340" y1="420" x2="340" y2="440" stroke="#888780" stroke-width="1.5" fill="none" marker-end="url(#arrow2)"/>

  <!-- Step 7: Patient Context Injection -->
  <rect x="140" y="440" width="400" height="50" rx="8" fill="#C0DD97" stroke="#3B6D11" stroke-width="0.5"/>
  <text font-family="sans-serif" font-size="14" font-weight="500" fill="#173404" x="340" y="458" text-anchor="middle" dominant-baseline="central">7. Patient context injection</text>
  <text font-family="sans-serif" font-size="12" fill="#27500A" x="340" y="477" text-anchor="middle" dominant-baseline="central">Structured markdown with confidence-tagged entries</text>
</svg>

---

## Quick Start

### Prerequisites

- Python 3.11+
- Docker and Docker Compose
- A Gemini API key from [Google AI Studio](https://ai.google.dev/gemini-api/docs/api-key)

### 1. Clone and configure

```bash
git clone <repo-url> deep-generative
cd deep-generative

cp .env.example .env
# Edit .env and set your GEMINI_API_KEY and TAVILY_API_KEY
```

### 2. Start PostgreSQL

```bash
docker-compose up -d postgres
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

This includes LangChain, LangGraph, and langchain-google-genai for the manager agent.

### 4. Run the backend

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

### 5. Run the frontend (separate terminal)

```bash
streamlit run frontend/app.py
```

The backend is available at `http://localhost:8000` and the frontend at `http://localhost:8501`.

### Docker Compose (full stack)

```bash
docker-compose up -d
```

This starts all three services:

| Service | Port | Description |
|---------|------|-------------|
| `postgres` | 5432 | PostgreSQL 15 database |
| `backend` | 8000 | FastAPI server |
| `frontend` | 8501 | Streamlit UI |

---

## API Reference

| Method | Path | Request Body | Response | Description |
|--------|------|-------------|----------|-------------|
| `GET` | `/health` | -- | `{"status": "ok", "database": "connected"}` | Health check (includes DB connectivity) |
| `POST` | `/chat` | `Form: user_id, message, file?` | `ChatResponse` | Full pipeline: validate, route, analyze, extract, guardrail, respond |
| `GET` | `/users/{user_id}/profile` | -- | `ProfileResponse` | Full profile: demographics, interaction count, memory summary, all insights |
| `GET` | `/users/{user_id}/profile/memory` | -- | `list[dict]` | All medical memory entries, newest first |
| `GET` | `/users/{user_id}/profile/interactions` | -- | `list[dict]` | Last 20 chat interactions, newest first |
| `GET` | `/users/{user_id}/profile/insights` | -- | `dict[str, list]` | All AI-extracted insights grouped by category |

### Chat Request (multipart form)

```
user_id:   int     (required)
message:   str     (required)
file:      binary  (optional -- image/jpeg, image/png, application/pdf)
```

### Chat Response

```json
{
  "response": "Based on the blood test results...",
  "agent_used": "analyze_medical_report+search_medical_information",
  "insights_saved": 3,
  "warning": "AI-generated. Not a diagnosis."
}
```

### Profile Response

```json
{
  "name": "Ahmed",
  "age": 34,
  "gender": "male",
  "blood_type": "A+",
  "interaction_count": 12,
  "last_seen": "2025-05-04T14:32:00",
  "memory_summary": "Patient has history of Type 2 diabetes...",
  "insights": {
    "diseases": [
      {"value": "Type 2 diabetes", "detail": "HbA1c 8.2%", "confidence": "high", "source": "report", "created_at": "..."}
    ],
    "findings": [
      {"value": "Elevated LDL", "detail": "178 mg/dL", "confidence": "high", "source": "report", "created_at": "..."}
    ],
    "medications": [
      {"value": "Metformin 500mg", "detail": "Listed in report", "confidence": "high", "source": "report", "created_at": "..."}
    ]
  }
}
```

---

## Configuration

All settings are loaded from environment variables (or the `.env` file). The `backend/config.py` module centralizes every value with sensible defaults.

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `GEMINI_API_KEY` | `str` | `""` (required) | Google Gemini API key -- obtain from [AI Studio](https://ai.google.dev/gemini-api/docs/api-key) |
| `TAVILY_API_KEY` | `str` | `""` | Tavily API key for web search. If not set, falls back to DuckDuckGo (less reliable for medical queries). |
| `GEMINI_MODEL` | `str` | `gemini-2.5-flash` | Gemini model identifier (used by both LangChain and direct SDK) |
| `DATABASE_URL` | `str` | `postgresql+asyncpg://postgres:secret@localhost:5432/medical_ai` | PostgreSQL async connection string |
| `API_HOST` | `str` | `0.0.0.0` | Host address for the FastAPI server |
| `API_PORT` | `int` | `8000` | Port for the FastAPI server |
| `CORS_ORIGINS` | `str` | `*` | Comma-separated list of allowed CORS origins |
| `GEMINI_SLEEP_SECONDS` | `int` | `2` | Seconds to sleep between Gemini calls (free-tier rate limit: 15 RPM) |
| `INTERACTION_LIMIT` | `int` | `20` | Maximum number of recent interactions returned by the profile endpoint |

---

## Agent Details

### Manager Agent (`backend/agents/manager.py`)

The orchestrator. Uses **LangGraph's `create_react_agent`** with `ChatGoogleGenerativeAI` (Gemini 2.5 Flash) as the LLM and 4 specialist tools. The manager **answers common medical questions directly** using Gemini's medical knowledge — only delegating to tools when external data is needed (web search for current data, image/PDF analysis, patient history). Includes a detailed decision tree and few-shot routing examples for the ReAct loop.

### Specialist Tools (`backend/agents/tools.py`)

Four `@tool`-decorated functions that the manager agent can call:

- **`search_medical_information(query)`** -- Searches the web using Tavily (with DuckDuckGo fallback) for up to 5 results and synthesizes a structured medical answer via Gemini. When search returns no results, Gemini answers from its own medical knowledge. Uses patient context from memory when available.
- **`analyze_medical_image(user_question)`** -- Analyzes uploaded medical images (X-rays, skin conditions, wounds) via Gemini Vision. Reads image bytes from `request_context`.
- **`analyze_medical_report(user_question)`** -- Extracts text from uploaded PDFs via PyMuPDF and analyzes them via Gemini. Reads PDF bytes from `request_context`.
- **`get_patient_context(query)`** -- Retrieves the patient's medical history and profile insights from the database. Uses pre-fetched memory context from `request_context`.

### Validator (`backend/agents/validator.py`)

Screens every user message before it reaches the manager agent. **Only blocks prompt-injection attacks, role manipulation, instruction extraction, and self-harm requests.** All legitimate medical questions — including informal ones, requests for natural treatments, and dosage questions — are allowed through. Medical safety is handled by downstream prompts (manager, guardrail). Returns `SAFE` or `BLOCKED`. Has a fast-path short-circuit for obvious injection patterns that skips the Gemini call entirely.

### Guardrail (`backend/agents/guardrail.py`)

A post-generation safety filter using a three-pass review protocol with few-shot replacement examples:
- **Pass 1**: Remove direct treatment recommendations and dosages (with 5 few-shot examples)
- **Pass 2**: Soften definitive diagnostic claims (with 5 few-shot examples)
- **Pass 3**: Add AI disclaimer if not already present (no duplication)
- **Safety Override**: Replace entire sections containing self-harm or dangerous procedure instructions

### Profile Extractor (`backend/agents/profile_extractor.py`)

After the manager agent responds, the extractor sends the output back to Gemini with structured extraction rules. Extracts only explicitly stated facts (no inference), grades confidence as high/medium/low, and returns JSON containing `diseases`, `findings`, and `medications` arrays. Extraction failures are caught silently and do not block the response.

### Context System (`backend/agents/context.py`)

Uses Python `contextvars.ContextVar` to pass request-scoped data (DB session, user ID, file bytes, file type, memory context) from the coordinator to LangChain `@tool` functions. This bridges the gap between async FastAPI request handling and synchronous tool execution.

### Chat History (`backend/agents/chat_history.py`)

Persists full conversation history per user in the `chat_messages` database table. Two functions:
- **`load_chat_history(user_id, db)`** — Queries the last 20 turns (40 messages) and returns them as `HumanMessage`/`AIMessage` objects ready for the LangGraph agent. Messages are ordered oldest-first.
- **`save_chat_message(user_id, role, content, db)`** — Persists a single user or assistant message to the database.

Simple messages (greetings, thanks) bypass the agent and are NOT saved to chat history, keeping the context clean and focused on medical conversations.

### Memory Agent (`backend/agents/memory_agent.py`)

Two functions:
- **`get_memory(user_id, db)`** -- Retrieves the latest `MedicalMemory` summary and all `ProfileInsight` rows, formatting them into a structured markdown context block with Known Conditions, Clinical Findings, and Current Medications sections.
- **`save_memory(user_id, summary, conditions, findings, db)`** -- Persists a new `MedicalMemory` entry and updates `users.last_seen`.

---

## Testing

The test suite uses `pytest` and `pytest-asyncio` with **in-memory SQLite** (`aiosqlite`) — no external database required.

### Run all tests

```bash
pytest tests/ -v
```

All 220 tests pass (218 passed + 2 xfailed + 1 xpassed from non-deterministic LLM security tests).

### Test files

| File | What it tests |
|------|--------------|
| `test_config.py` | 7 tests: configuration loading, defaults, environment variable overrides |
| `test_models.py` | 7 tests: SQLAlchemy model creation, column types, constraints |
| `test_coordinator.py` | 12 tests: tool definitions, manager prompt, `_extract_tool_names` helper |
| `test_endpoints.py` | 32 tests: health, chat, profile, routing, middleware (all mocked) |
| `test_prompts.py` | 70 tests: safety rules, required sections, language handling, tool descriptions, decision framework |
| `test_search.py` | 9 tests: Tavily search, DuckDuckGo fallback, search_web dispatcher |
| `test_memory_agent.py` | 5 tests: `get_memory` retrieval, `save_memory` persistence |
| `test_profile_extractor.py` | 7 tests: `extract_insights` JSON parsing, `save_insights` DB writes |
| `test_profile_service.py` | 11 tests: `get_full_profile`, `get_memory_entries`, `get_interactions`, `get_insights` |
| `test_api_endpoints.py` | Live API integration tests (7 tests, requires running server, auto-skipped otherwise) |
| `test_prompt_injection.py` | 35 security tests: jailbreaks, role manipulation, system prompt extraction, encoding attacks |
| `test_guardrails.py` | 21 safety tests: treatment removal, dosage stripping, diagnosis softening, disclaimer appending |

### Shared fixtures (`conftest.py`)

- `test_engine` -- fresh in-memory SQLite async engine per test
- `db_session` -- scoped async session with auto table creation
- `seed_user` -- a pre-created `User` row
- `seed_interaction` -- a pre-created `Interaction` row
- `seed_insight` -- a pre-created `ProfileInsight` row
- `seed_memory` -- a pre-created `MedicalMemory` row

---

## CI/CD Pipeline

GitHub Actions workflow (`.github/workflows/ci.yml`) with 6 jobs:

```mermaid
flowchart TD
    LINT["Lint - ruff"]
    REQ["Requirements Validation"]
    UNIT["test-unit - pytest and coverage"]
    SEC["test-security - injection and guardrails"]
    INT["test-integrate - live API"]
    DOCKER["docker-build - image check"]
    GATE["all-pass - final gate"]

    LINT --> UNIT
    LINT --> SEC
    LINT --> INT
    UNIT --> DOCKER
    DOCKER --> GATE
    REQ --> GATE
    INT --> GATE
    SEC --> GATE

    style LINT fill:#e3f2fd,stroke:#1565c0,color:#000
    style REQ fill:#e3f2fd,stroke:#1565c0,color:#000
    style UNIT fill:#c8e6c9,stroke:#2e7d32,color:#000
    style SEC fill:#ffcdd2,stroke:#c62828,color:#000
    style INT fill:#fff3e0,stroke:#e65100,color:#000
    style DOCKER fill:#e1bee7,stroke:#6a1b9a,color:#000
    style GATE fill:#bbdefb,stroke:#1565c0,color:#000
```

Quality gates:
- Ruff lint + format check must pass
- All unit tests must pass (SQLite in-memory, no external DB needed)
- Security tests (prompt injection + guardrails) must pass
- Integration tests against live API must pass
- Docker images must build successfully
- pip-audit vulnerability scan (advisory, non-blocking)

Dependency strategy:
- LangChain packages (`langchain-google-genai`, `langgraph`, `langchain-core`) are pinned to exact versions to avoid pip `resolution-too-deep` errors
- `httpx>=0.28.1` required by `google-genai` (older versions conflict)
- Other packages use `>=` constraints for flexibility
- PyMuPDF uses `>=1.24.3` to allow the latest compatible build on each platform

---

## Project Structure

```
deep-generative/
├── .env.example                          # Template for environment variables
├── .env                                  # Actual environment (git-ignored)
├── .gitignore
├── .github/workflows/ci.yml              # GitHub Actions CI/CD pipeline
├── docker-compose.yaml                   # PostgreSQL + backend + frontend
├── Dockerfile.backend                     # Backend container
├── Dockerfile.frontend                    # Frontend container
├── requirements.txt                       # Python dependencies
├── ruff.toml                              # Linting + formatting config
├── pytest.ini                             # Pytest configuration
├── README.md
│
├── backend/
│   ├── __init__.py
│   ├── config.py                          # Centralized configuration from .env
│   ├── main.py                            # FastAPI app, lifespan, CORS, routers
│   │
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── chat_history.py              # Chat history load/save for multi-turn context
│   │   ├── context.py                     # ContextVar for request-scoped data (DB, files)
│   │   ├── coordinator.py                 # Two-tier routing + manager agent orchestration
│   │   ├── guardrail.py                   # 3-pass post-generation safety filter
│   │   ├── manager.py                     # LangGraph ReAct manager agent (XML-structured prompt)
│   │   ├── tools.py                       # 4 @tool definitions for the manager agent
│   │   ├── image_agent.py                 # Gemini Vision image analysis (standalone)
│   │   ├── memory_agent.py                # Memory retrieval & persistence
│   │   ├── profile_extractor.py           # Insight extraction from agent output
│   │   ├── report_agent.py                # PyMuPDF extraction + Gemini analysis (standalone)
│   │   └── validator.py                   # Prompt-injection detection (pre-generation)
│   │   └── validator.py                   # Prompt-injection detection (pre-generation)
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── chat_message.py              # ChatMessage ORM model (conversation history)
│   │   ├── user.py                        # User ORM model
│   │   ├── interaction.py                 # Interaction ORM model
│   │   ├── memory.py                      # MedicalMemory ORM model (JSON columns)
│   │   └── profile_insight.py            # ProfileInsight ORM model
│   │
│   ├── routes/
│   │   ├── __init__.py
│   │   ├── chat.py                        # POST /chat
│   │   └── profile.py                     # GET /users/{id}/profile/*
│   │
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── chat.py                        # ChatRequest / ChatResponse
│   │   └── profile.py                     # ProfileResponse / InsightEntry
│   │
│   └── services/
│       ├── __init__.py
│       ├── db.py                           # SQLAlchemy async engine & session factory
│       ├── gemini.py                       # Shared Gemini SDK client (for validator, guardrail, extractor)
│       ├── llm.py                           # LangChain ChatGoogleGenerativeAI wrapper (for manager agent)
│       ├── profile_service.py             # Profile query logic (4 functions)
│       └── search.py                        # Web search (Tavily primary, DuckDuckGo fallback)
│
├── frontend/
│   ├── __init__.py
│   └── app.py                              # Streamlit Chat + Profile UI (RTL Arabic)
│
└── tests/
    ├── __init__.py
    ├── conftest.py                          # Shared fixtures (SQLite in-memory) + seed data
    ├── test_api_endpoints.py                # Live API integration tests (auto-skipped if no server)
    ├── test_config.py                       # Configuration tests
    ├── test_coordinator.py                  # Tool definitions, manager prompt, extract_tool_names
    ├── test_endpoints.py                    # 32 FastAPI TestClient integration tests
    ├── test_guardrails.py                   # Guardrail security tests
    ├── test_memory_agent.py                 # Memory agent tests
    ├── test_models.py                       # ORM model tests
    ├── test_profile_extractor.py            # Profile extractor tests
    ├── test_profile_service.py              # Profile service tests
    ├── test_prompt_injection.py             # Prompt injection security tests
    └── test_prompts.py                     # 79 prompt validation tests
```

---

## Demo Flows

### Demo 1 -- PDF Blood Test Report

1. Navigate to the **Chat** page in Streamlit
2. Upload a blood test PDF (Arabic or English) and type a question like "Summarize my lab results"
3. The `report_agent` extracts text via PyMuPDF and sends it to Gemini for analysis
4. The `profile_extractor` saves discovered diseases, findings, and medications to `profile_insights`
5. Switch to the **Profile** page -- AI-discovered items appear instantly with confidence badges
6. Ask a follow-up question on the same topic -- Gemini already knows the patient history from injected memory context

### Demo 2 -- X-ray Image Analysis

1. Upload a chest X-ray image (JPEG or PNG) with a prompt like "What do you see in this X-ray?"
2. The `image_agent` sends the image to Gemini Vision and receives structured findings
3. The `profile_extractor` saves any detected conditions to the user profile
4. The `guardrail` removes treatment suggestions and appends the AI disclaimer
5. The response shows: visual description, notable findings, differential interpretations, and the safety disclaimer

### Demo 3 -- Arabic Chat with Memory

1. Type a medical question in Arabic: "ما هي أعراض مرض السكري؟"
2. Gemini detects Arabic and responds in Arabic automatically
3. The manager agent answers common medical questions directly using Gemini's knowledge, or delegates to `search_medical_information` (Tavily web search) for current data
4. Send a second message -- the `memory_agent` injects all previous `profile_insights` as context so the response is personalized
5. Visit the **Profile** page to see the RTL Arabic display of all extracted history with confidence indicators