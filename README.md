# Night Watch Real-Time Banking Fraud Rule Engine

Production-ready Python 3.11+ FastAPI backend for the "Night Watch" real-time banking fraud rule engine.

## Architecture Overview
- **Async Single-Worker Per-Session Sequencer**: Isolates state per `session_id`, uses `asyncio.Condition` for out-of-order sequencing, gap timeouts, duplicate detection (`PAYLOAD_MISMATCH`), and stale sequence handling (`STALE_SEQ`).
- **Hybrid Rule Compiler**: Translates natural English rules into executable ASTs via LLM (with configurable providers: Gemini, Groq, OpenAI, OpenRouter) and a robust deterministic fallback parser.
- **7-Step Bank Decision Pipeline**: Handles money-in credits, frozen account checks, insufficient funds, priority rule evaluation, hold capacity enforcement, account freezing, and money ledger application.

## Tech Stack
- Python 3.11+
- FastAPI & Uvicorn (ASGI server)
- httpx (async HTTP client)
- Pydantic & Pytest

## Setup & Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run tests:
   ```bash
   pytest -v
   ```
3. Start server locally:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
   ```

## Environment Variables
- `LLM_PROVIDER`: `"gemini"` | `"openai"` | `"groq"` | `"openrouter"`
- API Keys: `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`
- `PORT`: Server port (default 8000)

## Contest Documentation
The `contest_docs/` folder contains:
- `Night_Watch_Night_0.json`
- `Night_Watch_Problem_Statement.pdf`
- `Night_Watch_Rule_Language.pdf`
