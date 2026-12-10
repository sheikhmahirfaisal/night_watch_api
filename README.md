# Night Watch — Real-Time Banking Fraud Rule Engine

A Python 3.11+ **FastAPI** backend for **Night Watch** (Byte City AI Hackathon — Mission 01, RUET CSE Fest 2K27).  
It ingests out-of-order, duplicated, and concurrent banking event streams per simulated night (`session_id`), compiles natural-English fraud rules into executable ASTs on the fly, computes real-time built-in facts and sliding-window features in Dhaka time (`UTC+06:00`), and returns synchronous decisions via a strict 7-step banking pipeline.

---

## Key Capabilities

- **Per-Session Async Sequencer (`app/session_manager.py`)**:
  - Isolates state per `session_id` with `asyncio.Condition` locking.
  - Reorders out-of-order events by `seq`, skips dropped sequences after `config.gap_timeout_ms`, enforces idempotent duplicate responses, and rejects mismatched payloads (`409 PAYLOAD_MISMATCH`) or late arrivals (`409 STALE_SEQ`).
- **Strict Payload Validation (`app/main.py`, `app/schemas.py`)**:
  - Validates all 15 event types, strict integer-vs-boolean typing, `YYYY-MM-DDTHH:MM:SS+06:00` timestamps, and `config.accounts` membership (`400 MALFORMED_JSON`, `MISSING_FIELD`, `INVALID_FIELD`, `UNKNOWN_TYPE`, `UNKNOWN_SESSION`, `UNKNOWN_ACCOUNT`).
- **Real-Time Facts & Feature Engine (`app/features.py`)**:
  - Computes all **8 built-in facts** (`account.balance`, `txn.hour`, `txn.geo_is_home`, `txn.amount_pct_of_monthly_avg`, `counterparty.is_new`, `counterparty.first_seen_days`, `counterparty.confirmed_fraud`, `counterparty.mins_since_beneficiary_add`) and all **49 sliding-window / history features (`f.*`)** over Dhaka-time `[t - W, t]` windows.
- **Hybrid Natural-English Rule Compiler (`app/compiler.py`)**:
  - Translates English fraud rules (`SESSION_START` and live `RULES_UPDATE`) using a strict deterministic §1.7 parser paired with batched async LLM compilation (`gemini`, `groq`, `openai`, `openrouter`), per-rule caching, AST validation, and `422 COMPILATION_FAILED` handling.
- **7-Step Bank Decision Pipeline (`app/engine.py`)**:
  - Executes money-in credits (`SALARY_CREDIT`, `REMITTANCE_IN`), frozen account checks (`ACCOUNT_FROZEN`), available balance checks (`INSUFFICIENT_FUNDS`), priority/tie-break rule evaluation, per-hour analyst hold capacity (`HOLD_CAPACITY_EXCEEDED`), account freezing (`FREEZE`), ledger updates, and `ANALYST_VERDICT` resolution (`FRAUD` / `LEGIT`, including `INTERNAL` transfers and `counterparty.confirmed_fraud` propagation).

---

## Tools & Tech Stack

| Category | Tools / Technologies |
| --- | --- |
| **Language & Runtime** | Python 3.11+ |
| **Web Framework & Server** | FastAPI, Uvicorn (`uvicorn[standard]`, single-worker mode for in-memory session state) |
| **HTTP Client & Validation** | HTTPX (`httpx.AsyncClient` & `ASGITransport`), Pydantic |
| **AI / Rule Compilation** | Hybrid deterministic Rule Language §1.7 parser + async LLM providers (Google Gemini, Groq, OpenAI, OpenRouter) |
| **Testing** | Pytest, `pytest-asyncio` |
| **Package & Env Management** | `uv` / `pip` (`requirements.txt`) |
| **Deployment & Containers** | Docker (`Dockerfile`), `Procfile` |
| **Version Control** | Git & GitHub |

---

## Project Structure

```text
night_watch_api/
├── app/
│   ├── main.py              # FastAPI app, GET /health, POST /decide, JSON error handling
│   ├── schemas.py           # Event & sub-object validation, account checks, canonical JSON
│   ├── session_manager.py   # Per-session isolation, OOO sequencing, gap timeouts, idempotency
│   ├── features.py          # 8 built-in facts, 49 f.* features, Dhaka time utilities
│   ├── engine.py            # Rule AST evaluator, 7-step decision pipeline, ANALYST_VERDICT
│   └── compiler.py          # Deterministic §1.7 parser + batched async LLM rule compiler
├── tests/
│   ├── test_night0_replay.py    # Verbatim Night 0 replay test (including OOO wave)
│   ├── test_e2e_contest.py      # End-to-end validation, 422, holds, verdicts, rush hour tests
│   ├── test_step1_sequencer.py  # Sequencer, validation, OOO, gap timeout, isolation tests
│   ├── test_step2_features.py   # Built-in facts, 49 f.* features, Dhaka boundary tests
│   ├── test_step3_engine.py     # Operator semantics, pipeline, analyst verdict tests
│   └── test_step4_compiler.py   # Compiler, type traps, caching, AST validation tests
├── scripts/
│   └── smoke_live.py        # Live HTTP smoke test against a deployed URL
├── contest_docs/
│   ├── Night_Watch_Night_0.json
│   ├── Night_Watch_Problem_Statement.pdf
│   └── Night_Watch_Rule_Language.pdf
├── Dockerfile
├── Procfile
└── requirements.txt
```

---

## API Endpoints

- `GET /health` — Returns `{"status": "ok"}` with HTTP `200`.
- `POST /decide` — Processes one event JSON object synchronously and returns:
  - Money events (`TRANSFER`, `MFS_CASHOUT`, `CARD_TXN`, `BILL_PAY`, `SALARY_CREDIT`, `REMITTANCE_IN`): `decision`, `reason_codes`, `matched_rules`, `actions`, `balance_after`, `facts` (for rule-evaluated events), and `explanation`.
  - Non-money events (`SESSION_START`, `SESSION_END`, `RULES_UPDATE`, `LOGIN`, `DEVICE_CHANGE`, `SIM_SWAP`, `PASSWORD_RESET`, `BENEFICIARY_ADD`, `ANALYST_VERDICT`): `{"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}`.
  - Error responses (`400`, `409`, `422`): `{"error": "<ERROR_CODE>"}`.

---

## Setup & Usage

### 1. Install Dependencies
Using `uv` (recommended) or `pip`:
```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```
Or with standard `pip`:
```bash
pip install -r requirements.txt
```

### 2. Run the Test Suite
```bash
pytest -v
```

### 3. Run the Server Locally
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```
*(Run with `--workers 1` so all requests share in-memory session state.)*

### 4. Run Live Smoke Test
```bash
python scripts/smoke_live.py --url http://127.0.0.1:8000
```

---

## Environment Variables

- `LLM_PROVIDER`: Optional preferred provider (`"gemini"` | `"groq"` | `"openai"` | `"openrouter"`). If unset, auto-detects from whichever API key is set; if no key is set, runs using the deterministic §1.7 parser.
- `LLM_MODEL`: Optional model override for the selected provider.
- Provider API keys: `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`.
- `PORT`: Server port (default `8000`).
