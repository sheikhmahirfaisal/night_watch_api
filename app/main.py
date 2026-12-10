import json
from typing import Any, Dict

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from app.session_manager import session_manager
from app.schemas import validate_payload, canonical_json


app = FastAPI(title="Night Watch Fraud Rule Engine", version="1.0.0")


# ──────────────────────────────────────────────────────────────────────
# Global error handlers - ensure consistent error format
# ──────────────────────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all for any unhandled exceptions."""
    return JSONResponse(
        status_code=500,
        content={"error": "INTERNAL_ERROR"}
    )


# ──────────────────────────────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health() -> Dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/decide")
async def decide(request: Request) -> Response:
    """
    Main decision endpoint.
    Parses raw request body manually for full error control.
    """
    # Read raw body
    body_bytes = await request.body()

    # Parse JSON manually
    try:
        payload = json.loads(body_bytes.decode("utf-8"))
    except json.JSONDecodeError:
        return JSONResponse(
            status_code=400,
            content={"error": "MALFORMED_JSON"}
        )

    # Top-level must be a JSON object (dict)
    if not isinstance(payload, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "MALFORMED_JSON"}
        )

    # Validate payload
    validation_err = validate_payload(payload)
    if validation_err:
        # Parse error code (may contain field name after colon)
        code = validation_err.split(":")[0] if ":" in validation_err else validation_err
        return JSONResponse(
            status_code=400,
            content={"error": code}
        )

    # Process through session manager (handles sequencing, duplicates, etc.)
    session_id = payload["session_id"]
    status_code, response_body = await session_manager.process_event(session_id, payload)

    return JSONResponse(
        status_code=status_code,
        content=response_body
    )


# ──────────────────────────────────────────────────────────────────────
# For testing: expose session manager
# ──────────────────────────────────────────────────────────────────────

def get_session_manager():
    """Expose session manager for testing."""
    return session_manager