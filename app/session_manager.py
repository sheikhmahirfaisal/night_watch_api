import asyncio
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from app.compiler import CompilationError, compile_ruleset
from app.engine import NightWatchEngine, process_analyst_verdict
from app.schemas import (
    MONEY_EVENT_TYPES,
    canonical_json,
    check_money_event_accounts,
    validate_payload,
)


def _ack_body() -> dict:
    return {
        "decision": "ACK",
        "reason_codes": ["NONE"],
        "matched_rules": [],
        "actions": [],
    }


@dataclass
class SessionState:
    """Per-session isolated state for one simulated night."""
    next_seq: int = 1
    responses: Dict[int, Tuple[int, dict, str]] = field(default_factory=dict)
    pending: Dict[int, Tuple[str, asyncio.Future]] = field(default_factory=dict)
    gap_deadlines: Dict[int, float] = field(default_factory=dict)
    config: Optional[dict] = None
    valid_account_ids: Set[str] = field(default_factory=set)
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)

    # Ruleset & money state
    ruleset: dict = field(default_factory=lambda: {
        "version": "",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [],
    })
    balances: Dict[str, int] = field(default_factory=dict)
    frozen_accounts: Set[str] = field(default_factory=set)
    holds_per_hour: Dict[Tuple[int, int, int, int], int] = field(default_factory=dict)
    open_holds: Dict[int, dict] = field(default_factory=dict)
    events_by_seq: Dict[int, dict] = field(default_factory=dict)
    confirmed_fraud_payees: Set[str] = field(default_factory=set)
    history: List[dict] = field(default_factory=list)


class SessionManager:
    """
    Manages isolated per-session state and async out-of-order event sequencing.
    """

    def __init__(self):
        self._sessions: Dict[str, SessionState] = {}
        self._lock = asyncio.Lock()

    async def get_session(self, session_id: str) -> Optional[SessionState]:
        """Get existing session or None."""
        async with self._lock:
            return self._sessions.get(session_id)

    async def get_or_create_session(self, session_id: str) -> SessionState:
        """Get existing session or create new one."""
        async with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = SessionState()
            return self._sessions[session_id]

    async def process_event(self, session_id: str, payload: dict) -> Tuple[int, dict]:
        """
        Process an event for a session with full validation, deduplication,
        out-of-order sequencing, and gap-timeout handling.
        """
        validation_err = validate_payload(payload)
        if validation_err:
            return self._error_response(validation_err)

        seq = payload["seq"]
        type_val = payload["type"]
        canonical = canonical_json(payload)

        if type_val == "SESSION_START":
            session = await self.get_or_create_session(session_id)
        else:
            session = await self.get_session(session_id)
            if session is None:
                if seq == 1:
                    return 400, {"error": "UNKNOWN_SESSION"}
                # Briefly allow concurrent SESSION_START (seq=1) arriving in the same batch
                for _ in range(5):
                    await asyncio.sleep(0.01)
                    session = await self.get_session(session_id)
                    if session is not None:
                        break
                if session is None:
                    return 400, {"error": "UNKNOWN_SESSION"}

        wait_fut: Optional[asyncio.Future] = None

        async with session.cond:
            # 1. Duplicate / payload mismatch check for already processed seq
            if seq in session.responses:
                stored_status, stored_body, stored_canonical = session.responses[seq]
                if stored_canonical == canonical:
                    return stored_status, stored_body
                return 409, {"error": "PAYLOAD_MISMATCH"}

            # 2. Duplicate / payload mismatch check for currently pending seq
            if seq in session.pending:
                pending_canonical, existing_fut = session.pending[seq]
                if pending_canonical != canonical:
                    return 409, {"error": "PAYLOAD_MISMATCH"}
                wait_fut = existing_fut

        # Wait outside session.cond to avoid deadlocking the condition lock!
        if wait_fut is not None:
            return await asyncio.shield(wait_fut)

        async with session.cond:
            # Re-check after re-acquiring cond
            if seq in session.responses:
                stored_status, stored_body, stored_canonical = session.responses[seq]
                if stored_canonical == canonical:
                    return stored_status, stored_body
                return 409, {"error": "PAYLOAD_MISMATCH"}

            # 3. Stale sequence check
            if seq < session.next_seq:
                return 409, {"error": "STALE_SEQ"}

            # 4. Session must have been initialized by SESSION_START
            if session.config is None and type_val != "SESSION_START":
                return 400, {"error": "UNKNOWN_SESSION"}

            # 5. Account check for money events
            if session.config is not None:
                account_err = check_money_event_accounts(payload, session.valid_account_ids)
                if account_err:
                    return self._error_response(account_err)

            # 6. Out-of-order sequencing (wait until session.next_seq == seq or gap timeout)
            my_fut: Optional[asyncio.Future] = None
            if seq > session.next_seq:
                my_fut = asyncio.get_running_loop().create_future()
                session.pending[seq] = (canonical, my_fut)
                try:
                    while session.next_seq < seq:
                        current_seq = session.next_seq
                        deadline = session.gap_deadlines.get(current_seq)
                        if deadline is None:
                            gap_timeout_s = (
                                session.config.get("gap_timeout_ms", 0) / 1000.0
                                if session.config
                                else 0.0
                            )
                            deadline = time.monotonic() + gap_timeout_s
                            session.gap_deadlines[current_seq] = deadline

                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            await self._skip_gap(session)
                            continue

                        try:
                            await asyncio.wait_for(session.cond.wait(), timeout=remaining)
                        except asyncio.TimeoutError:
                            if (
                                session.next_seq == current_seq
                                and time.monotonic() >= session.gap_deadlines.get(current_seq, 0)
                            ):
                                await self._skip_gap(session)
                except BaseException:
                    session.pending.pop(seq, None)
                    if my_fut is not None and not my_fut.done():
                        my_fut.cancel()
                    raise
                finally:
                    session.pending.pop(seq, None)

            # 7. Process synchronously in seq order
            try:
                status, body = await self._process_event_async(session, payload)
            except BaseException as exc:
                if my_fut is not None and not my_fut.done():
                    my_fut.set_exception(exc)
                session.cond.notify_all()
                raise

            session.responses[seq] = (status, body, canonical)
            session.next_seq = seq + 1
            session.gap_deadlines.pop(seq, None)

            if my_fut is not None and not my_fut.done():
                my_fut.set_result((status, body))

            session.cond.notify_all()
            return status, body

    async def _skip_gap(self, session: SessionState) -> None:
        """Skip a missing sequence number after gap_timeout_ms expires."""
        missing_seq = session.next_seq
        pending_seqs = [s for s in session.pending.keys() if s > missing_seq]
        if pending_seqs:
            session.next_seq = min(pending_seqs)
        else:
            session.next_seq = missing_seq + 1
        session.gap_deadlines.pop(missing_seq, None)
        session.cond.notify_all()

    async def _process_event_async(self, session: SessionState, payload: dict) -> Tuple[int, dict]:
        """Process a single event in strict seq order while holding session.cond."""
        type_val = payload["type"]
        seq = payload["seq"]

        if type_val == "SESSION_START":
            config = payload["config"]
            session.config = config
            session.valid_account_ids = {acc["account_id"] for acc in config["accounts"]}
            session.balances = {
                acc["account_id"]: acc["balance"] for acc in config["accounts"]
            }
            session.frozen_accounts = set()
            session.holds_per_hour = {}
            session.open_holds = {}
            session.confirmed_fraud_payees = set()
            session.history = [payload]
            session.events_by_seq = {seq: payload}

            raw_rules = config.get("rules", {})
            default_obj = raw_rules.get("default") or {"decision": "APPROVE", "reason": "NONE"}
            try:
                session.ruleset = await compile_ruleset(raw_rules)
            except CompilationError:
                session.ruleset = {
                    "version": raw_rules.get("version", ""),
                    "default": {
                        "decision": default_obj.get("decision", "APPROVE"),
                        "reason": default_obj.get("reason", "NONE"),
                    },
                    "rules": [],
                }
                return 422, {"error": "COMPILATION_FAILED"}

            return 200, _ack_body()

        if session.config is None:
            return 400, {"error": "UNKNOWN_SESSION"}

        if type_val == "RULES_UPDATE":
            session.events_by_seq[seq] = payload
            session.history.append(payload)
            try:
                compiled = await compile_ruleset(payload["rules"])
                session.ruleset = compiled
            except CompilationError:
                return 422, {"error": "COMPILATION_FAILED"}
            return 200, _ack_body()

        if type_val == "ANALYST_VERDICT":
            result = process_analyst_verdict(
                session,
                payload["ref_seq"],
                payload["verdict"],
                event=payload,
            )
            return 200, result

        if type_val in ("SESSION_END", "LOGIN", "DEVICE_CHANGE", "SIM_SWAP", "PASSWORD_RESET", "BENEFICIARY_ADD"):
            session.events_by_seq[seq] = payload
            session.history.append(payload)
            return 200, _ack_body()

        if type_val in MONEY_EVENT_TYPES:
            engine = NightWatchEngine(session)
            result = engine.run_pipeline(payload, session.ruleset)
            return 200, result

        return 400, {"error": "UNKNOWN_TYPE"}

    def _error_response(self, error_code: str) -> Tuple[int, dict]:
        """Convert error code to (status, body)."""
        code = error_code.split(":")[0] if ":" in error_code else error_code
        status_map = {
            "MALFORMED_JSON": 400,
            "MISSING_FIELD": 400,
            "INVALID_FIELD": 400,
            "UNKNOWN_TYPE": 400,
            "UNKNOWN_SESSION": 400,
            "UNKNOWN_ACCOUNT": 400,
            "PAYLOAD_MISMATCH": 409,
            "STALE_SEQ": 409,
            "COMPILATION_FAILED": 422,
        }
        status = status_map.get(code, 400)
        return status, {"error": code}


# Global session manager instance
session_manager = SessionManager()
