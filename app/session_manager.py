import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from app.schemas import canonical_json, check_money_event_accounts, validate_payload
from app.engine import NightWatchEngine, process_analyst_verdict


@dataclass
class SessionState:
    """Per-session state for the sequencer."""
    next_seq: int = 1
    responses: Dict[int, Tuple[int, dict, str]] = field(default_factory=dict)  # seq -> (status, body, canonical_payload)
    pending: Dict[int, Tuple[str, asyncio.Future]] = field(default_factory=dict)  # seq -> (canonical_payload, future)
    gap_deadlines: Dict[int, float] = field(default_factory=dict)  # seq -> deadline timestamp
    config: Optional[dict] = None
    valid_account_ids: set = field(default_factory=set)
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)

    # Money session state
    balances: Dict[str, int] = field(default_factory=dict)  # account_id -> balance
    frozen_accounts: set = field(default_factory=set)  # set of frozen account_id
    holds_per_hour: Dict[Tuple[int, int, int, int], int] = field(default_factory=dict)  # bucket -> count
    open_holds: Dict[int, dict] = field(default_factory=dict)  # seq -> hold info
    events_by_seq: Dict[int, dict] = field(default_factory=dict)  # seq -> event payload
    confirmed_fraud_payees: set = field(default_factory=set)  # counterparty account_ids confirmed as fraud
    history: list = field(default_factory=list)  # list of processed event dicts


class SessionManager:
    """
    Manages isolated per-session state and async out-of-order event sequencing.
    """

    def __init__(self):
        self._sessions: Dict[str, SessionState] = {}
        self._lock = asyncio.Lock()  # protects session dict

    async def get_or_create_session(self, session_id: str) -> SessionState:
        """Get existing session or create new one."""
        async with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = SessionState()
            return self._sessions[session_id]

    async def process_event(self, session_id: str, payload: dict) -> Tuple[int, dict]:
        """
        Process an event for a session with full sequencing logic.
        Returns (status_code, response_body).
        """
        session = await self.get_or_create_session(session_id)

        # Store event for ANALYST_VERDICT reference
        session.events_by_seq[payload["seq"]] = payload

        # Validate payload first (before acquiring condition)
        validation_err = validate_payload(payload)
        if validation_err:
            return self._error_response(validation_err)

        seq = payload["seq"]
        type_val = payload["type"]
        canonical = canonical_json(payload)

        async with session.cond:
            # Check if already processed
            if seq in session.responses:
                stored_status, stored_body, stored_canonical = session.responses[seq]
                if stored_canonical == canonical:
                    return stored_status, stored_body
                else:
                    return 409, {"error": "PAYLOAD_MISMATCH"}

            # Check if already pending
            if seq in session.pending:
                pending_canonical, fut = session.pending[seq]
                if pending_canonical != canonical:
                    return 409, {"error": "PAYLOAD_MISMATCH"}
                # Wait for the existing future to complete
                try:
                    result = await fut
                    return result
                except Exception:
                    # If future failed, clean up and re-process
                    session.pending.pop(seq, None)
                    # Fall through to re-process

            # Check for stale sequence
            if seq < session.next_seq:
                return 409, {"error": "STALE_SEQ"}

            # Check account validity for money events
            if session.config is not None:
                account_err = check_money_event_accounts(payload, session.valid_account_ids)
                if account_err:
                    return self._error_response(account_err)

            # Handle out-of-order: seq > next_seq
            if seq > session.next_seq:
                # Register as pending
                fut = asyncio.get_event_loop().create_future()
                session.pending[seq] = (canonical, fut)

                # Wait for our turn
                while session.next_seq < seq:
                    # Check if current next_seq has a deadline
                    current_seq = session.next_seq
                    deadline = session.gap_deadlines.get(current_seq)

                    if deadline is None:
                        # Set deadline for this missing sequence
                        gap_timeout_s = session.config.get("gap_timeout_ms", 0) / 1000.0 if session.config else 0
                        deadline = time.monotonic() + gap_timeout_s
                        session.gap_deadlines[current_seq] = deadline

                    # Wait with timeout
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        # Timeout expired - skip the gap
                        await self._skip_gap(session)
                        continue

                    try:
                        await asyncio.wait_for(session.cond.wait(), timeout=remaining)
                    except asyncio.TimeoutError:
                        # Check if we should skip the gap
                        if session.next_seq < seq and session.next_seq in session.gap_deadlines:
                            if time.monotonic() >= session.gap_deadlines[session.next_seq]:
                                await self._skip_gap(session)
                                continue
                        # Otherwise loop and wait again

                # Our turn now - remove from pending
                session.pending.pop(seq, None)

            # Process the event (now we have the lock and it's our turn)
            status, body = await self._process_event_sync(session, payload)

            # Store response
            session.responses[seq] = (status, body, canonical)

            # Advance next_seq
            session.next_seq = seq + 1

            # Clean up gap deadline for this seq
            session.gap_deadlines.pop(seq, None)

            # Notify all waiters
            session.cond.notify_all()

            return status, body

    async def _skip_gap(self, session: SessionState) -> None:
        """Skip a gap in the sequence due to timeout."""
        missing_seq = session.next_seq

        # Find the next pending sequence
        pending_seqs = [s for s in session.pending.keys() if s > missing_seq]
        if pending_seqs:
            session.next_seq = min(pending_seqs)
        else:
            # No more pending, just advance by 1
            session.next_seq = missing_seq + 1

        # Clean up deadline
        session.gap_deadlines.pop(missing_seq, None)

        # Notify all waiters that sequence advanced
        session.cond.notify_all()

    async def _process_event_sync(self, session: SessionState, payload: dict) -> Tuple[int, dict]:
        """
        Process event synchronously (already holding session.cond).
        Returns (status_code, response_body).
        """
        type_val = payload["type"]

        # SESSION_START: initialize session config
        if type_val == "SESSION_START":
            config = payload["config"]
            session.config = config
            session.valid_account_ids = {acc["account_id"] for acc in config["accounts"]}
            # Initialize money session state
            session.balances = {}
            session.frozen_accounts = set()
            session.holds_per_hour = {}
            session.open_holds = {}
            session.confirmed_fraud_payees = set()
            # Rules compilation happens in engine (Step 3)
            # For Step 1-2, just acknowledge
            return 200, {"status": "session_started"}

        # SESSION_END: mark session complete
        if type_val == "SESSION_END":
            # Append to history
            session.history.append({
                "type": payload["type"],
                "seq": payload["seq"],
            })
            return 200, {"status": "session_ended"}

        # RULES_UPDATE: update rules
        if type_val == "RULES_UPDATE":
            # Rules compilation placeholder
            session.history.append({
                "type": event_val,
                "seq": payload["seq"],
            })
            return 200, {"status": "rules_updated"}

        # For all other events, ensure session has been started
        if session.config is None:
            return 400, {"error": "UNKNOWN_SESSION"}

        # Check event type and route accordingly
        event_type = payload.get("type", "")

        # Non-money events
        non_money_types = {
            "SESSION_START", "SESSION_END", "RULES_UPDATE",
            "LOGIN", "DEVICE_CHANGE", "SIM_SWAP", "PASSWORD_RESET",
            "BENEFICIARY_ADD", "ANALYST_VERDICT"
        }

        if event_type in non_money_types:
            # Use NightWatchEngine for side-effect processing
            from app.engine import NightWatchEngine
            engine = NightWatchEngine(session)
            result = engine.process_non_money_event(event_type)

            # Store in events_by_seq for ANALYST_VERDICT reference
            session.events_by_seq[payload["seq"]] = payload

            # Append to history
            session.history.append({
                "type": event_type,
                "seq": payload["seq"],
            })

            return result.get("status", 200), {"status": result.get("decision", "ACK")}

        # Money events: TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY, SALARY_CREDIT, REMITTANCE_IN
        if event_type in ("TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY", "SALARY_CREDIT", "REMITTANCE_IN"):
            # Use the full 7-step pipeline
            from app.engine import NightWatchEngine
            engine = NightWatchEngine(session)

            # Run the pipeline
            result = engine.run_pipeline(payload, [])  # enabled_rules will come from ruleset

            # Append to history (already done inside run_pipeline)
            # But also store here for consistency
            session.history.append({
                "type": event_type,
                "seq": payload["seq"],
                "account_id": payload.get("account_id", ""),
                "amount": payload.get("amount", 0),
                "decision": result.get("decision"),
            })

            return result.get("status", 200), result

        # Fallback
        return 200, {"status": "accepted"}

    def _error_response(self, error_code: str) -> Tuple[int, dict]:
        """Convert error code to (status, body)."""
        # Map error codes to HTTP status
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
        status = status_map.get(error_code, 400)
        # Extract just the code part for error response
        code = error_code.split(":")[0] if ":" in error_code else error_code
        return status, {"error": code}


# Global session manager instance
session_manager = SessionManager()