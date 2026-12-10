import asyncio
import json
import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport

from app.main import app, get_session_manager


# ──────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def clear_sessions():
    """Clear all sessions before each test."""
    get_session_manager()._sessions.clear()


@pytest_asyncio.fixture
async def client():
    """Create async HTTP client for testing."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


# ──────────────────────────────────────────────────────────────────────
# Helper functions
# ──────────────────────────────────────────────────────────────────────

def base_envelope(session_id: str, seq: int, event_type: str) -> dict:
    return {
        "session_id": session_id,
        "seq": seq,
        "type": event_type,
        "ts": "2024-01-15T10:00:00+06:00",
        "received_at": "2024-01-15T10:00:01+06:00",
    }


def valid_customer() -> dict:
    return {
        "id": "CUST001",
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 365,
        "last_active_days": 0,
        "avg_monthly_out": 50000,
        "home_geo": "DHAKA",
    }


def valid_config() -> dict:
    return {
        "night_start": "2024-01-15T00:00:00+06:00",
        "night_end": "2024-01-15T06:00:00+06:00",
        "hold_capacity_per_hour": 10,
        "gap_timeout_ms": 100,
        "accounts": [
            {"account_id": "ACC001", "customer_id": "CUST001", "balance": 1000000},
            {"account_id": "ACC002", "customer_id": "CUST002", "balance": 500000},
        ],
        "rules": {
            "version": "1.0",
            "rules": []
        }
    }


def session_start_event(session_id: str, seq: int = 1) -> dict:
    event = base_envelope(session_id, seq, "SESSION_START")
    event["config"] = valid_config()
    return event


def login_event(session_id: str, seq: int) -> dict:
    event = base_envelope(session_id, seq, "LOGIN")
    event.update({
        "customer": valid_customer(),
        "device_id": "DEVICE001",
        "geo": "DHAKA",
        "success": True,
    })
    return event


def transfer_event(session_id: str, seq: int, amount: int = 10000) -> dict:
    event = base_envelope(session_id, seq, "TRANSFER")
    event.update({
        "customer": valid_customer(),
        "account_id": "ACC001",
        "amount": amount,
        "rail": "NPSB",
        "device_id": "DEVICE001",
        "geo": "DHAKA",
        "counterparty": {
            "account_id": "EXT001",
            "bank": "OTHER_BANK",
            "name": "John Doe",
            "first_seen": "2024-01-01",
        },
    })
    return event


# ──────────────────────────────────────────────────────────────────────
# Health endpoint tests
# ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_health_endpoint(client):
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# ──────────────────────────────────────────────────────────────────────
# 400 Error code tests
# ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_malformed_json(client):
    response = await client.post("/decide", content=b"not json", headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    assert response.json() == {"error": "MALFORMED_JSON"}


@pytest.mark.asyncio
async def test_malformed_json_not_object(client):
    response = await client.post("/decide", content=b"[1, 2, 3]", headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    assert response.json() == {"error": "MALFORMED_JSON"}


@pytest.mark.asyncio
async def test_missing_field(client):
    event = base_envelope("session1", 1, "SESSION_START")
    # Missing config
    response = await client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": "MISSING_FIELD"}


@pytest.mark.asyncio
async def test_missing_envelope_field(client):
    event = base_envelope("session1", 1, "SESSION_START")
    event.pop("seq")
    response = await client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": "MISSING_FIELD"}


@pytest.mark.asyncio
async def test_invalid_seq_zero(client):
    event = base_envelope("session1", 0, "SESSION_START")
    event["config"] = valid_config()
    response = await client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": "INVALID_FIELD"}


@pytest.mark.asyncio
async def test_invalid_seq_bool(client):
    """Bool is not an int - strict typing check."""
    event = base_envelope("session1", True, "SESSION_START")
    event["config"] = valid_config()
    response = await client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": "INVALID_FIELD"}


@pytest.mark.asyncio
async def test_invalid_timestamp_format(client):
    event = session_start_event("session1")
    event["ts"] = "2024-01-15 10:00:00"
    response = await client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": "INVALID_FIELD"}


@pytest.mark.asyncio
async def test_invalid_timestamp_value(client):
    event = session_start_event("session1")
    event["ts"] = "2024-02-30T10:00:00+06:00"  # Invalid date
    response = await client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": "INVALID_FIELD"}


@pytest.mark.asyncio
async def test_invalid_amount_zero(client):
    await client.post("/decide", json=session_start_event("session1"))
    event = transfer_event("session1", 2, amount=0)
    response = await client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": "INVALID_FIELD"}


@pytest.mark.asyncio
async def test_invalid_amount_bool(client):
    """Bool is not an int for amount."""
    await client.post("/decide", json=session_start_event("session1"))
    event = transfer_event("session1", 2)
    event["amount"] = True
    response = await client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": "INVALID_FIELD"}


@pytest.mark.asyncio
async def test_invalid_rail(client):
    await client.post("/decide", json=session_start_event("session1"))
    event = transfer_event("session1", 2)
    event["rail"] = "INVALID_RAIL"
    response = await client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": "INVALID_FIELD"}


@pytest.mark.asyncio
async def test_invalid_segment(client):
    await client.post("/decide", json=session_start_event("session1"))
    event = login_event("session1", 2)
    event["customer"]["segment"] = "INVALID_SEGMENT"
    response = await client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": "INVALID_FIELD"}


@pytest.mark.asyncio
async def test_unknown_type(client):
    event = base_envelope("session1", 1, "INVALID_TYPE")
    response = await client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": "UNKNOWN_TYPE"}


@pytest.mark.asyncio
async def test_unknown_session(client):
    """Non-SESSION_START event before SESSION_START."""
    event = login_event("unknown_session", 1)
    response = await client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": "UNKNOWN_SESSION"}


@pytest.mark.asyncio
async def test_unknown_account(client):
    await client.post("/decide", json=session_start_event("session1"))
    event = transfer_event("session1", 2)
    event["account_id"] = "UNKNOWN_ACC"
    response = await client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": "UNKNOWN_ACCOUNT"}


@pytest.mark.asyncio
async def test_unknown_account_internal_transfer(client):
    """INTERNAL transfer with unknown counterparty account."""
    await client.post("/decide", json=session_start_event("session1"))
    event = transfer_event("session1", 2)
    event["rail"] = "INTERNAL"
    event["counterparty"]["account_id"] = "UNKNOWN_ACC"
    response = await client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": "UNKNOWN_ACCOUNT"}


# ──────────────────────────────────────────────────────────────────────
# Duplicate replay tests
# ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_duplicate_replay(client):
    """Send same event twice, expect same response."""
    event = session_start_event("session1", 1)
    response1 = await client.post("/decide", json=event)
    response2 = await client.post("/decide", json=event)

    assert response1.status_code == 200
    assert response2.status_code == 200
    assert response1.json() == response2.json()


@pytest.mark.asyncio
async def test_duplicate_login_replay(client):
    await client.post("/decide", json=session_start_event("session1", 1))
    event = login_event("session1", 2)
    response1 = await client.post("/decide", json=event)
    response2 = await client.post("/decide", json=event)

    assert response1.status_code == 200
    assert response2.status_code == 200
    assert response1.json() == response2.json()


# ──────────────────────────────────────────────────────────────────────
# PAYLOAD_MISMATCH tests
# ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_payload_mismatch(client):
    """Same seq with different payload."""
    event1 = session_start_event("session1", 1)
    response1 = await client.post("/decide", json=event1)
    assert response1.status_code == 200

    # Send same seq but different config
    event2 = session_start_event("session1", 1)
    event2["config"]["gap_timeout_ms"] = 999  # Different value
    response2 = await client.post("/decide", json=event2)
    assert response2.status_code == 409
    assert response2.json() == {"error": "PAYLOAD_MISMATCH"}


# ──────────────────────────────────────────────────────────────────────
# Out-of-order wave tests
# ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_out_of_order_wave_4_3(client):
    """Send seq 4 and 3 out of order (after 1, 2), they should process in order."""
    await client.post("/decide", json=session_start_event("session1", 1))
    await client.post("/decide", json=login_event("session1", 2))

    # Create events 3 and 4
    event3 = login_event("session1", 3)
    event4 = login_event("session1", 4)

    # Send 4 first, then 3
    async def send_event4():
        return await client.post("/decide", json=event4)

    async def send_event3():
        await asyncio.sleep(0.05)  # Small delay to ensure 4 arrives first
        return await client.post("/decide", json=event3)

    # Run both concurrently
    response4, response3 = await asyncio.gather(send_event4(), send_event3())

    assert response3.status_code == 200
    assert response4.status_code == 200

    # Verify both were processed (next_seq should be 5)
    manager = get_session_manager()
    session = await manager.get_or_create_session("session1")
    assert session.next_seq == 5


@pytest.mark.asyncio
async def test_out_of_order_three_events(client):
    """Send 3, 2, 1 sequence."""
    async def send_seq(seq):
        if seq == 1:
            event = session_start_event("session1", 1)
        else:
            event = login_event("session1", seq)
        return await client.post("/decide", json=event)

    # Send in reverse order concurrently
    tasks = [
        asyncio.create_task(send_seq(3)),
        asyncio.create_task(send_seq(2)),
        asyncio.create_task(send_seq(1)),
    ]
    results = await asyncio.gather(*tasks)

    # All should succeed
    for r in results:
        assert r.status_code == 200


# ──────────────────────────────────────────────────────────────────────
# Gap timeout tests
# ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_gap_timeout_skip(client):
    """Dropped seq should be skipped after gap_timeout_ms."""
    await client.post("/decide", json=session_start_event("session1", 1))

    # Skip seq 2, send seq 3 directly (gap_timeout_ms=100 in config)
    event3 = login_event("session1", 3)

    # This should timeout after 100ms waiting for seq 2, then process seq 3
    response = await client.post("/decide", json=event3)
    assert response.status_code == 200

    # Verify next_seq advanced past 3
    manager = get_session_manager()
    session = await manager.get_or_create_session("session1")
    assert session.next_seq == 4


@pytest.mark.asyncio
async def test_stale_seq_after_gap_timeout(client):
    """Late arrival of skipped seq should return STALE_SEQ."""
    await client.post("/decide", json=session_start_event("session1", 1))

    # Skip seq 2, send seq 3 (will timeout and skip seq 2)
    await client.post("/decide", json=login_event("session1", 3))

    # Now send seq 2 (late) - should get STALE_SEQ
    response = await client.post("/decide", json=login_event("session1", 2))
    assert response.status_code == 409
    assert response.json() == {"error": "STALE_SEQ"}


# ──────────────────────────────────────────────────────────────────────
# Session isolation tests
# ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_session_isolation(client):
    """Events for different sessions should not interfere."""
    # Start two sessions
    await client.post("/decide", json=session_start_event("session1", 1))
    await client.post("/decide", json=session_start_event("session2", 1))

    # Send login to session1 seq 2
    response1 = await client.post("/decide", json=login_event("session1", 2))
    assert response1.status_code == 200

    # Send login to session2 seq 2
    response2 = await client.post("/decide", json=login_event("session2", 2))
    assert response2.status_code == 200

    # Verify independent next_seq
    manager = get_session_manager()
    session1 = await manager.get_or_create_session("session1")
    session2 = await manager.get_or_create_session("session2")

    assert session1.next_seq == 3
    assert session2.next_seq == 3


@pytest.mark.asyncio
async def test_session_isolation_out_of_order(client):
    """Out-of-order in one session doesn't affect another."""
    await client.post("/decide", json=session_start_event("session1", 1))
    await client.post("/decide", json=session_start_event("session2", 1))

    # Send seq 3 to session1 (out of order, will wait for seq 2)
    # Send seq 2 to session2 (in order)
    event_s1_seq3 = login_event("session1", 3)
    event_s2_seq2 = login_event("session2", 2)

    async def send_s1():
        return await client.post("/decide", json=event_s1_seq3)

    async def send_s2_delayed():
        await asyncio.sleep(0.05)
        return await client.post("/decide", json=event_s2_seq2)

    async def send_s1_seq2_delayed():
        await asyncio.sleep(0.1)
        return await client.post("/decide", json=login_event("session1", 2))

    # Launch concurrent requests
    task1 = asyncio.create_task(send_s1())  # seq 3 waits
    task2 = asyncio.create_task(send_s2_delayed())  # seq 2 processes immediately
    task3 = asyncio.create_task(send_s1_seq2_delayed())  # seq 2 for s1 arrives later

    response1, response2, response3 = await asyncio.gather(task1, task2, task3)

    assert response1.status_code == 200
    assert response2.status_code == 200
    assert response3.status_code == 200


# ──────────────────────────────────────────────────────────────────────
# Additional validation tests
# ──────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_extra_fields_ignored(client):
    """Extra unknown fields must be ignored, not rejected."""
    event = session_start_event("session1", 1)
    event["extra_field"] = "should_be_ignored"
    event["nested_extra"] = {"foo": "bar"}

    response = await client.post("/decide", json=event)
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_counterparty_first_seen_null(client):
    """first_seen can be null."""
    await client.post("/decide", json=session_start_event("session1", 1))
    event = transfer_event("session1", 2)
    event["counterparty"]["first_seen"] = None

    response = await client.post("/decide", json=event)
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_counterparty_first_seen_missing_key(client):
    """first_seen key is required (even if null)."""
    await client.post("/decide", json=session_start_event("session1", 1))
    event = transfer_event("session1", 2)
    del event["counterparty"]["first_seen"]

    response = await client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": "MISSING_FIELD"}


@pytest.mark.asyncio
async def test_memo_optional(client):
    """memo is optional for TRANSFER."""
    await client.post("/decide", json=session_start_event("session1", 1))
    event = transfer_event("session1", 2)
    # No memo field
    assert "memo" not in event

    response = await client.post("/decide", json=event)
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_memo_null_allowed(client):
    """memo can be null."""
    await client.post("/decide", json=session_start_event("session1", 1))
    event = transfer_event("session1", 2)
    event["memo"] = None

    response = await client.post("/decide", json=event)
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_success_bool_validation(client):
    """success must be strict bool."""
    await client.post("/decide", json=session_start_event("session1", 1))
    event = login_event("session1", 2)
    event["success"] = 1  # int, not bool

    response = await client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": "INVALID_FIELD"}


@pytest.mark.asyncio
async def test_session_end(client):
    await client.post("/decide", json=session_start_event("session1", 1))
    event = base_envelope("session1", 2, "SESSION_END")
    response = await client.post("/decide", json=event)
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_rules_update(client):
    await client.post("/decide", json=session_start_event("session1", 1))
    event = base_envelope("session1", 2, "RULES_UPDATE")
    event["rules"] = {"version": "2.0", "rules": []}
    response = await client.post("/decide", json=event)
    assert response.status_code == 200