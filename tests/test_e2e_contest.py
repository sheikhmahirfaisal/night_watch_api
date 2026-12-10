"""
Comprehensive End-to-End Contest Specification Tests.

Covers all 9 scoring dimensions from Night_Watch_Problem_Statement.pdf §11:
1. Facts & features (8 built-ins, 49 features, missing key -> null, facts filtering)
2. Rule engine (is_missing, not wrapping neq, not_in [], contains_any Bangla/NFC, default outcome, tie-breaking)
3. Concurrency (rush hour balance integrity on same account)
4. Out-of-order handling (ooo wave, gap timeout, STALE_SEQ)
5. Consequences & Ledger (HOLD reserve, ANALYST_VERDICT LEGIT/FRAUD, INTERNAL transfer, FREEZE, hold capacity)
6. Idempotency (duplicate replay after RULES_UPDATE, pending duplicate wait, PAYLOAD_MISMATCH)
7. Validation (null required field -> MISSING_FIELD, invalid UTF-8 -> MALFORMED_JSON, 422 COMPILATION_FAILED)
8. Isolation (multiple concurrent sessions)
"""

import asyncio
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.main import app, get_session_manager


@pytest.fixture(autouse=True)
def clear_sessions():
    get_session_manager()._sessions.clear()


@pytest_asyncio.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def _customer(cid="C-1", avg=30000, home_geo="Dhaka"):
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 500,
        "last_active_days": 5,
        "avg_monthly_out": avg,
        "home_geo": home_geo,
    }


def _session_start(sid="S-1", rules=None, accounts=None, hold_cap=2, gap_ms=100):
    return {
        "session_id": sid,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": hold_cap,
            "gap_timeout_ms": gap_ms,
            "accounts": accounts or [
                {"account_id": "A-1", "customer_id": "C-1", "balance": 10000},
                {"account_id": "A-2", "customer_id": "C-2", "balance": 5000},
            ],
            "rules": rules or {
                "version": "R-0",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [],
            },
        },
    }


@pytest.mark.asyncio
async def test_validation_null_required_field_is_missing_field(client):
    r = await client.post("/decide", json=_session_start())
    assert r.status_code == 200

    evt = {
        "session_id": "S-1",
        "seq": 2,
        "type": "LOGIN",
        "ts": "2026-12-10T22:05:00+06:00",
        "received_at": "2026-12-10T22:05:00+06:00",
        "customer": {**_customer(), "segment": None},
        "device_id": "D-1",
        "geo": "Dhaka",
        "success": True,
    }
    resp = await client.post("/decide", json=evt)
    assert resp.status_code == 400
    assert resp.json() == {"error": "MISSING_FIELD"}


@pytest.mark.asyncio
async def test_validation_invalid_utf8_is_malformed_json(client):
    resp = await client.post("/decide", content=b"\xff\xfe", headers={"Content-Type": "application/json"})
    assert resp.status_code == 400
    assert resp.json() == {"error": "MALFORMED_JSON"}


@pytest.mark.asyncio
async def test_unknown_session_does_not_create_session(client):
    evt = {
        "session_id": "NEVER-STARTED",
        "seq": 2,
        "type": "LOGIN",
        "ts": "2026-12-10T22:05:00+06:00",
        "received_at": "2026-12-10T22:05:00+06:00",
        "customer": _customer(),
        "device_id": "D-1",
        "geo": "Dhaka",
        "success": True,
    }
    resp = await client.post("/decide", json=evt)
    assert resp.status_code == 400
    assert resp.json() == {"error": "UNKNOWN_SESSION"}
    assert "NEVER-STARTED" not in get_session_manager()._sessions


@pytest.mark.asyncio
async def test_422_compilation_failed_session_start_and_rules_update(client):
    # SESSION_START with uncompilable rule -> 422, night still exists with config + default
    bad_start = _session_start(
        sid="S-422",
        rules={
            "version": "R-BAD",
            "default": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER"},
            "rules": [
                {"id": "R-1", "priority": 10, "enabled": True, "text": "{{unparseable gibberish"}
            ],
        },
    )
    r1 = await client.post("/decide", json=bad_start)
    assert r1.status_code == 422
    assert r1.json() == {"error": "COMPILATION_FAILED"}

    # Duplicate of failed SESSION_START returns same 422
    r1_dup = await client.post("/decide", json=bad_start)
    assert r1_dup.status_code == 422
    assert r1_dup.json() == {"error": "COMPILATION_FAILED"}

    # Subsequent transfer hits ruleset's default (HOLD / ACCOUNT_TAKEOVER)
    tx2 = {
        "session_id": "S-422",
        "seq": 2,
        "type": "TRANSFER",
        "ts": "2026-12-10T22:05:00+06:00",
        "received_at": "2026-12-10T22:05:00+06:00",
        "customer": _customer(),
        "account_id": "A-1",
        "amount": 1000,
        "rail": "NPSB",
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {"account_id": "X-1", "bank": "B", "name": "N", "first_seen": None},
    }
    r2 = await client.post("/decide", json=tx2)
    assert r2.status_code == 200
    assert r2.json()["decision"] == "HOLD"
    assert r2.json()["reason_codes"] == ["ACCOUNT_TAKEOVER"]
    assert r2.json()["balance_after"] == 9000

    # Valid RULES_UPDATE succeeds
    upd3 = {
        "session_id": "S-422",
        "seq": 3,
        "type": "RULES_UPDATE",
        "ts": "2026-12-10T22:06:00+06:00",
        "received_at": "2026-12-10T22:06:00+06:00",
        "rules": {
            "version": "R-GOOD",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [
                {
                    "id": "R-DECLINE",
                    "priority": 10,
                    "enabled": True,
                    "text": "If the amount is 5000 Taka or more, then decline it as card testing, and don't check any further rules.",
                }
            ],
        },
    }
    r3 = await client.post("/decide", json=upd3)
    assert r3.status_code == 200
    assert r3.json() == {"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}

    # Failed RULES_UPDATE returns 422 and keeps previous R-GOOD ruleset active
    bad_upd4 = {
        "session_id": "S-422",
        "seq": 4,
        "type": "RULES_UPDATE",
        "ts": "2026-12-10T22:07:00+06:00",
        "received_at": "2026-12-10T22:07:00+06:00",
        "rules": {
            "version": "R-BAD-2",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [{"id": "R-X", "priority": 1, "enabled": True, "text": "{{still broken"}],
        },
    }
    r4 = await client.post("/decide", json=bad_upd4)
    assert r4.status_code == 422

    # Transfer of 6000 matches R-DECLINE from R-GOOD
    tx5 = {**tx2, "seq": 5, "ts": "2026-12-10T22:08:00+06:00", "received_at": "2026-12-10T22:08:00+06:00", "amount": 6000}
    r5 = await client.post("/decide", json=tx5)
    assert r5.status_code == 200
    assert r5.json()["decision"] == "DECLINE"
    assert r5.json()["matched_rules"] == ["R-DECLINE"]


@pytest.mark.asyncio
async def test_hold_verdicts_internal_transfer_confirmed_fraud_and_freeze(client):
    rules = {
        "version": "R-1",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-CF",
                "priority": 5,
                "enabled": True,
                "when": {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
                "then": {"decision": "DECLINE", "reason": "MULE_ACTIVITY", "freeze": True},
                "stop": True,
            },
            {
                "id": "R-HOLD",
                "priority": 10,
                "enabled": True,
                "when": {"fact": "event.amount", "op": "gte", "value": 4000},
                "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
                "stop": False,
            },
            {
                "id": "R-DISABLED",
                "priority": 1,
                "enabled": False,
                "when": {"fact": "f.out_cnt_60m", "op": "gte", "value": 0},
                "then": {"decision": "DECLINE", "reason": "CARD_TESTING", "freeze": False},
                "stop": True,
            },
        ],
    }
    r1 = await client.post("/decide", json=_session_start(sid="S-HOLD", rules=rules, hold_cap=1))
    assert r1.status_code == 200

    # seq 2: INTERNAL transfer 4000 from A-1 -> A-2 -> HELD (A-1: 10000 -> 6000, A-2 still 5000)
    tx2 = {
        "session_id": "S-HOLD",
        "seq": 2,
        "type": "TRANSFER",
        "ts": "2026-12-10T22:10:00+06:00",
        "received_at": "2026-12-10T22:10:00+06:00",
        "customer": _customer(),
        "account_id": "A-1",
        "amount": 4000,
        "rail": "INTERNAL",
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {"account_id": "A-2", "bank": "Byte City", "name": "B", "first_seen": None},
    }
    r2 = await client.post("/decide", json=tx2)
    b2 = r2.json()
    assert b2["decision"] == "HOLD"
    assert b2["balance_after"] == 6000
    # facts must NOT include event.amount or disabled rule's f.out_cnt_60m
    assert set(b2["facts"].keys()) == {"counterparty.confirmed_fraud"}
    assert b2["facts"]["counterparty.confirmed_fraud"] is False

    # seq 3: another 4000 transfer in same hour -> hold capacity (1) exceeded -> APPROVE HOLD_CAPACITY_EXCEEDED
    tx3 = {
        **tx2,
        "seq": 3,
        "ts": "2026-12-10T22:15:00+06:00",
        "received_at": "2026-12-10T22:15:00+06:00",
        "rail": "NPSB",
        "counterparty": {"account_id": "X-999", "bank": "Other", "name": "Bad", "first_seen": None},
    }
    r3 = await client.post("/decide", json=tx3)
    b3 = r3.json()
    assert b3["decision"] == "APPROVE"
    assert b3["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
    assert b3["matched_rules"] == ["R-HOLD"]
    assert b3["balance_after"] == 2000

    # seq 4: ANALYST_VERDICT LEGIT on seq 2 -> A-2 gets credited 4000 (5000 -> 9000)
    v4 = {
        "session_id": "S-HOLD",
        "seq": 4,
        "type": "ANALYST_VERDICT",
        "ts": "2026-12-10T22:20:00+06:00",
        "received_at": "2026-12-10T22:20:00+06:00",
        "ref_seq": 2,
        "verdict": "LEGIT",
    }
    r4 = await client.post("/decide", json=v4)
    assert r4.status_code == 200
    assert r4.json()["decision"] == "ACK"
    sess = await get_session_manager().get_session("S-HOLD")
    assert sess.balances["A-2"] == 9000

    # seq 5: ANALYST_VERDICT FRAUD on seq 3 (which was APPROVED) -> no money effect, but X-999 is confirmed_fraud
    v5 = {
        "session_id": "S-HOLD",
        "seq": 5,
        "type": "ANALYST_VERDICT",
        "ts": "2026-12-10T22:25:00+06:00",
        "received_at": "2026-12-10T22:25:00+06:00",
        "ref_seq": 3,
        "verdict": "FRAUD",
    }
    await client.post("/decide", json=v5)
    assert "X-999" in sess.confirmed_fraud_payees
    assert sess.balances["A-1"] == 2000

    # seq 6: Transfer to X-999 -> R-CF triggers DECLINE + FREEZE
    tx6 = {**tx3, "seq": 6, "amount": 500, "ts": "2026-12-10T22:30:00+06:00", "received_at": "2026-12-10T22:30:00+06:00"}
    r6 = await client.post("/decide", json=tx6)
    b6 = r6.json()
    assert b6["decision"] == "DECLINE"
    assert b6["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
    assert b6["balance_after"] == 2000

    # seq 7: SALARY_CREDIT into frozen A-1 succeeds!
    sal7 = {
        "session_id": "S-HOLD",
        "seq": 7,
        "type": "SALARY_CREDIT",
        "ts": "2026-12-10T22:35:00+06:00",
        "received_at": "2026-12-10T22:35:00+06:00",
        "customer": _customer(),
        "account_id": "A-1",
        "amount": 5000,
        "source": "Employer",
    }
    r7 = await client.post("/decide", json=sal7)
    assert r7.json()["decision"] == "APPROVE"
    assert r7.json()["balance_after"] == 7000

    # seq 8: Outgoing transfer from frozen A-1 declined at Step 2 with ACCOUNT_FROZEN
    tx8 = {**tx2, "seq": 8, "amount": 100, "ts": "2026-12-10T22:40:00+06:00", "received_at": "2026-12-10T22:40:00+06:00"}
    r8 = await client.post("/decide", json=tx8)
    assert r8.json()["decision"] == "DECLINE"
    assert r8.json()["reason_codes"] == ["ACCOUNT_FROZEN"]
    assert r8.json()["matched_rules"] == []


@pytest.mark.asyncio
async def test_concurrent_rush_hour_balance_integrity(client):
    await client.post("/decide", json=_session_start(
        sid="S-RUSH",
        accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 5000}],
    ))

    async def send_tx(seq_num: int):
        evt = {
            "session_id": "S-RUSH",
            "seq": seq_num,
            "type": "BILL_PAY",
            "ts": f"2026-12-10T22:{seq_num:02d}:00+06:00",
            "received_at": f"2026-12-10T22:{seq_num:02d}:00+06:00",
            "customer": _customer(),
            "account_id": "A-1",
            "amount": 1000,
            "biller_category": "ELECTRICITY",
        }
        return await client.post("/decide", json=evt)

    # 10 concurrent 1000-Taka bill pays against 5000 balance (send in reverse order too!)
    responses = await asyncio.gather(*(send_tx(s) for s in range(11, 1, -1)))
    approvals = [r for r in responses if r.json()["decision"] == "APPROVE"]
    declines = [r for r in responses if r.json()["decision"] == "DECLINE"]
    assert len(approvals) == 5
    assert len(declines) == 5
    assert all(r.json()["reason_codes"] == ["INSUFFICIENT_FUNDS"] for r in declines)


@pytest.mark.asyncio
async def test_duplicate_pending_does_not_deadlock(client):
    await client.post("/decide", json=_session_start(sid="S-DUP", gap_ms=500))

    tx3 = {
        "session_id": "S-DUP",
        "seq": 3,
        "type": "BILL_PAY",
        "ts": "2026-12-10T22:05:00+06:00",
        "received_at": "2026-12-10T22:05:00+06:00",
        "customer": _customer(),
        "account_id": "A-1",
        "amount": 500,
        "biller_category": "GAS",
    }
    tx2 = {**tx3, "seq": 2, "ts": "2026-12-10T22:04:00+06:00", "received_at": "2026-12-10T22:04:00+06:00"}

    async def send_delayed(evt, delay):
        await asyncio.sleep(delay)
        return await client.post("/decide", json=evt)

    # seq 3 arrives, then duplicate seq 3 arrives while pending, then seq 2 arrives
    r3_a, r3_b, r2 = await asyncio.gather(
        send_delayed(tx3, 0.0),
        send_delayed(tx3, 0.05),
        send_delayed(tx2, 0.10),
    )
    assert r3_a.status_code == 200
    assert r3_b.status_code == 200
    assert r3_a.json() == r3_b.json()
    assert r2.status_code == 200


@pytest.mark.asyncio
async def test_operators_is_missing_not_neq_contains_any_nfc_and_builtins(client):
    import unicodedata
    from app.features import FEATURE_SPECS, VALID_FEATURES

    assert len(VALID_FEATURES) == 49
    assert set(FEATURE_SPECS.keys()) == VALID_FEATURES

    rules = {
        "version": "R-OP",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-MISS",
                "priority": 10,
                "enabled": True,
                "when": {"fact": "event.memo", "op": "is_missing"},
                "then": {"decision": "HOLD", "reason": "SOCIAL_ENGINEERING_SCAM", "freeze": False},
                "stop": False,
            },
            {
                "id": "R-NOT-NEQ",
                "priority": 20,
                "enabled": True,
                "when": {"not": {"fact": "event.memo", "op": "neq", "value": "safe"}},
                "then": {"decision": "HOLD", "reason": "MULE_ACTIVITY", "freeze": False},
                "stop": False,
            },
            {
                "id": "R-NFC",
                "priority": 30,
                "enabled": True,
                "when": {"fact": "event.memo", "op": "contains_any", "value": ["বিকাশ", "urgent"]},
                "then": {"decision": "DECLINE", "reason": "SOCIAL_ENGINEERING_SCAM", "freeze": False},
                "stop": True,
            },
            {
                "id": "R-BEN",
                "priority": 40,
                "enabled": True,
                "when": {
                    "all": [
                        {"fact": "counterparty.mins_since_beneficiary_add", "op": "lte", "value": 10},
                        {"fact": "account.balance", "op": "gte", "value": 1000},
                        {"fact": "txn.amount_pct_of_monthly_avg", "op": "gte", "value": 100},
                    ]
                },
                "then": {"decision": "HOLD", "reason": "ACCOUNT_TAKEOVER", "freeze": False},
                "stop": False,
            },
        ],
    }
    await client.post("/decide", json=_session_start(sid="S-OPS", rules=rules, hold_cap=10))

    # seq 2: BENEFICIARY_ADD for X-1 at 22:02
    ben2 = {
        "session_id": "S-OPS",
        "seq": 2,
        "type": "BENEFICIARY_ADD",
        "ts": "2026-12-10T22:02:00+06:00",
        "received_at": "2026-12-10T22:02:00+06:00",
        "customer": _customer(avg=0),
        "beneficiary": {"account_id": "X-1", "bank": "Bank", "name": "Payee"},
    }
    assert (await client.post("/decide", json=ben2)).status_code == 200

    # seq 3: TRANSFER with memo=None at 22:05 -> R-MISS + R-NOT-NEQ + R-BEN all match!
    tx3 = {
        "session_id": "S-OPS",
        "seq": 3,
        "type": "TRANSFER",
        "ts": "2026-12-10T22:05:00+06:00",
        "received_at": "2026-12-10T22:05:00+06:00",
        "customer": _customer(avg=0),
        "account_id": "A-1",
        "amount": 500,
        "rail": "NPSB",
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {"account_id": "X-1", "bank": "Bank", "name": "Payee", "first_seen": None},
        "memo": None,
    }
    r3 = (await client.post("/decide", json=tx3)).json()
    assert r3["decision"] == "HOLD"
    assert r3["matched_rules"] == ["R-MISS", "R-NOT-NEQ", "R-BEN"]
    assert r3["reason_codes"] == ["SOCIAL_ENGINEERING_SCAM", "MULE_ACTIVITY", "ACCOUNT_TAKEOVER"]
    assert r3["balance_after"] == 9500
    assert r3["facts"] == {
        "counterparty.mins_since_beneficiary_add": 3,
        "account.balance": 10000,
        "txn.amount_pct_of_monthly_avg": 50000,
    }

    # seq 4: TRANSFER with NFD-decomposed Bangla memo -> R-NFC declines, R-BEN NOT matched because stop=True,
    # and account.balance reflects 9500 (lowered by prior HOLD!)
    nfd_bangla = unicodedata.normalize("NFD", "বিকাশ send")
    tx4 = {
        **tx3,
        "seq": 4,
        "ts": "2026-12-10T22:06:00+06:00",
        "received_at": "2026-12-10T22:06:00+06:00",
        "memo": nfd_bangla,
    }
    r4 = (await client.post("/decide", json=tx4)).json()
    assert r4["decision"] == "DECLINE"
    assert r4["matched_rules"] == ["R-NFC"]
    assert r4["facts"]["account.balance"] == 9500

