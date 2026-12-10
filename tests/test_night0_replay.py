"""
Night 0 Verbatim Replay Test.

Loads contest_docs/Night_Watch_Night_0.json and replays every delivery
against POST /decide, respecting out-of-order waves.

Asserts EVERY delivery matches:
- Exact HTTP status
- Exact decision, reason_codes, matched_rules, actions
- Exact balance_after (when present)
- Exact facts dict (every key and value identical, including strict bool vs int types)
- Non-empty string explanation on money events
"""

import asyncio
import json
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app, get_session_manager
from app.schemas import MONEY_EVENT_TYPES


NIGHT_0_PATH = Path(__file__).resolve().parent.parent / "contest_docs" / "Night_Watch_Night_0.json"


def _assert_strict_facts_equal(actual: dict, expected: dict) -> None:
    assert set(actual.keys()) == set(expected.keys()), (
        f"facts keys mismatch: actual={sorted(actual.keys())}, expected={sorted(expected.keys())}"
    )
    for k, exp_v in expected.items():
        act_v = actual[k]
        assert type(act_v) is type(exp_v), (
            f"facts[{k!r}] type mismatch: actual={type(act_v).__name__}({act_v!r}), "
            f"expected={type(exp_v).__name__}({exp_v!r})"
        )
        assert act_v == exp_v, f"facts[{k!r}] value mismatch: actual={act_v!r}, expected={exp_v!r}"


def _assert_delivery_matches(resp, delivery: dict) -> None:
    expected_status = delivery["status"]
    expected_body = delivery["body"]
    event_type = delivery["event"]["type"]

    assert resp.status_code == expected_status, (
        f"seq={delivery['event']['seq']} status={resp.status_code} body={resp.text}"
    )
    actual = resp.json()

    assert actual["decision"] == expected_body["decision"]
    assert actual["reason_codes"] == expected_body["reason_codes"]
    assert actual["matched_rules"] == expected_body["matched_rules"]
    assert actual["actions"] == expected_body["actions"]

    if "balance_after" in expected_body:
        assert actual.get("balance_after") == expected_body["balance_after"]

    if "facts" in expected_body:
        assert "facts" in actual
        _assert_strict_facts_equal(actual["facts"], expected_body["facts"])

    if event_type in MONEY_EVENT_TYPES:
        assert isinstance(actual.get("explanation"), str) and len(actual["explanation"].strip()) > 0


@pytest.mark.asyncio
async def test_night0_replay():
    """Replay Night_Watch_Night_0.json verbatim against POST /decide."""
    get_session_manager()._sessions.clear()

    with NIGHT_0_PATH.open("r", encoding="utf-8") as f:
        night_data = json.load(f)

    deliveries = night_data["deliveries"]
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        i = 0
        while i < len(deliveries):
            d = deliveries[i]
            if d.get("wave") == "ooo":
                # Collect contiguous out-of-order block
                block_id = d.get("block")
                ooo_group = []
                while i < len(deliveries) and deliveries[i].get("wave") == "ooo" and deliveries[i].get("block") == block_id:
                    ooo_group.append(deliveries[i])
                    i += 1

                # Order by waves spec (e.g. [4, 3])
                by_seq = {item["event"]["seq"]: item for item in ooo_group}
                order = None
                for w in night_data.get("waves", []):
                    if w.get("kind") == "ooo" and set(w.get("order", [])) == set(by_seq.keys()):
                        order = w["order"]
                        break
                if order is None:
                    order = [item["event"]["seq"] for item in ooo_group]

                async def _send_staggered(seq_num: int, delay_s: float):
                    if delay_s > 0:
                        await asyncio.sleep(delay_s)
                    resp = await client.post("/decide", json=by_seq[seq_num]["event"])
                    return seq_num, resp

                tasks = [
                    asyncio.create_task(_send_staggered(seq_num, idx * 0.05))
                    for idx, seq_num in enumerate(order)
                ]
                results = await asyncio.gather(*tasks)
                for seq_num, resp in results:
                    _assert_delivery_matches(resp, by_seq[seq_num])
            else:
                resp = await client.post("/decide", json=d["event"])
                _assert_delivery_matches(resp, d)
                i += 1

        # Verify idempotent duplicate replay of seq=6 returns identical response
        seq6_delivery = next(x for x in deliveries if x["event"]["seq"] == 6)
        dup_resp = await client.post("/decide", json=seq6_delivery["event"])
        _assert_delivery_matches(dup_resp, seq6_delivery)
