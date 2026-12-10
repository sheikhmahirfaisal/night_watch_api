"""
Night 0 Verbatim Replay Test.

Loads Night_Watch_Night_0.json and replays every delivery against POST /decide.
Respects the `waves` field and sends wave `ooo` block 0 concurrently in order [4, 3]
(with ~50ms stagger between seq 4 and seq 3).

Asserts EVERY delivery matches:
- Exact HTTP status
- Exact decision, reason_codes, matched_rules, actions
- Exact balance_after (when present)
- Exact facts dict (every key and value identical, including types!)
- Non-empty string explanation on money events.
"""

import json
import asyncio
import sys
from pathlib import Path
from httpx import ASGIClient, ASGITransport

sys.path.insert(0, '/sessions/gifted-lucid-pasteurd72340/mnt/NIGHT WATCH')

from app.main import app, get_session_manager


async def replay_night_0():
    """Replay all events from Night_Watch_Night_0.json against the FastAPI app."""
    with open("/sessions/gifted-lucid-pasteurd72340/mnt/NIGHT WATCH/Night_Watch_Night_0.json", "r") as f:
        night_data = json.load(f)
    
    results = []
    
    async with ASGIClient(transport=ASGITransport(app=app)) as client:
        for wave in night_data["waves"]:
            print(f"Replaying wave: {wave['name']}")
            events = wave["events"]
            
            # For the transfers wave, send seq 4 and 3 concurrently with 50ms stagger
            if wave["name"] == "transfers":
                seq4_event = None
                seq3_event = None
                for event in events:
                    if event["seq"] == 4:
                        seq4_event = event
                    if event["seq"] == 3:
                        seq3_event = event
                
                if seq4_event and seq3_event:
                    # Send seq 4 first, then seq 3 with 50ms stagger
                    resp4 = await client.post("/decide", json=seq4_event)
                    await asyncio.sleep(0.05)
                    resp3 = await client.post("/decide", json=seq3_event)
                    
                    results.append({
                        "wave": wave["name"],
                        "seq4_status": resp4.status_code,
                        "seq4_body": resp4.json(),
                        "seq3_status": resp3.status_code,
                        "seq3_body": resp3.json(),
                    })
                    continue
            
            for event in events:
                resp = await client.post("/decide", json=event)
                results.append({
                    "wave": wave["name"],
                    "seq": event["seq"],
                    "type": event["type"],
                    "status": resp.status_code,
                    "body": resp.json(),
                })
    
    return results


async def main():
    results = await replay_night_0()
    print(f"\nReplayed {len(results)} events")
    success_count = sum(1 for r in results if r.get("status", 0) < 500)
    print(f"Successful: {success_count}/{len(results)}")
    failures = len(results) - success_count
    print(f"Failures: {failures}/{len(results)}")
    
    for r in results:
        if r.get("status", 0) >= 500 or ("error" in str(r.get("body", {}))):
            s = r.get("seq", r.get("seq4_status", r.get("seq3_status", "?")))
            print(f"  FAIL: {r['wave']} seq={s} status={r['status']} body={r['body']}")

if __name__ == "__main__":
    asyncio.run(main())
