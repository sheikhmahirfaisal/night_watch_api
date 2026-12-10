import argparse
import json
import httpx
import sys
import time

def main():
    parser = argparse.ArgumentParser(description="Night Watch Live Smoke Test")
    parser.add_argument("--url", required=True, help="Deployed service URL (e.g. https://your-service.onrender.com)")
    args = parser.parse_args()

    url = args.url.rstrip("/")

    print(f"Testing health endpoint at {url}/health...")
    try:
        r = httpx.get(f"{url}/health", timeout=10.0)
        print(f"Health status: {r.status_code}, body: {r.json()}")
        if r.status_code != 200:
            print("Health check failed!")
            sys.exit(1)
    except Exception as e:
        print(f"Health check error: {e}")
        sys.exit(1)

    print(f"\nReplaying Night 0 against {url}/decide...")
    # Load Night 0
    try:
        with open("contest_docs/Night_Watch_Night_0.json", "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Could not load Night_Watch_Night_0.json: {e}")
        sys.exit(1)

    deliveries = data.get("deliveries", [])
    print(f"Found {len(deliveries)} deliveries to replay.")

    success = 0
    for i, delivery in enumerate(deliveries):
        event = delivery["event"]
        print(f"[{i+1}/{len(deliveries)}] Sending seq={event.get('seq')} type={event.get('type')}...", end="")

        try:
            t0 = time.time()
            resp = httpx.post(f"{url}/decide", json=event, timeout=10.0)
            t1 = time.time()
            latency_ms = (t1 - t0) * 1000

            print(f" status={resp.status_code} latency={latency_ms:.1f}ms")
            if resp.status_code < 500:
                success += 1
            else:
                print(f"  Response: {resp.text}")
        except Exception as e:
            print(f" ERROR: {e}")

    print(f"\nSmoke test complete. Successful: {success}/{len(deliveries)}")

if __name__ == "__main__":
    main()
