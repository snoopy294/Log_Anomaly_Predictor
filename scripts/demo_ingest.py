"""Demonstration traffic: one host warms up on varied traffic, then shows an attack pattern.

    python backend.py                                   # terminal 1, open the dashboard
    python scripts/demo_ingest.py --url http://127.0.0.1:5000 --pattern scan

Without --url it runs against the app in-process (no server needed). Patterns:
scan (one host contacted by many new peers), flood (repeats from one peer),
bytes (large transfers). The events are synthetic, not CICIDS data.
"""
import argparse
import json
from pathlib import Path
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

HOST = "192.168.10.50"
PEERS = ["192.168.10.3", "192.168.10.9", "192.168.10.14", "192.168.10.15"]


def _ts(minute: int, second: int = 0) -> str:
    return f"2017-07-05T{9 + minute // 60:02d}:{minute % 60:02d}:{second:02d}Z"


def events(pattern: str) -> list[dict]:
    normal = [{"entity_id": HOST, "dst_id": PEERS[i % 4],
               "event_type": ("TCP_WELL_KNOWN", "UDP_WELL_KNOWN", "TCP_EPHEMERAL")[i % 3],
               "bytes": (300, 1200, 80, 5000, 640)[i % 5], "timestamp": _ts(i)} for i in range(40)]
    attack = {
        "scan": lambda i: {"dst_id": f"172.16.0.{i}", "event_type": "TCP_REGISTERED", "bytes": 0},
        "flood": lambda i: {"dst_id": "172.16.0.1", "event_type": "TCP_WELL_KNOWN", "bytes": 0},
        "bytes": lambda i: {"dst_id": "172.16.0.1", "event_type": "TCP_WELL_KNOWN", "bytes": 5_000_000},
    }[pattern]
    return normal + [{"entity_id": HOST, "timestamp": _ts(50, i), **attack(i)} for i in range(40)]


def poster(url: str | None):
    if url is None:
        from wsgi import app
        client = app.test_client()
        return lambda event: client.post("/api/events/ingest", json=event).get_json()

    def post(event):
        request = urllib.request.Request(url.rstrip("/") + "/api/events/ingest", method="POST",
                                         data=json.dumps(event).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())
    return post


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", help="running backend, e.g. http://127.0.0.1:5000 (default: in-process)")
    parser.add_argument("--pattern", choices=("scan", "flood", "bytes"), default="scan")
    args = parser.parse_args()
    post = poster(args.url)
    warming = alerts = 0
    first = None
    for n, event in enumerate(events(args.pattern)):
        result = post(event)
        if result["status"] == "warming_up":
            warming += 1
            continue
        score = result["anomaly_score"]
        if result.get("alert_id"):
            alerts += 1
            first = first or (n, result["alert_id"], score)
    print(f"{warming} events warming up, then scored. Normal traffic ends at event 39.")
    if first:
        n, alert_id, score = first
        print(f"First alert at event {n}: score {score['score']:.2f} >= threshold {score['threshold']:.2f}, "
              f"top feature {score['top_contributing_feature']}, alert_id {alert_id}")
        print(f"{alerts} alerts in total. Explain one with POST /api/explain {{\"alert_id\": {alert_id}}}")
    else:
        print("No alert was raised.")


if __name__ == "__main__":
    main()
