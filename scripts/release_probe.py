"""Install the tagged model only after digest verification."""
from pathlib import Path
import hashlib
import urllib.request
import sys

ROOT = Path(__file__).resolve().parents[1]
SHA = "47af7d1f7621d813146890061407e2978aaaf067bd3f5b3e0b7f9e33536e0a33"
URL = "https://github.com/snoopy294/Log_Anomaly_Predictor/releases/download/v1.0.0/model.keras"


def main():
    target = ROOT / "models/detector_bundle/model.keras"
    with urllib.request.urlopen(URL, timeout=90) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != SHA:
        sys.exit("v1.0.0 digest mismatch")
    if target.exists() and target.read_bytes() != payload:
        sys.exit("Refusing to replace a different local detector")
    if not target.exists():
        target.write_bytes(payload)


if __name__ == "__main__":
    main()
