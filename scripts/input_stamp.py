"""Bind a resumable results directory to the inputs that produced it.

scripts/rebaseline.sh skips any step whose output already exists. Without a
check, editing the data or the scoring code and rerunning would silently mix
new outputs with stale ones. `check` hashes the inputs and compares them with
<out>/inputs.json:

  - no stamp, no outputs yet  -> write the stamp, continue
  - stamp matches             -> continue (resume is safe)
  - stamp differs             -> exit 1, naming the changed inputs
  - outputs but no stamp      -> exit 1 (they predate the stamp; their inputs
                                 are unknown). Use a new output directory.

A clean rebuild is a new directory: REBASELINE_OUT=outputs/runs/rebaseline-<date>.
Historical directories are never modified.

    python scripts/input_stamp.py check outputs/runs/rebaseline data/cicids_clean.csv ...
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
STAMP = "inputs.json"
# Code whose behaviour reaches a published number. Documentation is excluded.
CODE = ["new.py", "detector_bundle.py", "research.py", "datasets.py", "preprocessing.py",
        "benchmark.py", "benchmark_metrics.py", "cicids_to_clean.py", "checkpoints.py",
        "scripts/rebaseline.sh", "scripts/select_candidate.py", "scripts/ablate_nll.py",
        "scripts/threshold_drift.py", "scripts/explain_false_positives.py",
        "scripts/score_zero_shot_unsw.py", "scripts/evaluate_behavior.py",
        "requirements.lock"]


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute(data_files, code_files=CODE, root: Path = ROOT) -> dict:
    """Relative path -> sha256 (None when the file is absent)."""
    return {str(p): _sha256(root / p) for p in [*data_files, *code_files]}


def has_outputs(out: Path) -> bool:
    return any(p.name != STAMP for p in out.rglob("*.json"))


def check(out: Path, current: dict) -> tuple[bool, str]:
    stamp = out / STAMP
    if stamp.exists():
        recorded = json.loads(stamp.read_text(encoding="utf-8"))
        changed = sorted(k for k in set(recorded) | set(current) if recorded.get(k) != current.get(k))
        if changed:
            return False, (f"{out} was produced from different inputs ({', '.join(changed)}); "
                           f"its outputs would be reused stale. Set REBASELINE_OUT to a new directory.")
        return True, f"{out}: inputs unchanged, resuming"
    if out.exists() and has_outputs(out):
        return False, (f"{out} holds outputs but no {STAMP}, so the inputs that produced them are "
                       f"unknown. Set REBASELINE_OUT to a new directory.")
    out.mkdir(parents=True, exist_ok=True)
    stamp.write_text(json.dumps(current, indent=2, sort_keys=True), encoding="utf-8")
    return True, f"{out}: new run, inputs stamped"


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("out")
    c.add_argument("data", nargs="*", help="data files the run reads")
    args = parser.parse_args()
    ok, message = check(Path(args.out), compute(args.data))
    print(message)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
