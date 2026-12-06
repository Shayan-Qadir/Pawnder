"""Feed a drifted batch to a running Pawnder API (local or deployed).

    python scripts/simulate_drift.py --api http://<vm-ip> --token $OPS_TOKEN
    python scripts/simulate_drift.py --api http://localhost:8000 --batch my_batch.json
    python scripts/simulate_drift.py --api ... --watch      # follow retraining

Without --batch a shifted population is generated (time scrambles vs.
1800-2300 opponents in endgames). The API validates and stores the batch,
the drift monitor scores it, and if drift is detected (and AUTO_RETRAIN is on)
the API starts a retraining run that promotes or rejects the challenger.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--token", default="", help="OPS_TOKEN of the deployment")
    parser.add_argument("--batch", type=Path, help="JSON file with {name, scenarios:[...]} to send instead")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--as-user", default="drift_demo")
    parser.add_argument("--watch", action="store_true", help="poll until the retraining run finishes")
    args = parser.parse_args()

    headers = {"X-Ops-Token": args.token} if args.token else {}
    api = args.api.rstrip("/")
    if args.batch:
        payload = json.loads(args.batch.read_text(encoding="utf-8"))
        payload.setdefault("as_user", args.as_user)
        res = requests.post(f"{api}/api/monitoring/batch", json=payload, headers=headers, timeout=60)
    else:
        res = requests.post(f"{api}/api/ops/simulate-drift",
                            json={"n": args.n, "seed": args.seed, "as_user": args.as_user},
                            headers=headers, timeout=60)
    res.raise_for_status()
    print(json.dumps(res.json(), indent=2))

    if args.watch:
        last = None
        while True:
            status = requests.get(f"{api}/api/ops/status", timeout=30).json()
            r = status["retrain"]
            line = f"champion=v{status['champion']} state={r.get('state')} step={r.get('step')}"
            if line != last:
                print(time.strftime("%H:%M:%S"), line)
                last = line
            if r.get("state") in ("finished", "failed") and not r.get("running"):
                print(f"outcome: {r.get('outcome')} — {r.get('why') or r.get('error')}")
                break
            time.sleep(3)


if __name__ == "__main__":
    main()
