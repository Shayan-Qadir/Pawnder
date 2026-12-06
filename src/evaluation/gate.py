"""Model evaluation gate: block a challenger that is worse than production.

CI runs this on every pull request:

    python -m src.evaluation.gate --champion /tmp/champion.pt --challenger /tmp/challenger.pt

* champion   = the production checkpoint pulled from the DVC remote (main).
* challenger = the checkpoint retrained from the PR's code + params.

Both are scored in the SAME job on the SAME frozen test set, so platform float
differences cannot cause a false block. The gate fails (exit code 1) if:

* any gated metric of the challenger is below the champion's by more than
  ``gate.tolerance``, or
* legality is below ``gate.min_legality_pct``, or
* average inference latency exceeds ``gate.max_latency_ms``.

The result is written to ``reports/gate_report.{json,md}`` and to the GitHub
job summary. ``--write-benchmark`` records the champion's numbers in
``benchmarks/production.json`` (a human-readable record, not the comparison
source).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from src.config import BASE_DIR, FIXED_TEST_SET_PATH
from src.data.chess_com_client import load_params
from src.evaluation import fixed_test_set
from src.evaluation.metrics import GATED_DEFAULT, evaluate_fixed_set
from src.registry.model_registry import sha256

REPORT_DIR = BASE_DIR / "reports"
BENCHMARK_PATH = BASE_DIR / "benchmarks" / "production.json"


def gate_params() -> dict[str, Any]:
    gate = load_params().get("gate", {})
    return {
        "tolerance": float(gate.get("tolerance", 0.02)),
        "gated_metrics": list(gate.get("gated_metrics", GATED_DEFAULT)),
        "max_latency_ms": float(gate.get("max_latency_ms", 150.0)),
        "min_legality_pct": float(gate.get("min_legality_pct", 100.0)),
        "personalize_epochs": int(gate.get("personalize_epochs", 5)),
    }


def compare(champion: dict[str, Any], challenger: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    checks = []
    for metric in params["gated_metrics"]:
        champ, chall = float(champion.get(metric, 0.0)), float(challenger.get(metric, 0.0))
        floor = round(champ - params["tolerance"], 4)
        checks.append({
            "metric": metric, "champion": champ, "challenger": chall,
            "delta": round(chall - champ, 4), "threshold": f">= {floor}", "passed": chall >= floor,
        })
    legal = float(challenger.get("legality_pct", 0.0))
    checks.append({
        "metric": "legality_pct", "champion": champion.get("legality_pct"), "challenger": legal,
        "delta": None, "threshold": f">= {params['min_legality_pct']}",
        "passed": legal >= params["min_legality_pct"],
    })
    latency = float(challenger.get("avg_latency_ms", 1e9))
    checks.append({
        "metric": "avg_latency_ms", "champion": champion.get("avg_latency_ms"), "challenger": latency,
        "delta": None, "threshold": f"<= {params['max_latency_ms']}",
        "passed": latency <= params["max_latency_ms"],
    })
    failed = [c["metric"] for c in checks if not c["passed"]]
    return {"passed": not failed, "failed": failed, "checks": checks}


def to_markdown(report: dict[str, Any]) -> str:
    verdict = "✅ PASSED: challenger may be deployed" if report["decision"]["passed"] else \
        "❌ BLOCKED: challenger is worse than production"
    lines = [
        "## Pawnder model evaluation gate", "", f"**{verdict}**", "",
        f"Fixed test set `{report['fixed_set_sha256'][:12]}` · {report['n_test']} held-out pairs · "
        f"tolerance {report['params']['tolerance']}", "",
        "| Metric | Champion (prod) | Challenger | Δ | Rule | Result |",
        "|---|---|---|---|---|---|",
    ]
    for c in report["decision"]["checks"]:
        delta = "" if c["delta"] is None else f"{c['delta']:+.4f}"
        lines.append(f"| {c['metric']} | {c['champion']} | {c['challenger']} | {delta} | "
                     f"{c['threshold']} | {'✅' if c['passed'] else '❌'} |")
    if report.get("synthetic"):
        lines += ["", "> ⚠️ The fixed test set was built from synthetic data."]
    return "\n".join(lines) + "\n"


def run_gate(champion: Path, challenger: Path, fixed_path: Path = FIXED_TEST_SET_PATH) -> dict[str, Any]:
    params = gate_params()
    fixed = fixed_test_set.load(fixed_path)
    champ_eval = evaluate_fixed_set(champion, fixed, params["personalize_epochs"])
    chall_eval = evaluate_fixed_set(challenger, fixed, params["personalize_epochs"])
    decision = compare(champ_eval["overall"], chall_eval["overall"], params)
    return {
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "params": params,
        "fixed_set_sha256": fixed["content_sha256"],
        "synthetic": bool(fixed.get("synthetic")),
        "n_test": champ_eval["overall"].get("n", 0),
        "champion": {"path": str(champion), "sha256": sha256(champion), **champ_eval},
        "challenger": {"path": str(challenger), "sha256": sha256(challenger), **chall_eval},
        "decision": decision,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--champion", type=Path, required=True)
    parser.add_argument("--challenger", type=Path, required=True)
    parser.add_argument("--fixed-set", type=Path, default=FIXED_TEST_SET_PATH)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--write-benchmark", action="store_true",
                        help="record the champion's metrics in benchmarks/production.json")
    args = parser.parse_args()

    for label, path in (("champion", args.champion), ("challenger", args.challenger)):
        if not path.exists():
            print(f"ERROR: {label} checkpoint not found: {path}", file=sys.stderr)
            sys.exit(2)

    report = run_gate(args.champion, args.challenger, args.fixed_set)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "gate_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = to_markdown(report)
    (args.report_dir / "gate_report.md").write_text(md, encoding="utf-8")
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(md)
    if args.write_benchmark:
        BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
        BENCHMARK_PATH.write_text(json.dumps({
            "description": "Production (champion) metrics on the frozen test set. Record only; "
                           "the gate always re-scores the champion in the same CI job.",
            "recorded": report["created"],
            "fixed_set_sha256": report["fixed_set_sha256"],
            "champion_sha256": report["champion"]["sha256"],
            "metrics": report["champion"]["overall"],
            "per_user": report["champion"]["per_user"],
        }, indent=2), encoding="utf-8")
    print(md)
    sys.exit(0 if report["decision"]["passed"] else 1)


if __name__ == "__main__":
    main()
