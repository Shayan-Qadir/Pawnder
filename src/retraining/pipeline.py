"""Closed-loop retraining: challenger vs champion, then promote or roll back.

Runs as a separate process (never inside an API request):

    python -m src.retraining.pipeline --trigger drift --reason "PSI drift on 5/6 features"

Steps
1. Load the champion from the registry and every pending batch in data/incoming/.
2. Train a challenger: fine-tune the champion on the Lichess base pairs plus
   the earlier 70% of each new batch (chronological split).
3. Score champion and challenger on
   * the frozen test set (same protocol as the CI gate) -> must not regress;
   * the later 30% of the new batches                  -> must improve.
4. Register the challenger in the registry/MLflow. Promote it (move the
   ``champion`` alias) or reject it and keep the champion.
5. Canary: load the new champion the way the API does and smoke-test it on
   held-out pairs; on failure roll back to the previous champion automatically.

Progress is written to data/monitoring/retrain_status.json for the Ops panel.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from src.config import CANDIDATE_BANK_DIR, MONITORING_DIR, RAW_DATA_DIR, USER_BANK_DIR
from src.data.chess_com_client import load_params
from src.data.validation import validate_candidates, validate_games
from src.evaluation import fixed_test_set
from src.evaluation.gate import compare, gate_params
from src.evaluation.metrics import evaluate_fixed_set, evaluate_pairs, evaluate_zero_shot, load_model, summarize
from src.monitoring.drift import REFERENCE_USERS, build_reference
from src.registry.model_registry import atomic_write_json, get_registry
from src.retraining.batches import mark_consumed, pairs_from_sequence, pending_batches
from src.training.dataset import CandidateBankManager, build_training_pairs_from_bank
from src.training.train import train_scenario_model

logger = logging.getLogger("retrain")
STATUS_PATH = MONITORING_DIR / "retrain_status.json"
LOCK_PATH = MONITORING_DIR / "retrain.lock"
REPORT_DIR = MONITORING_DIR / "reports"


def write_status(**fields: Any) -> None:
    current = read_status()
    current.update(fields, updated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    atomic_write_json(STATUS_PATH, current)


def read_status() -> dict[str, Any]:
    try:
        return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"state": "idle"}


def _mean_gated(metrics: dict[str, Any], gated: list[str]) -> float:
    return float(np.mean([float(metrics.get(m, 0.0)) for m in gated]))


def _base_training_data() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    games = validate_games(RAW_DATA_DIR / "lichess_base_games.json")
    bank = validate_candidates(CANDIDATE_BANK_DIR / "lichess_base.json")
    return bank, build_training_pairs_from_bank(games, None, bank)


def _demo_bank_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for user in REFERENCE_USERS:
        path = USER_BANK_DIR / f"{user}.json"
        if path.exists():
            rows += json.loads(path.read_text(encoding="utf-8"))
    return rows


def run(trigger: str, reason: str, sabotage: bool = False) -> dict[str, Any]:
    params = load_params().get("retrain", {})
    gparams = gate_params()
    gated = gparams["gated_metrics"]
    epochs = int(params.get("epochs", 5))
    lr = 0.5 if sabotage else float(params.get("lr", 1e-3))
    holdout_frac = float(params.get("new_batch_holdout", 0.3))
    min_improvement = float(params.get("min_improvement", 0.02))

    registry = get_registry()
    registry.bootstrap()
    champion_v = registry.champion_version()
    champion_path = registry.champion_path()
    if champion_path is None:
        raise RuntimeError("No champion checkpoint. Run `dvc pull` or `dvc repro train_base` first.")
    write_status(state="running", step="loading data", champion_before=champion_v)

    fixed = fixed_test_set.load()  # fail fast, before any training
    base_bank, base_pairs = _base_training_data()
    batches = pending_batches()
    batch_bank: list[dict[str, Any]] = []
    new_train: list[dict[str, Any]] = []
    new_holdout: list[dict[str, Any]] = []
    for _, batch in batches:
        scenarios = batch["scenarios"]
        offset = len(batch_bank)
        batch_bank += scenarios
        pairs = pairs_from_sequence(scenarios)
        for p in pairs:
            p["target_candidate_idx"] += offset
        cut = int(len(pairs) * (1 - holdout_frac))
        new_train += pairs[:cut]
        new_holdout += pairs[cut:]

    # Challenger trains on base + new data against one merged bank.
    merged_bank = base_bank + batch_bank
    shifted = [dict(p, target_candidate_idx=p["target_candidate_idx"] + len(base_bank)) for p in new_train]
    train_pairs = base_pairs + shifted
    if sabotage:
        rng = random.Random(0)
        labels = [(p["target_clock_bucket"], p["target_rating_band"]) for p in train_pairs]
        rng.shuffle(labels)
        for p, (c, r) in zip(train_pairs, labels):
            p["target_clock_bucket"], p["target_rating_band"] = c, r
    logger.info("Training challenger on %d pairs (%d base + %d new), bank=%d, lr=%s",
                len(train_pairs), len(base_pairs), len(shifted), len(merged_bank), lr)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        challenger_tmp = tmp_path / "challenger.pt"
        write_status(step=f"training challenger ({len(train_pairs)} pairs)")
        train_result = train_scenario_model(
            train_pairs, merged_bank, epochs=epochs, batch_size=8, lr=lr,
            save_path=challenger_tmp, bank_mgr=CandidateBankManager(bank_path=tmp_path / "bank.json"),
            init_from=champion_path,
            metadata={"trained_from_version": champion_v, "trigger": trigger},
        )

        write_status(step="evaluating champion vs challenger on the frozen test set")
        champ_fixed = evaluate_fixed_set(champion_path, fixed, gparams["personalize_epochs"])["overall"]
        chall_fixed = evaluate_fixed_set(challenger_tmp, fixed, gparams["personalize_epochs"])["overall"]
        fixed_cmp = compare(champ_fixed, chall_fixed, gparams)

        champ_new = chall_new = None
        if new_holdout:
            write_status(step="evaluating on the new batch holdout")
            champ_new = evaluate_zero_shot(champion_path, batch_bank, new_holdout)
            chall_new = evaluate_zero_shot(challenger_tmp, batch_bank, new_holdout)
            improvement = _mean_gated(chall_new, gated) - _mean_gated(champ_new, gated)
            basis = "new_batch_holdout"
        else:
            improvement = _mean_gated(chall_fixed, gated) - _mean_gated(champ_fixed, gated)
            basis = "fixed_test_set (no new batches)"

        promote = fixed_cmp["passed"] and improvement >= min_improvement
        if not fixed_cmp["passed"]:
            why = f"regressed on frozen test set: {', '.join(fixed_cmp['failed'])}"
        elif improvement < min_improvement:
            why = f"improvement {improvement:+.4f} on {basis} < required {min_improvement}"
        else:
            why = f"improvement {improvement:+.4f} on {basis}; no regression on frozen test set"

        metrics = {f"fixed_{k}": v for k, v in chall_fixed.items() if isinstance(v, (int, float))}
        if chall_new:
            metrics.update({f"new_{k}": v for k, v in chall_new.items() if isinstance(v, (int, float))})
        reference = build_reference(base_bank + _demo_bank_rows() + batch_bank)
        write_status(step="registering challenger")
        challenger_v = registry.register(
            challenger_tmp, source=f"retrain:{trigger}", metrics=metrics,
            notes=reason, reference_profile=reference,
            params={"epochs": epochs, "lr": lr, "train_pairs": len(train_pairs),
                    "new_batches": len(batches), "sabotage": sabotage},
        )

    outcome = "rejected"
    canary: dict[str, Any] = {}
    if promote:
        registry.promote(challenger_v, reason=why)
        outcome = "promoted"
        write_status(step="canary check on promoted model")
        canary = _canary(registry, fixed, gparams)
        if not canary["passed"]:
            registry.rollback(reason=f"canary failed: {canary['failed']}")
            outcome = "rolled_back"
    else:
        registry.reject(challenger_v, reason=why)

    if batches:
        mark_consumed([p for p, _ in batches])

    report = {
        "trigger": trigger, "reason": reason, "sabotage": sabotage, "outcome": outcome, "why": why,
        "champion_before": champion_v, "challenger_version": challenger_v,
        "champion_after": registry.champion_version(),
        "improvement": round(improvement, 4), "improvement_basis": basis,
        "min_improvement": min_improvement,
        "train": {"pairs": len(train_pairs), "base_pairs": len(base_pairs), "new_pairs": len(shifted),
                  "new_holdout_pairs": len(new_holdout), "final_loss": round(train_result["final_loss"], 4)},
        "fixed_test_set": {"champion": champ_fixed, "challenger": chall_fixed, "comparison": fixed_cmp},
        "new_batch_holdout": {"champion": champ_new, "challenger": chall_new},
        "canary": canary,
        "batches": [p.name for p, _ in batches],
    }
    _log_mlflow(report)
    return report


def _canary(registry, fixed: dict[str, Any], gparams: dict[str, Any]) -> dict[str, Any]:
    """Load the champion exactly as serving does and smoke-test it."""
    try:
        model = load_model(registry.champion_path())
        rows: dict[str, list[float]] = {}
        for block in fixed["users"].values():
            r = evaluate_pairs(model, block["bank"], block["test_pairs"])
            rows = {k: rows.get(k, []) + r[k] for k in r}
        s = summarize(rows)
        failed = []
        if s["legality_pct"] < gparams["min_legality_pct"]:
            failed.append("legality")
        if s["avg_latency_ms"] > gparams["max_latency_ms"]:
            failed.append("latency")
        return {"passed": not failed, "failed": failed, "summary": s}
    except Exception as exc:
        return {"passed": False, "failed": [f"load error: {exc}"], "summary": {}}


def _log_mlflow(report: dict[str, Any]) -> None:
    try:
        import mlflow
        from src.tracking import setup

        setup()
        with mlflow.start_run(run_name=f"retrain_{report['trigger']}",
                              tags={"project": "pawnder", "stage": "retrain", "outcome": report["outcome"]}):
            mlflow.log_params({"trigger": report["trigger"], "champion_before": report["champion_before"],
                               "challenger_version": report["challenger_version"],
                               "champion_after": report["champion_after"], "outcome": report["outcome"],
                               "sabotage": report["sabotage"], **report["train"]})
            metrics = {"improvement": report["improvement"]}
            for who in ("champion", "challenger"):
                for k, v in (report["fixed_test_set"][who] or {}).items():
                    if isinstance(v, (int, float)):
                        metrics[f"fixed_{who}_{k}"] = v
                for k, v in (report["new_batch_holdout"][who] or {}).items():
                    if isinstance(v, (int, float)):
                        metrics[f"new_{who}_{k}"] = v
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            mlflow.log_dict(report, "retrain_report.json")
    except Exception as exc:  # pragma: no cover
        logger.warning("MLflow logging of retrain run failed: %s", exc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trigger", default="manual", choices=["manual", "drift", "schedule", "ci"])
    parser.add_argument("--reason", default="manual retrain")
    parser.add_argument("--sabotage", action="store_true",
                        help="deliberately train a bad challenger to demonstrate rejection")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    MONITORING_DIR.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        print("Another retraining run holds the lock; exiting.", file=sys.stderr)
        sys.exit(3)

    started = time.time()
    write_status(state="running", step="starting", trigger=args.trigger, reason=args.reason,
                 started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), started_ts=started,
                 pid=os.getpid(), outcome=None, error=None, sabotage=args.sabotage)
    try:
        report = run(args.trigger, args.reason, args.sabotage)
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        report_path = REPORT_DIR / f"retrain_{time.strftime('%Y%m%dT%H%M%S')}.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        write_status(state="finished", step="done", outcome=report["outcome"], why=report["why"],
                     champion_after=report["champion_after"], challenger_version=report["challenger_version"],
                     improvement=report["improvement"], report_path=str(report_path),
                     finished_ts=time.time(), duration_s=round(time.time() - started, 1))
        print(json.dumps({k: report[k] for k in ("outcome", "why", "champion_before", "champion_after")}, indent=2))
    except BaseException as exc:  # SystemExit from data checks must be reported too
        write_status(state="failed", step="error", outcome="failed", error=str(exc),
                     traceback=traceback.format_exc()[-2000:], finished_ts=time.time())
        raise
    finally:
        try:
            os.remove(LOCK_PATH)
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()
