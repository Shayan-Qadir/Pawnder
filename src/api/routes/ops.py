"""Operations API: drift monitoring, new data batches, retraining, rollback.

Mutating endpoints require the ``X-Ops-Token`` header when the OPS_TOKEN
environment variable is set (always set it on a public deployment).
"""
from __future__ import annotations

import json
import time
from typing import Any, Optional

from fastapi import APIRouter, Depends, Header, HTTPException

from src.api.schemas import BatchIngestRequest, RetrainRequest, RollbackRequest, SimulateDriftRequest
from src.config import settings
from src.data.validation import ValidationError
from src.monitoring import prom
from src.monitoring.drift import monitor
from src.registry.model_registry import get_registry
from src.retraining import controller
from src.retraining.batches import pending_batches, save_batch
from src.retraining.drift_simulator import build_drift_batch
from src.retraining.pipeline import read_status
from src.training.dataset import CandidateBankManager

router = APIRouter(tags=["Ops"])


def require_ops_token(x_ops_token: Optional[str] = Header(default=None)) -> None:
    if settings.OPS_TOKEN and x_ops_token != settings.OPS_TOKEN:
        raise HTTPException(status_code=401, detail="Missing or invalid X-Ops-Token")


def _expose_as_user(username: str, scenarios: list[dict[str, Any]]) -> None:
    """Make a batch playable as its own private bank (used by the drift demo)."""
    from src.api.routes import user as user_routes

    username = username.strip().lower()
    rows = [dict(s, owner=username) for s in scenarios]
    CandidateBankManager.for_user(username).save_candidates(rows)
    rating = float(rows[-1].get("player_rating", 1500))
    profile = {
        "username": username, "source": "batch", "player_rating": rating,
        "total_games": 0, "losses_analyzed": 0, "blunders_extracted": len(rows),
        "games_analyzed": 0, "training_pairs": max(0, len(rows) - 1),
        "weaknesses": ["Simulated new population: time scrambles vs much stronger opponents"],
        "sample_blunders": rows[-5:], "personalized_model": False, "model_reused": False,
        "analyzed_games": [],
    }
    user_routes.USER_CACHE[username] = profile
    user_routes._save_profile(username, profile)


def _ingest(name: str, scenarios: list[dict[str, Any]], as_user: Optional[str]) -> dict[str, Any]:
    try:
        path = save_batch({"name": name, "scenarios": scenarios})
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=f"Batch rejected by data validation: {exc}")
    observed = monitor.observe_inputs(scenarios, source=f"batch:{name}")
    prom.BATCHES.labels(name[:40]).inc()
    if as_user:
        _expose_as_user(as_user, scenarios)
    report = monitor.report(force=True)
    trigger = controller.maybe_auto_trigger(report)
    return {
        "saved": path.name,
        "rows": observed,
        "as_user": as_user,
        "drift_detected": report["drift_detected"],
        "drifted_features": report["drifted_features"],
        "retrain": trigger or {"started": False,
                               "message": "auto-retrain off, no drift, cooldown, or already running"},
    }


@router.post("/api/monitoring/batch", dependencies=[Depends(require_ops_token)])
def ingest_batch(req: BatchIngestRequest):
    """Feed a NEW batch of labelled blunder scenarios. Validated, saved for the
    next retraining run, and observed by the drift monitor."""
    return _ingest(req.name, req.scenarios, req.as_user)


@router.post("/api/ops/simulate-drift", dependencies=[Depends(require_ops_token)])
def simulate_drift(req: SimulateDriftRequest):
    """Generate a shifted population (time scrambles, 1800+ opponents, endgames)
    server-side and ingest it exactly like a real batch."""
    batch = build_drift_batch(n=req.n, seed=req.seed)
    return _ingest(batch["name"], batch["scenarios"], req.as_user)


@router.get("/api/monitoring/drift")
def drift_report():
    return monitor.report(force=True)


@router.post("/api/monitoring/reset", dependencies=[Depends(require_ops_token)])
def reset_window():
    monitor.reset()
    return {"status": "reset"}


@router.post("/api/ops/retrain", dependencies=[Depends(require_ops_token)])
def retrain(req: RetrainRequest):
    result = controller.start_retrain("manual", req.reason, sabotage=req.sabotage)
    if not result["started"]:
        raise HTTPException(status_code=409, detail=result["message"])
    return result


@router.post("/api/ops/rollback", dependencies=[Depends(require_ops_token)])
def rollback(req: RollbackRequest):
    if not controller.wait_until_idle():
        raise HTTPException(status_code=409, detail="wait for the running retrain to finish")
    try:
        version = get_registry().rollback(req.to_version, reason=req.reason)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    prom.ROLLBACKS.labels("manual").inc()
    controller.watcher.sync_champion()
    return {"champion": version}


@router.get("/api/ops/status")
def ops_status():
    registry = get_registry()
    manifest = registry.load()
    versions = [
        {k: v for k, v in e.items() if k not in ("params",)}
        for _, e in sorted(manifest["versions"].items(), key=lambda kv: int(kv[0]))
    ]
    status = read_status()
    status.pop("traceback", None)
    report = monitor.report()
    latest = None
    if status.get("report_path"):
        try:
            full = json.loads(open(status["report_path"], encoding="utf-8").read())
            latest = {k: full.get(k) for k in ("outcome", "why", "improvement", "improvement_basis",
                                                "champion_before", "champion_after", "challenger_version")}
            latest["fixed"] = {w: full["fixed_test_set"][w] for w in ("champion", "challenger")}
            latest["new"] = full.get("new_batch_holdout")
        except Exception:
            latest = None
    return {
        "server_time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "champion": manifest.get("champion"),
        "previous_champion": manifest.get("previous_champion"),
        "versions": versions,
        "events": manifest.get("events", [])[-15:],
        "retrain": {**status, "running": controller.is_running(), "auto": controller.auto_enabled(),
                    "cooldown_remaining_s": round(controller.cooldown_remaining(), 1),
                    "pending_batches": len(pending_batches())},
        "latest_retrain": latest,
        "drift": {k: report[k] for k in ("status", "n_inputs", "n_predictions", "drift_detected",
                                          "drift_share", "drifted_features", "sources")},
        "ops_token_required": bool(settings.OPS_TOKEN),
    }
