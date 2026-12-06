"""Phase 2: registry, eval gate, drift, explanations, ops API, hot reload."""
import random

import chess
import pytest
import torch
from fastapi.testclient import TestClient

from src.api.main import app
from src.config import settings
from src.evaluation.gate import compare
from src.models.scenario_network import ScenarioNetwork
from src.monitoring.drift import DriftMonitor, build_reference
from src.registry.model_registry import get_registry
from src.retraining.batches import pairs_from_sequence
from src.retraining.drift_simulator import build_drift_batch
from src.training.dataset import CandidateBankManager

client = TestClient(app)
FENS = [
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 1 5",
    "8/5pk1/4p1p1/3pP2p/3P3P/5KP1/8/8 w - - 1 45",
    "r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 w - - 4 8",
]


def _checkpoint(path, seed):
    torch.manual_seed(seed)
    model = ScenarioNetwork(settings.EMBEDDING_DIM, settings.HISTORY_HIDDEN_DIM)
    torch.save({"model_state_dict": model.state_dict()}, path)
    return path


def _scenario(fen, clock=50.0, opp=1400, reason="Tactical deterioration", ply=30):
    return {"fen": fen, "player_color": "white" if " w " in fen else "black",
            "clock_remaining": clock, "clock_bucket": "30-60s", "opponent_rating": opp,
            "opponent_rating_band": "1400-1600", "reason": reason, "ply": ply}


def _seed_user(name):
    rows = [dict(_scenario(f), owner=name) for f in FENS]
    CandidateBankManager.for_user(name).save_candidates(rows)
    from src.api.routes import user as ur
    ur.USER_CACHE[name] = {"username": name, "player_rating": 1400, "sample_blunders": rows[:3]}


# --------------------------------------------------------------- registry
def test_registry_promote_reject_rollback(tmp_path):
    reg = get_registry()
    v1 = reg.register(_checkpoint(tmp_path / "a.pt", 1), source="test", metrics={"top5": 0.5})
    reg.promote(v1, "first")
    v2 = reg.register(_checkpoint(tmp_path / "b.pt", 2), source="test", metrics={"top5": 0.6})
    assert reg.load()["versions"][str(v2)]["status"] == "challenger"
    reg.promote(v2, "better")
    assert reg.champion_version() == v2
    assert reg.champion_path().name == f"v{v2}.pt"
    v3 = reg.register(_checkpoint(tmp_path / "c.pt", 3), source="test", metrics={})
    reg.reject(v3, "worse")
    assert reg.champion_version() == v2
    assert reg.rollback(reason="incident") == v1
    statuses = {int(k): e["status"] for k, e in reg.load()["versions"].items()}
    assert statuses == {v1: "champion", v2: "rolled_back", v3: "rejected"}
    assert [e["action"] for e in reg.load()["events"]][-1] == "rollback"


def test_rollback_without_history_is_refused(tmp_path):
    reg = get_registry()
    reg.promote(reg.register(_checkpoint(tmp_path / "a.pt", 1), source="t", metrics={}), "only")
    with pytest.raises(ValueError):
        reg.rollback()


# ------------------------------------------------------------------- gate
GATE = {"tolerance": 0.05, "gated_metrics": ["top5", "category"], "max_latency_ms": 150.0,
        "min_legality_pct": 100.0}
CHAMP = {"top5": 0.70, "category": 0.95, "legality_pct": 100.0, "avg_latency_ms": 3.0}


def test_gate_blocks_worse_challenger():
    worse = dict(CHAMP, top5=0.55)
    decision = compare(CHAMP, worse, GATE)
    assert decision["passed"] is False and decision["failed"] == ["top5"]


def test_gate_allows_noise_within_tolerance_and_checks_latency_legality():
    assert compare(CHAMP, dict(CHAMP, top5=0.67), GATE)["passed"] is True
    assert compare(CHAMP, dict(CHAMP, avg_latency_ms=400.0), GATE)["failed"] == ["avg_latency_ms"]
    assert compare(CHAMP, dict(CHAMP, legality_pct=99.0), GATE)["failed"] == ["legality_pct"]


# ------------------------------------------------------------------ drift
def _distinct_fens(n, seed):
    from src.retraining.drift_simulator import _play

    rng, fens = random.Random(seed), set()
    while len(fens) < n:
        board = chess.Board()
        _play(rng, board, rng.randint(6, 40))
        if board.is_valid() and not board.is_game_over():
            fens.add(board.fen())
    return sorted(fens)


def _reference_rows(n=300, seed=0):
    rng = random.Random(seed)
    return [_scenario(f, clock=rng.uniform(60, 500), opp=rng.randint(1100, 1600),
                      reason=rng.choice(["Tactical deterioration", "Endgame miscalculation"]),
                      ply=rng.randint(15, 70)) for f in _distinct_fens(n, seed)]


def test_drift_monitor_quiet_on_reference_like_data():
    mon = DriftMonitor(reference=build_reference(_reference_rows()))
    mon.observe_inputs(_reference_rows(120, seed=1), source="test")
    report = mon.report(force=True)
    assert report["status"] == "ok"
    assert report["drift_detected"] is False


def test_repeated_history_cannot_fill_the_window():
    """One player clicking Generate repeatedly re-sends the same 5 blunders."""
    mon = DriftMonitor(reference=build_reference(_reference_rows()))
    steps = build_drift_batch(5)["scenarios"]
    for _ in range(50):
        mon.observe_inputs(steps, source="predict")
    report = mon.report(force=True)
    assert report["n_inputs"] == 5 and report["status"] == "insufficient_data"
    assert report["drift_detected"] is False


def test_drift_monitor_fires_on_simulated_population():
    mon = DriftMonitor(reference=build_reference(_reference_rows()))
    mon.observe_inputs(build_drift_batch(80)["scenarios"], source="test")
    report = mon.report(force=True)
    assert report["drift_detected"] is True
    assert {"clock_remaining", "opponent_rating"} <= set(report["drifted_features"])


def test_simulated_batch_is_legal_and_pairs_are_leak_free():
    batch = build_drift_batch(30, seed=1)
    assert all(chess.Board(s["fen"]).is_valid() for s in batch["scenarios"])
    pairs = pairs_from_sequence(batch["scenarios"])
    for p in pairs:
        target_fen = batch["scenarios"][p["target_candidate_idx"]]["fen"]
        assert target_fen not in {h["fen"] for h in p["history"]}
        assert len(p["history"]) <= 5


# ------------------------------------------- serving: explanation + reload
def test_predict_returns_explanation_and_version(tmp_path):
    reg = get_registry()
    reg.promote(reg.register(_checkpoint(tmp_path / "a.pt", 1), source="t", metrics={}), "boot")
    _seed_user("expl_user")
    res = client.post("/api/scenario/predict", json={"username": "expl_user"})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["model_version"] == 1 and body["model_kind"] == "global"
    exp = body["explanation"]
    assert 0.0 <= exp["confidence"] <= 1.0
    assert abs(sum(a["probability"] for a in exp["top_alternatives"])) <= 1.0001
    assert sum(a["selected"] for a in exp["top_alternatives"]) == 1
    assert len(exp["saliency"]) == 64 and max(exp["saliency"].values()) == pytest.approx(1.0)
    assert len(exp["history_influence"]) == 3
    assert set(exp["predicted_clock_bucket"]) == set(settings.CLOCK_BUCKETS)


def test_promotion_is_hot_reloaded_and_stale_private_model_is_bypassed(tmp_path, isolated_user_storage):
    reg = get_registry()
    reg.promote(reg.register(_checkpoint(tmp_path / "a.pt", 1), source="t", metrics={}), "boot")
    _seed_user("reload_user")
    # Private model fine-tuned from v1.
    torch.manual_seed(5)
    torch.save({"model_state_dict": ScenarioNetwork().state_dict(), "base_version": 1},
               isolated_user_storage["models"] / "reload_user.pt")
    first = client.post("/api/scenario/predict", json={"username": "reload_user"}).json()
    assert first["model_kind"] == "private" and first["private_model_stale"] is False

    reg.promote(reg.register(_checkpoint(tmp_path / "b.pt", 2), source="t", metrics={}), "new champion")
    second = client.post("/api/scenario/predict", json={"username": "reload_user"}).json()
    assert second["model_version"] == 2
    assert second["model_kind"] == "global" and second["private_model_stale"] is True

    reg.rollback(reason="test")
    third = client.post("/api/scenario/predict", json={"username": "reload_user"}).json()
    assert third["model_version"] == 1 and third["model_kind"] == "private"


# --------------------------------------------------------------- ops API
def test_batch_endpoint_validates_and_feeds_monitor():
    bad = {"name": "bad", "scenarios": [_scenario("not a fen"), _scenario(FENS[0])]}
    assert client.post("/api/monitoring/batch", json=bad).status_code == 422
    from src.monitoring.drift import monitor

    monitor.set_reference(build_reference(_reference_rows()))  # CI has no DVC banks
    good = {"name": "good", "scenarios": build_drift_batch(90)["scenarios"], "as_user": "drift_t"}
    res = client.post("/api/monitoring/batch", json=good)
    assert res.status_code == 200, res.text
    assert res.json()["rows"] == 90
    assert res.json()["drift_detected"] is True
    drift = client.get("/api/monitoring/drift").json()
    assert drift["n_inputs"] >= 90
    # The batch is playable as its own user bank.
    assert client.post("/api/scenario/predict", json={"username": "drift_t"}).status_code == 200


def test_ops_token_protects_mutating_endpoints(monkeypatch):
    monkeypatch.setattr(settings, "OPS_TOKEN", "s3cret")
    assert client.post("/api/monitoring/reset").status_code == 401
    assert client.post("/api/monitoring/reset", headers={"X-Ops-Token": "s3cret"}).status_code == 200
    assert client.get("/api/ops/status").status_code == 200  # read-only stays open


def test_metrics_endpoint_exposes_latency_errors_and_drift():
    client.get("/health")
    text = client.get("/metrics").text
    for name in ("pawnder_http_requests_total", "pawnder_http_request_duration_seconds",
                 "pawnder_drift_detected", "pawnder_feature_psi"):
        assert name in text
