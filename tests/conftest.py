"""Shared test isolation: no test touches the real registry, MLflow, the
drift log, or the live Chess.com API."""
import os

import pytest

os.environ.setdefault("PAWNDER_REGISTRY_MLFLOW", "0")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


@pytest.fixture(autouse=True)
def isolated_registry_and_monitor(tmp_path, monkeypatch):
    import src.registry.model_registry as reg
    from src.monitoring.drift import monitor
    from src.retraining import controller

    monkeypatch.setattr(reg, "_default", reg.ModelRegistry(root=tmp_path / "registry", use_mlflow=False))
    monkeypatch.setattr(monitor, "log_path", tmp_path / "observations.jsonl")
    monkeypatch.setattr(controller, "auto_enabled", lambda: False)
    monkeypatch.setattr(monitor, "reference", monitor.reference)
    monitor.reset()
    yield
    monitor.reset()


@pytest.fixture(autouse=True)
def isolated_user_storage(tmp_path, monkeypatch):
    """Imports in tests must never overwrite the DVC-versioned demo banks."""
    import src.api.routes.scenario as sc
    import src.api.routes.user as ur
    import src.training.dataset as ds
    import src.training.train as tr

    dirs = {name: tmp_path / "iso" / name for name in ("banks", "profiles", "models", "raw")}
    for d in dirs.values():
        d.mkdir(parents=True)
    monkeypatch.setattr(ds, "USER_BANK_DIR", dirs["banks"])
    monkeypatch.setattr(ur, "USER_PROFILE_DIR", dirs["profiles"])
    monkeypatch.setattr(ur, "RAW_DATA_DIR", dirs["raw"])
    monkeypatch.setattr(ur, "USER_MODEL_DIR", dirs["models"])
    monkeypatch.setattr(sc, "USER_MODEL_DIR", dirs["models"])
    monkeypatch.setattr(tr, "USER_MODEL_DIR", dirs["models"])
    import src.data.chess_com_client as cc
    monkeypatch.setattr(cc, "RAW_DATA_DIR", dirs["raw"])
    ur.USER_CACHE.clear()
    ur.LIVE_FETCH_CACHE.clear()
    sc._EMBEDDING_CACHE.clear()
    sc._MODEL_CACHE.clear()
    sc._RECENT_SCENARIOS.clear()
    yield dirs


@pytest.fixture(autouse=True)
def offline_chess_com(monkeypatch):
    """Serve the labelled offline sample instead of calling api.chess.com."""
    from src.api.routes import user as user_routes
    from src.data.chess_com_client import _offline_sample_games

    monkeypatch.setattr(
        user_routes.client, "fetch_player_games",
        lambda username, max_months=3: _offline_sample_games(username),
    )
