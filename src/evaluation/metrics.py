"""Shared evaluation used by the CI eval gate, retraining and the API canary.

One protocol everywhere, so "worse than production" always means the same
thing:

* ``evaluate_pairs``: score a model on (history -> target) pairs over a bank.
* ``evaluate_fixed_set``: the *served* path. For each user in the frozen test
  set, fine-tune the checkpoint on that user's earlier pairs (exactly what
  ``/api/user/import`` does) and score the later pairs.
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import chess
import numpy as np
import torch

from src.config import settings
from src.models.scenario_network import ScenarioNetwork
from src.training.dataset import CandidateBankManager, HistoryScenarioDataset

GATED_DEFAULT = ["top5", "category", "clock_bucket_acc", "rating_band_acc"]
METRIC_KEYS = [
    "top1", "top5", "category", "clock_bucket_acc", "rating_band_acc",
    "legality_pct", "avg_latency_ms", "p95_latency_ms",
]


def load_model(path: Path) -> ScenarioNetwork:
    model = ScenarioNetwork(
        board_embedding_dim=settings.EMBEDDING_DIM,
        history_hidden_dim=settings.HISTORY_HIDDEN_DIM,
    )
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def _bank_embeddings(model: ScenarioNetwork, bank: list[dict[str, Any]], tmp: Path) -> torch.Tensor:
    mgr = CandidateBankManager(bank_path=tmp / "eval_bank.json")
    mgr.candidates = bank
    return mgr.compute_embeddings(model.board_encoder, device="cpu")


def evaluate_pairs(
    model: ScenarioNetwork, bank: list[dict[str, Any]], pairs: list[dict[str, Any]]
) -> dict[str, Any]:
    """Raw per-sample results; aggregate with ``summarize``."""
    model.eval()
    with tempfile.TemporaryDirectory() as tmp:
        embeddings = _bank_embeddings(model, bank, Path(tmp))
    dataset = HistoryScenarioDataset(pairs, board_encoder=model.board_encoder)
    rows: dict[str, list[float]] = {k: [] for k in ("top1", "top5", "category", "clock_bucket_acc",
                                                    "rating_band_acc", "legal", "latency_ms")}
    for item in dataset:
        history = item["history"].unsqueeze(0)
        start = time.perf_counter()
        with torch.no_grad():
            out = model(history, embeddings)
        rows["latency_ms"].append((time.perf_counter() - start) * 1000)
        logits = out["retrieval_logits"][0]
        target = int(item["target_candidate_idx"].item())
        top5 = torch.topk(logits, min(5, len(bank))).indices.tolist()
        pred = int(top5[0])
        rows["top1"].append(float(pred == target))
        rows["top5"].append(float(target in top5))
        rows["category"].append(float(bank[pred].get("reason", "") == bank[target].get("reason", "")))
        rows["clock_bucket_acc"].append(
            float(int(out["clock_logits"].argmax(-1)) == int(item["target_clock_bucket"]))
        )
        rows["rating_band_acc"].append(
            float(int(out["rating_logits"].argmax(-1)) == int(item["target_rating_band"]))
        )
        try:
            rows["legal"].append(float(chess.Board(bank[pred]["fen"]).is_valid()))
        except ValueError:
            rows["legal"].append(0.0)
    return rows


def summarize(rows: dict[str, list[float]]) -> dict[str, Any]:
    n = len(rows.get("top1", []))
    if n == 0:
        return {"n": 0}
    lat = rows["latency_ms"]
    return {
        "n": n,
        "top1": round(float(np.mean(rows["top1"])), 4),
        "top5": round(float(np.mean(rows["top5"])), 4),
        "category": round(float(np.mean(rows["category"])), 4),
        "clock_bucket_acc": round(float(np.mean(rows["clock_bucket_acc"])), 4),
        "rating_band_acc": round(float(np.mean(rows["rating_band_acc"])), 4),
        "legality_pct": round(100.0 * float(np.mean(rows["legal"])), 2),
        "avg_latency_ms": round(float(np.mean(lat)), 3),
        "p95_latency_ms": round(float(np.percentile(lat, 95)), 3),
    }


def _merge(a: dict[str, list[float]], b: dict[str, list[float]]) -> dict[str, list[float]]:
    return {k: a.get(k, []) + b.get(k, []) for k in set(a) | set(b)}


def personalize(
    checkpoint: Path, bank: list[dict[str, Any]], train_pairs: list[dict[str, Any]],
    epochs: int, tmp: Path, lr: float = 1e-3,
) -> ScenarioNetwork:
    """Fine-tune ``checkpoint`` on one user's earlier pairs (same as /user/import)."""
    from src.training.train import train_scenario_model

    out = tmp / "personalized.pt"
    train_scenario_model(
        train_pairs,
        bank,
        epochs=epochs,
        batch_size=min(8, max(1, len(train_pairs))),
        lr=lr,
        save_path=out,
        bank_mgr=CandidateBankManager(bank_path=tmp / "train_bank.json"),
        init_from=checkpoint,
    )
    return load_model(out)


def evaluate_fixed_set(
    checkpoint: Path, fixed_set: dict[str, Any], personalize_epochs: int = 5,
    users: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Score a checkpoint on the frozen test set using the served (personalized) path."""
    total: dict[str, list[float]] = {}
    per_user: dict[str, Any] = {}
    for user, block in fixed_set["users"].items():
        if users and user not in users:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            if personalize_epochs > 0 and block.get("train_pairs"):
                model = personalize(Path(checkpoint), block["bank"], block["train_pairs"],
                                    personalize_epochs, Path(tmp))
            else:
                model = load_model(Path(checkpoint))
        rows = evaluate_pairs(model, block["bank"], block["test_pairs"])
        per_user[user] = summarize(rows)
        total = _merge(total, rows)
    return {"overall": summarize(total), "per_user": per_user}


def evaluate_zero_shot(checkpoint: Path, bank: list[dict[str, Any]], pairs: list[dict[str, Any]]) -> dict[str, Any]:
    return summarize(evaluate_pairs(load_model(Path(checkpoint)), bank, pairs))
