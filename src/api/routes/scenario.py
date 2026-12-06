"""
Scenario Routes: Predict and Retrieve Targeted Practice Scenarios
"""
import hashlib
import json
import logging
import random
import re
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import chess
import torch
from fastapi import APIRouter, HTTPException

from src.api.schemas import ScenarioPredictRequest, ScenarioResponse
from src.config import settings, USER_MODEL_DIR
from src.explain.explainer import explain
from src.models.scenario_network import ScenarioNetwork
from src.monitoring import prom
from src.monitoring.drift import category_of, monitor
from src.registry.model_registry import get_registry
from src.models.baseline_knn import BaselineKNNMatcher
from src.training.dataset import CandidateBankManager, encode_history_tensor
from src.api.routes.user import USER_CACHE, _load_profile_from_disk

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/scenario", tags=["Scenario"])

bank_mgr = CandidateBankManager()
baseline = BaselineKNNMatcher()

# Cache candidate embeddings per (model file version, bank) version. The key
# includes the checkpoint's mtime+size, so a promoted/rolled-back champion or a
# re-trained private model can never be served with a stale encoder.
_EMBEDDING_CACHE: dict[str, torch.Tensor] = {}
# Loaded checkpoints keyed the same way (hot reload without a restart).
_MODEL_CACHE: dict[str, tuple[ScenarioNetwork, dict[str, Any]]] = {}

# Recently served FENs per user. Each "Generate New Scenario" click must give
# the player a genuinely different position, not the deterministic argmax one.
_RECENT_SCENARIOS: dict[str, list[str]] = {}
_MAX_RECENT = 8


def get_default_candidates() -> list[dict[str, Any]]:
    return [
        {
            "fen": "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "player_color": "white",
            "clock_remaining": 65.0,
            "clock_bucket": "60-120s",
            "opponent_rating_band": "1200-1400",
            "opponent_rating": 1350,
            "reason": "Italian Game sharp tactical pressure",
        },
        {
            "fen": "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 1 5",
            "player_color": "white",
            "clock_remaining": 42.0,
            "clock_bucket": "30-60s",
            "opponent_rating_band": "1400-1600",
            "opponent_rating": 1520,
            "reason": "Sicilian Defense low-time scramble",
        },
        {
            "fen": "8/5pk1/4p1p1/3pP2p/3P3P/5KP1/8/8 w - - 1 45",
            "player_color": "white",
            "clock_remaining": 25.0,
            "clock_bucket": "0-30s",
            "opponent_rating_band": "1200-1400",
            "opponent_rating": 1280,
            "reason": "Pawn endgame under intense time scramble",
        },
    ]


def _bank_version(candidates: list[dict[str, Any]]) -> str:
    return hashlib.md5(
        json.dumps(candidates, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def _profile_for(username: str) -> Optional[dict[str, Any]]:
    return USER_CACHE.get(username) or _load_profile_from_disk(username)


def _align_color(fen: str, player_color: str) -> tuple[str, str]:
    """Ensure the side to move in the FEN matches the requested player color."""
    board = chess.Board(fen)
    if board.turn == chess.WHITE and player_color != "white":
        return board.mirror().fen(), "black"
    if board.turn == chess.BLACK and player_color != "black":
        return board.mirror().fen(), "white"
    return fen, player_color


def _load_bank(username: str, manager: CandidateBankManager) -> list[dict[str, Any]]:
    """A named user can only ever see scenarios extracted from their own games."""
    candidates = [
        dict(c)
        for c in manager.load_candidates()
        if c.get("owner", username) == username
    ]
    if not candidates:
        raise HTTPException(
            status_code=422,
            detail="No personal scenarios found. Import this player first.",
        )
    return candidates


def _band_midpoint(band: str) -> int:
    match = re.match(r"(\d+)-(\d+)", band or "")
    if match:
        return (int(match.group(1)) + int(match.group(2))) // 2
    if "1800+" in (band or ""):
        return 1900
    if "<1000" in (band or ""):
        return 900
    return 1400


def _scenario_target_elo(
    candidate: dict[str, Any], player_rating: int, clock_bucket: str, rating_band: str
) -> int:
    """Derive Stockfish strength from the drill itself, not a fixed 1400 default.

    The opponent from the player's own game is the main signal (the exact rating
    when available, otherwise the band midpoint); the clock pressure bucket
    adjusts it so a frantic time-scramble drill is a little more forgiving. The
    player's own rating keeps the level relevant to them.
    """
    opponent_rating = candidate.get("opponent_rating")
    band_elo = (
        float(opponent_rating)
        if opponent_rating
        else _band_midpoint(rating_band or candidate.get("opponent_rating_band", ""))
    )
    clock_adj = {
        "0-30s": -150,
        "30-60s": -75,
        "60-120s": 0,
        "120s+": 50,
    }.get(clock_bucket, 0)
    raw = 0.7 * band_elo + 0.3 * player_rating + clock_adj
    return int(max(1000, min(2400, round(raw / 50) * 50)))


def _remember_fen(username: str, fen: str) -> None:
    recent = _RECENT_SCENARIOS.setdefault(username, [])
    recent.append(fen)
    _RECENT_SCENARIOS[username] = recent[-_MAX_RECENT:]


def _pick_varied_index(
    logits: torch.Tensor, candidates: list[dict[str, Any]], username: str
) -> int:
    """Sample from the model ranking while excluding recently served positions.

    Masking the softmax is important: simply zeroing the top probability would
    restart from the same argmax when the model is highly confident, which is
    exactly the \"Generate New Scenario never changes\" bug.
    """
    fens = [c["fen"] for c in candidates]
    scores = torch.nan_to_num(logits[0].float(), nan=0.0, posinf=1e6, neginf=-1e6)
    recent = set(_RECENT_SCENARIOS.get(username, []))
    unseen = [i for i, fen in enumerate(fens) if fen not in recent]
    if not unseen:
        # Every candidate has been seen: start a fresh cycle rather than repeat.
        _RECENT_SCENARIOS[username] = []
        unseen = list(range(len(fens)))

    masked = torch.full_like(scores, -1e9)
    masked[unseen] = scores[unseen]
    probs = torch.softmax(masked, dim=-1)
    if not bool(torch.isfinite(probs).all()) or probs.sum().item() <= 0:
        probs = torch.zeros_like(scores)
        probs[unseen] = 1.0 / len(unseen)

    idx = int(torch.multinomial(probs, 1).item())
    _remember_fen(username, fens[idx])
    return idx


def _pick_varied_candidate(
    candidates: list[dict[str, Any]],
    username: str,
    preferred: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Non-neural equivalent of _pick_varied_index (baseline / fallback)."""
    recent = set(_RECENT_SCENARIOS.get(username, []))
    pool = [c for c in candidates if c["fen"] not in recent] or list(candidates)
    if preferred is not None:
        chosen = next(
            (c for c in pool if c["fen"] == preferred.get("fen")), pool[0]
        )
    else:
        chosen = random.choice(pool)
    _remember_fen(username, chosen["fen"])
    return chosen


def _file_key(path: Path) -> str:
    st = path.stat()
    return f"{path}:{st.st_mtime_ns}:{st.st_size}"


def _load_model(path: Path) -> tuple[ScenarioNetwork, dict[str, Any], str]:
    key = _file_key(path)
    hit = _MODEL_CACHE.get(key)
    if hit is None:
        model = ScenarioNetwork(
            board_embedding_dim=settings.EMBEDDING_DIM,
            history_hidden_dim=settings.HISTORY_HIDDEN_DIM,
        )
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        meta = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}
        if len(_MODEL_CACHE) > 32:
            _MODEL_CACHE.clear()
        hit = _MODEL_CACHE[key] = (model, meta)
    return hit[0], hit[1], key


def _resolve_model(username: str) -> tuple[Optional[Path], str, Optional[int], bool]:
    """Pick the checkpoint to serve: (path, kind, champion_version, private_stale).

    A private model is only used if it was fine-tuned from the CURRENT
    champion. After a promotion or rollback it is stale, so the champion
    serves until the player re-imports (which re-personalizes from it).
    """
    registry = get_registry()
    champion_version = registry.champion_version()
    champion_path = registry.champion_path()
    personal = USER_MODEL_DIR / f"{username}.pt"
    if personal.exists():
        try:
            _, meta, _ = _load_model(personal)
            base = meta.get("base_version")
            fresh = base == champion_version or (base is None and champion_version in (None, 1))
            if fresh:
                return personal, "private", champion_version, False
            if champion_path is not None:
                return champion_path, "global", champion_version, True
        except Exception as exc:  # pragma: no cover - corrupt private model
            logger.warning("Ignoring unreadable private model for %s: %s", username, exc)
    return champion_path, "global", champion_version, False


def _history_steps(username: str) -> list[dict[str, Any]]:
    profile = _profile_for(username)
    history = profile.get("sample_blunders", []) if profile else []
    rating = float(profile.get("player_rating", 1300.0)) if profile else 1300.0
    steps = []
    for blunder in history[-5:]:
        step = dict(blunder)
        step.setdefault("player_rating", rating)
        steps.append(step)
    return steps


def _observe(steps: list[dict[str, Any]], selected: dict[str, Any], kind: str,
             version: Optional[int], confidence: Optional[float]) -> None:
    """Feed the drift monitor and Prometheus; never let monitoring break serving."""
    try:
        if steps:
            monitor.observe_inputs(steps, source="predict")
        monitor.observe_prediction(confidence, selected.get("clock_bucket", "60-120s"),
                                   category_of(selected.get("reason", "")), version)
        prom.PREDICTIONS.labels(kind, str(version)).inc()
        if confidence is not None:
            prom.CONFIDENCE.observe(confidence)
        from src.retraining.controller import maybe_auto_trigger

        maybe_auto_trigger(monitor.report())
    except Exception as exc:  # pragma: no cover
        logger.warning("monitoring hook failed: %s", exc)


def _respond(selected: dict[str, Any], player_rating: int, reason: str, **extra: Any) -> ScenarioResponse:
    fen, color = _align_color(selected["fen"], selected.get("player_color", "white"))
    clock_bucket = selected.get("clock_bucket", "60-120s")
    rating_band = selected.get("opponent_rating_band", "1200-1400")
    return ScenarioResponse(
        scenario_id=str(uuid.uuid4())[:8],
        fen=fen,
        player_color=color,
        clock_remaining=float(selected.get("clock_remaining", 60.0)),
        clock_bucket=clock_bucket,
        opponent_rating_band=rating_band,
        target_elo=_scenario_target_elo(selected, player_rating, clock_bucket, rating_band),
        reason=reason,
        **extra,
    )


@router.post("/predict", response_model=ScenarioResponse)
def predict_scenario(req: ScenarioPredictRequest):
    """
    Predicts a scenario conditioned on the player's history and explains it
    (confidence, top alternatives, score decomposition, history influence and a
    board saliency map). The returned `target_elo` is part of the scenario, and
    consecutive calls avoid recently served positions.
    """
    username = (req.username or "").strip().lower()
    if not username:
        raise HTTPException(
            status_code=422,
            detail="Enter your Chess.com username before generating a scenario.",
        )

    manager = CandidateBankManager.for_user(username)
    candidates = _load_bank(username, manager)

    profile = _profile_for(username)
    player_rating = int(profile.get("player_rating", req.player_rating)) if profile else int(req.player_rating)
    prefix = "[Personalized]"
    steps = _history_steps(username)

    if req.use_baseline:
        baseline.fit(candidates)
        matched = baseline.predict(player_rating=player_rating, avg_clock=60.0)
        selected = _pick_varied_candidate(candidates, username, preferred=matched)
        _observe(steps, selected, "baseline", None, None)
        return _respond(
            selected, player_rating,
            f"{prefix} [Baseline KNN] {selected.get('reason', 'Scenario matched from rating profile')}",
            model_kind="baseline",
        )

    model_path, kind, champion_version, stale = _resolve_model(username)
    if model_path is not None and model_path.exists():
        try:
            start = time.perf_counter()
            model, meta, model_key = _load_model(model_path)
            cache_key = f"{model_key}:{_bank_version(candidates)}"
            cand_embeddings = _EMBEDDING_CACHE.get(cache_key)
            if cand_embeddings is None:
                cand_embeddings = manager.compute_embeddings(model.board_encoder, device="cpu")
                _EMBEDDING_CACHE[cache_key] = cand_embeddings
            else:
                manager.embeddings = cand_embeddings

            history = (
                encode_history_tensor(steps, model.board_encoder, max_seq_len=5)
                if steps
                else torch.zeros((1, 5, settings.EMBEDDING_DIM + 3), dtype=torch.float32)
            )
            with torch.no_grad():
                outputs = model(history, cand_embeddings)
                best_idx = _pick_varied_index(outputs["retrieval_logits"], candidates, username)
            best_idx = min(best_idx, len(candidates) - 1)
            selected = candidates[best_idx]

            fen, _ = _align_color(selected["fen"], selected.get("player_color", "white"))
            explanation = None
            if req.explain:
                explanation = explain(model, history, cand_embeddings, candidates, best_idx, steps,
                                      mirrored=fen != selected["fen"])
            elapsed = time.perf_counter() - start
            prom.INFERENCE_LATENCY.labels(kind).observe(elapsed)
            confidence = explanation["confidence"] if explanation else float(
                torch.softmax(outputs["retrieval_logits"][0], -1)[best_idx])
            _observe(steps, selected, kind, champion_version, confidence)

            label = "Neural Model" + (" - private" if kind == "private" else "")
            return _respond(
                selected, player_rating,
                f"{prefix} [{label}] {selected.get('reason', 'High evaluation deterioration stretch')}",
                model_kind=kind,
                model_version=champion_version,
                private_model_stale=stale,
                confidence=round(confidence, 4),
                inference_ms=round(elapsed * 1000, 2),
                explanation=explanation,
            )
        except Exception as exc:  # pragma: no cover - defensive serving fallback
            logger.warning("Neural prediction failed: %s", exc)

    # Fallback: still only this player's own bank.
    selected = _pick_varied_candidate(candidates, username, preferred=candidates[0])
    _observe(steps, selected, "fallback", champion_version, None)
    return _respond(
        selected, player_rating,
        f"{prefix} {selected.get('reason', 'Critical game continuation')}",
        model_kind="fallback",
    )
