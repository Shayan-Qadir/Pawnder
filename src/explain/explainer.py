"""Explanations for a served scenario.

The ranker's score for candidate *c* is additive:

    score(c) = cos(q(history), e(c))  +  w * cos(e(last_blunder), e(c))

where ``q`` is the learned GRU query and ``e`` the CNN board embedding. That
lets us explain a prediction exactly rather than approximately:

* **confidence**: softmax probability of the chosen drill, plus the top-5
  alternatives with their probabilities;
* **score components**: how much of the score came from the learned history
  pattern vs. raw similarity to the player's most recent blunder;
* **history influence**: occlusion. Remove one past blunder at a time and
  measure how much the chosen drill's score drops;
* **board saliency map**: gradient x input of the chosen drill's score with
  respect to the 8x8x14 board tensor, summed per square;
* **auxiliary heads**: predicted clock-pressure bucket and opponent band.
"""
from __future__ import annotations

from typing import Any

import chess
import torch
import torch.nn.functional as F

from src.config import settings
from src.models.board_encoder import fen_to_tensor
from src.models.scenario_network import ScenarioNetwork


def _score_parts(model: ScenarioNetwork, history: torch.Tensor, cand: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (query_similarity, weighted history_similarity) for all candidates."""
    user_rep = model.history_gru(history)
    query = F.normalize(model.retrieval_proj(user_rep), p=2, dim=-1)
    norm_c = F.normalize(cand, p=2, dim=-1)
    q_sim = torch.matmul(query, norm_c.T)
    last = history[:, -1, : cand.shape[-1]]
    h_sim = torch.matmul(F.normalize(last, p=2, dim=-1), norm_c.T) * model.history_similarity_weight
    return q_sim[0], h_sim[0]


def _saliency(model: ScenarioNetwork, history: torch.Tensor, fen: str, mirrored: bool) -> dict[str, float]:
    board_t = fen_to_tensor(fen).unsqueeze(0).requires_grad_(True)
    encoder = model.board_encoder
    encoder.eval()
    emb = encoder(board_t)
    q_sim, h_sim = _score_parts(model, history.detach(), emb)
    (q_sim[0] + h_sim[0]).backward()
    # Gradient x input over the 12 piece planes: non-zero only where a piece
    # stands, so the map answers "which pieces drove this drill's score".
    heat = (board_t.grad[0] * board_t.detach()[0])[:12].abs().sum(dim=0)
    peak = float(heat.max()) or 1.0
    out: dict[str, float] = {}
    for row in range(8):
        for col in range(8):
            square = (7 - row) * 8 + col
            if mirrored:
                square = chess.square_mirror(square)
            out[chess.square_name(square)] = round(float(heat[row, col]) / peak, 3)
    return out


def explain(
    model: ScenarioNetwork,
    history: torch.Tensor,
    cand_embeddings: torch.Tensor,
    candidates: list[dict[str, Any]],
    chosen: int,
    history_steps: list[dict[str, Any]],
    mirrored: bool = False,
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        out = model(history, cand_embeddings)
        logits = out["retrieval_logits"][0]
        probs = torch.softmax(logits, dim=-1)
        q_sim, h_sim = _score_parts(model, history, cand_embeddings)

        k = min(5, len(candidates))
        top = torch.topk(probs, k)
        alternatives = [
            {
                "rank": r + 1,
                "probability": round(float(p), 4),
                "reason": candidates[i].get("reason", ""),
                "clock_bucket": candidates[i].get("clock_bucket"),
                "opponent_rating_band": candidates[i].get("opponent_rating_band"),
                "fen": candidates[i]["fen"],
                "selected": int(i) == chosen,
            }
            for r, (p, i) in enumerate(zip(top.values.tolist(), top.indices.tolist()))
        ]

        # Occlusion over the real (non-padded) history steps.
        n_real = min(len(history_steps), history.shape[1])
        base = float(logits[chosen])
        influence = []
        for j in range(n_real):
            pos = history.shape[1] - n_real + j
            occluded = history.clone()
            occluded[:, pos, :] = 0.0
            drop = base - float(model(occluded, cand_embeddings)["retrieval_logits"][0, chosen])
            step = history_steps[-n_real:][j]
            influence.append({
                "step": j + 1,
                "reason": step.get("reason", ""),
                "clock_remaining": step.get("clock_remaining"),
                "ply": step.get("ply"),
                "fen": step.get("fen"),
                "raw_score_drop": round(drop, 4),
            })
        total = sum(abs(s["raw_score_drop"]) for s in influence) or 1.0
        for s in influence:
            s["influence"] = round(s["raw_score_drop"] / total, 3)

        clock_p = torch.softmax(out["clock_logits"][0], dim=-1).tolist()
        band_p = torch.softmax(out["rating_logits"][0], dim=-1).tolist()
        entropy = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum())
        max_entropy = float(torch.log(torch.tensor(float(len(candidates))))) or 1.0

    saliency = _saliency(model, history, candidates[chosen]["fen"], mirrored)
    return {
        "confidence": round(float(probs[chosen]), 4),
        "uncertainty": round(entropy / max_entropy, 3) if len(candidates) > 1 else 0.0,
        "bank_size": len(candidates),
        "top_alternatives": alternatives,
        "score_components": {
            "learned_history_pattern": round(float(q_sim[chosen]), 4),
            "similarity_to_last_blunder": round(float(h_sim[chosen]), 4),
            "total": round(float(logits[chosen]), 4),
        },
        "history_influence": influence,
        "saliency": saliency,
        "predicted_clock_bucket": {b: round(p, 3) for b, p in zip(settings.CLOCK_BUCKETS, clock_p)},
        "predicted_rating_band": {b: round(p, 3) for b, p in zip(settings.RATING_BANDS, band_p)},
        "methods": {
            "confidence": "softmax over the player's private bank",
            "history_influence": "occlusion (remove one past blunder, measure score drop)",
            "saliency": "gradient x input on the 8x8x14 board tensor",
        },
    }
