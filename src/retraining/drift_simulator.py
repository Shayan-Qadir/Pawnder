"""Generate a new data batch whose distribution is shifted away from training.

Scenario: Pawnder starts receiving players from a different population: much
stronger opponents (1800-2300), long games that reach endgames (ply 70-120,
little material left) and severe time trouble (3-40 s on the clock). Every
monitored input feature moves, so the drift detector should fire and the
champion's clock-pressure / opponent-band heads become wrong for this data.

Positions come from seeded random legal play, so they are always legal and
never overlap the frozen test set. Like real imports, each simulated game
contributes several blunders a few plies apart (a time scramble rarely costs
just one move), in chronological order. Rows are tagged ``_source: simulated``.
"""
from __future__ import annotations

import random
from typing import Any

import chess

from src.data.blunder_detector import clock_to_bucket, rating_to_band

PROFILES = {
    # name: (clock range s, opponent rating range, ply range)
    "time_scramble_endgame": ((3.0, 40.0), (1800, 2300), (70, 120)),
}


def _play(rng: random.Random, board: chess.Board, plies: int) -> str:
    """Advance ``board`` by random legal moves; captures are favoured so endgames appear."""
    last_san = ""
    for _ in range(plies):
        legal = list(board.legal_moves)
        if not legal:
            break
        caps = [m for m in legal if board.is_capture(m)]
        move = rng.choice(caps) if caps and rng.random() < 0.6 else rng.choice(legal)
        last_san = board.san(move)
        board.push(move)
    return last_san


def build_drift_batch(n: int = 100, seed: int = 2026, profile: str = "time_scramble_endgame",
                      owner: str = "drift_batch", per_game: int = 4) -> dict[str, Any]:
    (clock_lo, clock_hi), rating_rng, ply_rng = PROFILES[profile]
    rng = random.Random(seed)
    scenarios: list[dict[str, Any]] = []
    seen: set[str] = set()
    player_rating = 1500
    while len(scenarios) < n:
        board = chess.Board()
        ply = rng.randint(*ply_rng)
        san = _play(rng, board, ply)
        opp = rng.randint(*rating_rng)
        clock = rng.uniform(clock_lo + (clock_hi - clock_lo) / 2, clock_hi)
        for _ in range(per_game):
            if board.is_game_over() or not board.is_valid() or len(scenarios) >= n:
                break
            fen = board.fen()
            if fen not in seen:
                seen.add(fen)
                reason = "Time scramble blunder (<45s)" if clock < 45 else (
                    "Endgame miscalculation" if ply > 60 else "Tactical deterioration")
                scenarios.append({
                    "fen": fen,
                    "player_color": "white" if board.turn == chess.WHITE else "black",
                    "clock_remaining": round(clock, 1),
                    "clock_bucket": clock_to_bucket(clock),
                    "opponent_rating": opp,
                    "opponent_rating_band": rating_to_band(opp),
                    "player_rating": player_rating,
                    "blunder_move": san,
                    "cp_drop": round(rng.uniform(150, 700), 1),
                    "win_prob_drop": round(rng.uniform(0.2, 0.7), 3),
                    "reason": reason,
                    "ply": ply,
                    "owner": owner,
                    "_source": "simulated",
                })
            step = rng.choice([2, 4, 6])
            san = _play(rng, board, step)
            ply += step
            clock = max(clock_lo, clock - rng.uniform(2, (clock_hi - clock_lo) / per_game))
    return {"name": f"{profile}_{seed}", "profile": profile, "owner": owner, "scenarios": scenarios}
