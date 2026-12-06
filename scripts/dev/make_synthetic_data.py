"""Generate a small, clearly-labelled SYNTHETIC dataset for offline development.

The real datasets live on the DagsHub DVC remote (`dvc pull`). This script is
only for machines that cannot reach DagsHub / Chess.com / Lichess (CI forks,
sandboxes) so the serving, monitoring and retraining code can be exercised.
Every record is tagged ``"_source": "synthetic"`` and the script refuses to
overwrite existing files unless ``--force`` is passed, so real data is never
clobbered by accident.

Usage:
    python scripts/dev/make_synthetic_data.py [--force]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import chess

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data.blunder_detector import clock_to_bucket, rating_to_band  # noqa: E402

RAW = ROOT / "data" / "raw"
BANK = ROOT / "data" / "candidate_bank"
USERS = {"bonc_1": 1350, "1tshassan": 1150}
BASE_PLAYERS = ["thibault", "annamuzychuk"]


def _fmt_clock(seconds: float) -> str:
    seconds = max(0.0, seconds)
    m, s = divmod(int(seconds), 60)
    return f"0:{m:02d}:{s:02d}"


def _play_game(rng: random.Random, plies: int) -> tuple[list[chess.Move], list[float], list[float]]:
    board = chess.Board()
    moves: list[chess.Move] = []
    w_clock, b_clock = 600.0, 600.0
    w_clocks, b_clocks = [], []
    for _ in range(plies):
        legal = list(board.legal_moves)
        if not legal:
            break
        captures = [m for m in legal if board.is_capture(m)]
        move = rng.choice(captures) if captures and rng.random() < 0.4 else rng.choice(legal)
        spend = rng.uniform(2, 25)
        if board.turn == chess.WHITE:
            w_clock -= spend
            w_clocks.append(max(1.0, w_clock))
            b_clocks.append(b_clock)
        else:
            b_clock -= spend
            b_clocks.append(max(1.0, b_clock))
            w_clocks.append(w_clock)
        moves.append(move)
        board.push(move)
    return moves, w_clocks, b_clocks


def _pgn(white: str, black: str, w_elo: int, b_elo: int, result: str, day: int,
         moves: list[chess.Move], w_clocks: list[float], b_clocks: list[float]) -> str:
    board = chess.Board()
    tokens = []
    for i, move in enumerate(moves):
        san = board.san(move)
        clk = w_clocks[i] if board.turn == chess.WHITE else b_clocks[i]
        prefix = f"{board.fullmove_number}. " if board.turn == chess.WHITE else f"{board.fullmove_number}... "
        tokens.append(f"{prefix}{san} {{[%clk {_fmt_clock(clk)}]}}")
        board.push(move)
    headers = (
        f'[Event "Synthetic"]\n[Site "synthetic"]\n[Date "2026.{1 + day // 28:02d}.{1 + day % 28:02d}"]\n'
        f'[White "{white}"]\n[Black "{black}"]\n[Result "{result}"]\n'
        f'[WhiteElo "{w_elo}"]\n[BlackElo "{b_elo}"]\n[TimeControl "600"]\n\n'
    )
    return headers + " ".join(tokens) + f" {result}\n"


def _scenarios(rng: random.Random, moves, w_clocks, b_clocks, color: str,
               opp_rating: int, owner: str, seen: set[str], k: int) -> list[dict]:
    board = chess.Board()
    positions = []
    for i, move in enumerate(moves):
        turn = "white" if board.turn == chess.WHITE else "black"
        if turn == color and i > 6:
            clock = w_clocks[i] if color == "white" else b_clocks[i]
            positions.append((board.fen(), clock, i + 1, board.san(move)))
        board.push(move)
    rng.shuffle(positions)
    out = []
    for fen, clock, ply, san in positions:
        if fen in seen or len(out) >= k:
            continue
        seen.add(fen)
        reason = "Tactical deterioration"
        if clock < 45:
            reason = "Time scramble blunder (<45s)"
        elif ply > 60:
            reason = "Endgame miscalculation"
        out.append({
            "fen": fen, "player_color": color, "clock_remaining": round(clock, 1),
            "clock_bucket": clock_to_bucket(clock), "opponent_rating": opp_rating,
            "opponent_rating_band": rating_to_band(opp_rating), "blunder_move": san,
            "cp_drop": round(rng.uniform(150, 600), 1), "win_prob_drop": round(rng.uniform(0.2, 0.6), 3),
            "reason": reason, "ply": ply, "owner": owner, "_source": "synthetic",
        })
    return out


def build_user(username: str, rating: int, rng: random.Random, n_games: int = 30):
    games, bank, seen = [], [], set()
    for g in range(n_games):
        color = "white" if g % 2 == 0 else "black"
        opp = rating + rng.randint(-200, 200)
        moves, wc, bc = _play_game(rng, rng.randint(40, 90))
        lost = rng.random() < 0.6
        result = ("0-1" if color == "white" else "1-0") if lost else ("1-0" if color == "white" else "0-1")
        white, black = (username, f"opp{g}") if color == "white" else (f"opp{g}", username)
        w_elo, b_elo = (rating, opp) if color == "white" else (opp, rating)
        pgn = _pgn(white, black, w_elo, b_elo, result, g, moves, wc, bc)
        games.append({
            "url": f"https://synthetic.local/{username}/{g}", "time_class": "rapid", "time_control": "600",
            "white": {"username": white, "rating": w_elo}, "black": {"username": black, "rating": b_elo},
            "result": result, "pgn": pgn, "_source": "synthetic",
        })
        bank += _scenarios(rng, moves, wc, bc, color, opp, username, seen, k=rng.randint(1, 3))
    return games, bank


def build_base(rng: random.Random, n_games: int = 40):
    games, bank, seen = [], [], set()
    for g in range(n_games):
        a, b = BASE_PLAYERS[g % 2], BASE_PLAYERS[(g + 1) % 2]
        moves, wc, bc = _play_game(rng, rng.randint(40, 90))
        w_elo, b_elo = rng.randint(1500, 2400), rng.randint(1500, 2400)
        pgn = _pgn(a, b, w_elo, b_elo, "0-1", g, moves, wc, bc)
        games.append({"pgn": pgn, "white": {"username": a}, "black": {"username": b},
                      "_target_username": a, "_source": "synthetic"})
        bank += _scenarios(rng, moves, wc, bc, "white", b_elo, "__base__", seen, k=rng.randint(1, 3))
    return games, bank


def _write(path: Path, data, force: bool) -> None:
    if path.exists() and not force:
        print(f"skip (exists): {path.relative_to(ROOT)}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)} ({len(data)} records)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="overwrite existing files")
    args = parser.parse_args()
    rng = random.Random(7)
    for user, rating in USERS.items():
        games, bank = build_user(user, rating, rng)
        _write(RAW / f"{user}_games.json", games, args.force)
        _write(BANK / "users" / f"{user}.json", bank, args.force)
        if user == "bonc_1":
            _write(BANK / "legal_positions.json", bank, args.force)
    games, bank = build_base(rng)
    _write(RAW / "lichess_base_games.json", games, args.force)
    _write(BANK / "lichess_base.json", bank, args.force)


if __name__ == "__main__":
    main()
