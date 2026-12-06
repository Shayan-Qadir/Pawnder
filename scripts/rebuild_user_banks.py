"""Rebuild the demo users' private blunder banks from their DVC-versioned raw games.

Use this when data/candidate_bank/users/<user>.json is missing from the DVC
remote (it was `dvc add`-ed but never `dvc push`-ed). It runs exactly the
extraction /api/user/import performs on a first import (losses first, up to
MAX_IMPORT_ANALYSIS_GAMES games, Stockfish blunder detection, owner tagging),
but reads ONLY data/raw/<user>_games.json, with no live Chess.com fetch, so the
result is reproducible from versioned inputs.

    python scripts/rebuild_user_banks.py                 # bonc_1 and 1tshassan
    python scripts/rebuild_user_banks.py --users bonc_1
    python scripts/rebuild_user_banks.py --force         # overwrite existing banks

Then version and upload the result:
    dvc add data/candidate_bank/users/bonc_1.json data/candidate_bank/users/1tshassan.json
    dvc push
    git add data/candidate_bank/users/*.dvc && git commit -m "Rebuild demo user banks from raw games"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api.routes.user import (  # noqa: E402  (same helpers as the import endpoint)
    MAX_IMPORT_ANALYSIS_GAMES,
    _get_analysis_engine,
    _is_loss,
    _player_rating,
)
from src.config import RAW_DATA_DIR, USER_BANK_DIR  # noqa: E402
from src.data.blunder_detector import BlunderDetector  # noqa: E402
from src.data.game_parser import GameParser  # noqa: E402


def rebuild(username: str, force: bool) -> int:
    out = USER_BANK_DIR / f"{username}.json"
    if out.exists() and not force:
        print(f"skip {username}: {out.relative_to(ROOT)} exists (use --force)")
        return 0
    raw_path = RAW_DATA_DIR / f"{username}_games.json"
    if not raw_path.exists():
        raise SystemExit(f"{raw_path} not found. Run `dvc pull` first.")
    games = json.loads(raw_path.read_text(encoding="utf-8"))

    parsed_by_idx = {}
    for i, raw in enumerate(games):
        parsed = GameParser.parse_pgn(raw.get("pgn", ""), target_username=username) if raw.get("pgn") else None
        if parsed:
            parsed_by_idx[i] = parsed
    if not parsed_by_idx:
        raise SystemExit(f"{username}: no parseable games in {raw_path}")

    order = [i for i, g in enumerate(games) if _is_loss(g, username)] + \
            [i for i, g in enumerate(games) if not _is_loss(g, username)]
    targets = order[:MAX_IMPORT_ANALYSIS_GAMES]

    engine = _get_analysis_engine()
    if engine is None or not getattr(engine, "binary_path", None):
        print("WARNING: Stockfish not found; using the weak fallback engine. "
              "Put stockfish.exe in bin/ for faithful results.", file=sys.stderr)
    detector = BlunderDetector(engine_evaluator=engine)

    bank, seen = [], set()
    for n, i in enumerate(targets, 1):
        if i not in parsed_by_idx:
            continue
        print(f"  {username}: analyzing game {n}/{len(targets)} ...", flush=True)
        for blunder in detector.extract_scenarios_from_game(parsed_by_idx[i]):
            if blunder["fen"] not in seen:
                seen.add(blunder["fen"])
                bank.append(blunder)

    rating = _player_rating(list(parsed_by_idx.values()), username)
    for blunder in bank:
        blunder["owner"] = username
        blunder.setdefault("player_rating", rating)
        blunder.setdefault("_source", "chesscom")

    if len(bank) < 2:
        raise SystemExit(f"{username}: only {len(bank)} blunders extracted; validation needs >= 2")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bank, indent=2), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}: {len(bank)} scenarios from {len(targets)} games")
    return len(bank)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--users", nargs="+", default=["bonc_1", "1tshassan"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for user in args.users:
        rebuild(user.lower(), args.force)


if __name__ == "__main__":
    main()
