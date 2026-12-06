"""Freeze the evaluation set used by the CI eval gate and by retraining.

The set is built ONCE from the DVC-versioned demo-user datasets and committed
to git (``data/eval/fixed_test_set.json``), so every pull request is judged on
exactly the same examples even after banks change through retraining. Each
user block holds that user's bank plus a chronological 80/20 split of their
(history -> target) pairs: the earlier 80% are used to personalize the
checkpoint under test, the later 20% are scored. No later target can appear in
the personalization data.

Usage (on a machine with the real data, after ``dvc pull``):
    python -m src.evaluation.fixed_test_set build
    python -m src.evaluation.fixed_test_set info
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from src.config import FIXED_TEST_SET_PATH, RAW_DATA_DIR, USER_BANK_DIR
from src.data.validation import ValidationError, validate_candidates, validate_games
from src.training.dataset import build_training_pairs_from_bank

USERS = ("bonc_1", "1tshassan")
TRAIN_FRACTION = 0.8


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def content_hash(fixed_set: dict[str, Any]) -> str:
    """Hash of the examples only, so metadata edits don't change identity."""
    payload = json.dumps(fixed_set["users"], sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build(out: Path = FIXED_TEST_SET_PATH, users: tuple[str, ...] = USERS) -> dict[str, Any]:
    blocks: dict[str, Any] = {}
    sources: dict[str, str] = {}
    synthetic = False
    for user in users:
        raw_path = RAW_DATA_DIR / f"{user}_games.json"
        bank_path = USER_BANK_DIR / f"{user}.json"
        games = validate_games(raw_path)
        bank = validate_candidates(bank_path)
        synthetic |= any(g.get("_source") == "synthetic" for g in games)
        pairs = build_training_pairs_from_bank(games, user, bank)
        split = int(len(pairs) * TRAIN_FRACTION)
        if split < 1 or len(pairs) - split < 1:
            raise ValidationError(f"{user}: only {len(pairs)} pairs, cannot split 80/20")
        blocks[user] = {"bank": bank, "train_pairs": pairs[:split], "test_pairs": pairs[split:]}
        sources[f"{user}_games_md5"] = _md5(raw_path)
        sources[f"{user}_bank_md5"] = _md5(bank_path)

    fixed = {
        "description": "Frozen chronological holdout for the Pawnder eval gate. Do not edit by hand.",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "split": "chronological_80_20_per_user",
        "synthetic": synthetic,
        "sources": sources,
        "users": blocks,
    }
    fixed["content_sha256"] = content_hash(fixed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fixed, indent=1), encoding="utf-8")
    return fixed


def load(path: Path = FIXED_TEST_SET_PATH) -> dict[str, Any]:
    if not path.exists():
        raise SystemExit(
            f"Fixed test set not found at {path}.\n"
            "Build it once from the DVC data: `dvc pull && python -m src.evaluation.fixed_test_set build`, "
            "then commit data/eval/fixed_test_set.json."
        )
    fixed = json.loads(path.read_text(encoding="utf-8"))
    actual = content_hash(fixed)
    if fixed.get("content_sha256") and fixed["content_sha256"] != actual:
        raise SystemExit(
            f"Fixed test set was modified (sha256 {actual[:12]} != recorded "
            f"{fixed['content_sha256'][:12]}). The gate refuses to run on an edited test set."
        )
    return fixed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cmd", choices=["build", "info"])
    args = parser.parse_args()
    if args.cmd == "build":
        fixed = build()
        if fixed["synthetic"]:
            print("WARNING: built from SYNTHETIC data. Do not commit this file; run on real DVC data.",
                  file=sys.stderr)
    fixed = load()
    print(f"fixed test set sha256={fixed['content_sha256'][:16]} synthetic={fixed.get('synthetic')}")
    for user, block in fixed["users"].items():
        print(f"  {user}: bank={len(block['bank'])} train_pairs={len(block['train_pairs'])} "
              f"test_pairs={len(block['test_pairs'])}")


if __name__ == "__main__":
    main()
