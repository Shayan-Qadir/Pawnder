"""New data batches waiting to be used by the next retraining run."""
from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

from src.config import INCOMING_DIR, settings
from src.data.validation import validate_candidate_list

CONSUMED_DIR = INCOMING_DIR / "consumed"


def save_batch(batch: dict[str, Any]) -> Path:
    scenarios = validate_candidate_list(batch.get("scenarios", []), label="batch.scenarios")
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", str(batch.get("name", "batch")))[:60]
    INCOMING_DIR.mkdir(parents=True, exist_ok=True)
    path = INCOMING_DIR / f"{time.strftime('%Y%m%dT%H%M%S')}_{name}.json"
    payload = dict(batch, scenarios=scenarios, received=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def pending_batches() -> list[tuple[Path, dict[str, Any]]]:
    out = []
    for path in sorted(INCOMING_DIR.glob("*.json")):
        try:
            out.append((path, json.loads(path.read_text(encoding="utf-8"))))
        except Exception:
            continue
    return out


def mark_consumed(paths: list[Path]) -> None:
    CONSUMED_DIR.mkdir(parents=True, exist_ok=True)
    for path in paths:
        if path.exists():
            shutil.move(str(path), CONSUMED_DIR / path.name)


def pairs_from_sequence(scenarios: list[dict[str, Any]], max_seq_len: int = 5) -> list[dict[str, Any]]:
    """Chronological (earlier blunders -> next blunder) pairs, same as the bank builder.

    Index ``i`` of ``scenarios`` is the target candidate index, so pairs are
    scored against the batch's own bank. Only strictly earlier rows are history.
    """
    pairs = []
    for i in range(1, len(scenarios)):
        target = scenarios[i]
        pairs.append({
            "history": [dict(h) for h in scenarios[max(0, i - max_seq_len):i]],
            "target_candidate_idx": i,
            "target_clock_bucket": target.get("clock_bucket", settings.CLOCK_BUCKETS[0]),
            "target_rating_band": target.get("opponent_rating_band", settings.RATING_BANDS[0]),
        })
    return pairs
