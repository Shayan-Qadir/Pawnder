"""Live input and prediction drift detection (PSI + Kolmogorov-Smirnov).

Reference = the distribution of blunder scenarios the champion was trained on
(stored next to each registry version). Live window = the blunder histories the
model actually receives at /api/scenario/predict, scenarios extracted at
/api/user/import, and rows of new batches posted to /api/monitoring/batch.

A feature is drifted when PSI > ``psi_threshold`` or (numeric only) the KS
p-value < ``ks_pvalue``. Dataset drift is declared when the share of drifted
input features reaches ``drift_share_threshold``. Results are exported as
Prometheus gauges and drive the automatic retraining trigger.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Iterable, Optional

import chess
import numpy as np
from scipy import stats

from src.config import CANDIDATE_BANK_DIR, MONITORING_DIR, USER_BANK_DIR

REFERENCE_USERS = ("bonc_1", "1tshassan")
from src.data.chess_com_client import load_params
from src.monitoring import prom

logger = logging.getLogger(__name__)

NUMERIC = ("clock_remaining", "opponent_rating", "ply", "material")
CATEGORICAL = ("clock_bucket", "category")
PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
REFERENCE_CAP = 3000


def _band_mid(band: str) -> float:
    m = re.match(r"(\d+)-(\d+)", band or "")
    if m:
        return (int(m.group(1)) + int(m.group(2))) / 2
    return 1900.0 if "1800+" in (band or "") else 900.0 if "<1000" in (band or "") else 1300.0


def category_of(reason: str) -> str:
    reason = (reason or "").lower()
    if "time" in reason:
        return "time_scramble"
    if "endgame" in reason:
        return "endgame"
    if "tactical" in reason:
        return "tactical"
    return "other"


def scenario_features(s: dict[str, Any]) -> dict[str, Any]:
    opp = s.get("opponent_rating") or _band_mid(s.get("opponent_rating_band", ""))
    try:
        board = chess.Board(s.get("fen", chess.STARTING_FEN))
        material = sum(PIECE_VALUES.get(p.piece_type, 0) for p in board.piece_map().values())
    except ValueError:
        material = 0
    return {
        "clock_remaining": float(s.get("clock_remaining", 300.0)),
        "opponent_rating": float(opp),
        "ply": float(s.get("ply", 30)),
        "material": float(material),
        "clock_bucket": s.get("clock_bucket", "60-120s"),
        "category": category_of(s.get("reason", "")),
    }


def build_reference(scenarios: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = [scenario_features(s) for s in scenarios]
    if len(rows) > REFERENCE_CAP:
        rng = np.random.default_rng(0)
        rows = [rows[i] for i in rng.choice(len(rows), REFERENCE_CAP, replace=False)]
    return {
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n": len(rows),
        "numeric": {f: [r[f] for r in rows] for f in NUMERIC},
        "categorical": {f: [r[f] for r in rows] for f in CATEGORICAL},
    }


def default_reference() -> dict[str, Any]:
    """Training banks of the Deliverable 1 pipeline (base + demo users)."""
    scenarios: list[dict[str, Any]] = []
    paths = [CANDIDATE_BANK_DIR / "lichess_base.json"] + [USER_BANK_DIR / f"{u}.json" for u in REFERENCE_USERS]
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                scenarios += [d for d in data if isinstance(d, dict) and "fen" in d]
        except Exception:
            continue
    return build_reference(scenarios)


def psi_numeric(ref: np.ndarray, cur: np.ndarray, bins: int = 5) -> float:
    # Few quantile bins on purpose: PSI's small-sample bias is ~(bins-1)/n, so
    # 10 bins on a 30-row window reads ~0.3 ("drift") on identical data.
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.array([ref.min() - 1e-9, ref.min() + 1e-9, ref.max() + 1e-9])
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / max(1, len(ref))
    c = np.histogram(cur, edges)[0] / max(1, len(cur))
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref: list[str], cur: list[str]) -> float:
    cats = sorted(set(ref) | set(cur))
    r = np.array([ref.count(k) for k in cats], dtype=float) / max(1, len(ref))
    c = np.array([cur.count(k) for k in cats], dtype=float) / max(1, len(cur))
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


class DriftMonitor:
    def __init__(self, reference: Optional[dict[str, Any]] = None, log_path: Optional[Path] = None):
        cfg = load_params().get("monitoring", {})
        self.window_size = int(cfg.get("window_size", 500))
        self.min_samples = int(cfg.get("min_samples", 30))
        self.psi_threshold = float(cfg.get("psi_threshold", 0.2))
        self.ks_pvalue = float(cfg.get("ks_pvalue", 0.01))
        self.share_threshold = float(cfg.get("drift_share_threshold", 0.5))
        self._lock = threading.Lock()
        self.inputs: deque[dict[str, Any]] = deque(maxlen=self.window_size)
        self.predictions: deque[dict[str, Any]] = deque(maxlen=self.window_size)
        self.reference = reference
        self.reference_version: Optional[int] = None
        self.log_path = log_path or (MONITORING_DIR / "observations.jsonl")
        self._last_report: Optional[dict[str, Any]] = None
        self._last_at = 0.0

    # --------------------------------------------------------------- state
    def set_reference(self, reference: Optional[dict[str, Any]], version: Optional[int] = None) -> None:
        with self._lock:
            self.reference = reference
            self.reference_version = version
            self._last_report = None

    def reset(self) -> None:
        with self._lock:
            self.inputs.clear()
            self.predictions.clear()
            self._last_report = None
        self._export(self.report(force=True))

    def _ensure_reference(self) -> dict[str, Any]:
        if self.reference is None:
            self.reference = default_reference()
        return self.reference

    def observe_inputs(self, scenarios: Iterable[dict[str, Any]], source: str) -> int:
        """Add NEW positions to the window. A FEN already in the window is
        skipped, so one player clicking "Generate" repeatedly (same 5-blunder
        history every time) cannot fake a distribution shift."""
        with self._lock:
            present = {r.get("fen") for r in self.inputs}
            rows = []
            for s in scenarios:
                fen = s.get("fen")
                if fen in present:
                    continue
                present.add(fen)
                rows.append(dict(scenario_features(s), fen=fen, source=source, ts=time.time()))
            self.inputs.extend(rows)
            self._last_report = None
        self._append_log("input", rows)
        return len(rows)

    def observe_prediction(self, confidence: Optional[float], clock_bucket: str, category: str,
                           model_version: Optional[int]) -> None:
        row = {"confidence": confidence, "clock_bucket": clock_bucket, "category": category,
               "model_version": model_version, "ts": time.time()}
        with self._lock:
            self.predictions.append(row)
            self._last_report = None

    def _append_log(self, kind: str, rows: list[dict[str, Any]]) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps({"kind": kind, **r}) + "\n")
        except Exception:  # pragma: no cover - logging must never break serving
            pass

    # -------------------------------------------------------------- report
    def report(self, force: bool = False) -> dict[str, Any]:
        with self._lock:
            if not force and self._last_report and time.time() - self._last_at < 2.0:
                return self._last_report
            inputs = list(self.inputs)
            preds = list(self.predictions)
        ref = self._ensure_reference()
        features: dict[str, Any] = {}
        status = "ok"
        if ref.get("n", 0) < 5:
            status = "no_reference"  # training banks missing (run `dvc pull`)
        elif len(inputs) < self.min_samples:
            status = "insufficient_data"
        else:
            for f in NUMERIC:
                r = np.asarray(ref["numeric"].get(f, []), dtype=float)
                c = np.asarray([row[f] for row in inputs], dtype=float)
                if len(r) < 5:
                    continue
                psi = psi_numeric(r, c)
                ks = stats.ks_2samp(r, c)
                features[f] = {
                    "type": "numeric", "psi": round(psi, 4), "ks_pvalue": float(f"{ks.pvalue:.3g}"),
                    "ref_mean": round(float(r.mean()), 2), "live_mean": round(float(c.mean()), 2),
                    "drifted": bool(psi > self.psi_threshold or ks.pvalue < self.ks_pvalue),
                }
            for f in CATEGORICAL:
                r_cat = list(ref["categorical"].get(f, []))
                c_cat = [row[f] for row in inputs]
                if not r_cat:
                    continue
                psi = psi_categorical(r_cat, c_cat)
                features[f] = {
                    "type": "categorical", "psi": round(psi, 4), "ks_pvalue": None,
                    "ref_dist": _dist(r_cat), "live_dist": _dist(c_cat),
                    "drifted": bool(psi > self.psi_threshold),
                }
        drifted = [f for f, v in features.items() if v["drifted"]]
        share = len(drifted) / len(features) if features else 0.0
        conf = [p["confidence"] for p in preds if p.get("confidence") is not None]
        report = {
            "status": status,
            "n_inputs": len(inputs),
            "n_predictions": len(preds),
            "min_samples": self.min_samples,
            "reference_n": ref.get("n", 0),
            "reference_version": self.reference_version,
            "thresholds": {"psi": self.psi_threshold, "ks_pvalue": self.ks_pvalue,
                           "drift_share": self.share_threshold},
            "features": features,
            "drifted_features": drifted,
            "drift_share": round(share, 3),
            "drift_detected": bool(features) and share >= self.share_threshold,
            "prediction": {
                "mean_confidence": round(float(np.mean(conf)), 4) if conf else None,
                "served_clock_buckets": _dist([p["clock_bucket"] for p in preds]),
                "served_categories": _dist([p["category"] for p in preds]),
            },
            "sources": _dist([row.get("source", "?") for row in inputs]),
        }
        with self._lock:
            self._last_report, self._last_at = report, time.time()
        self._export(report)
        return report

    @staticmethod
    def _export(report: dict[str, Any]) -> None:
        prom.DRIFT_WINDOW.labels("inputs").set(report["n_inputs"])
        prom.DRIFT_WINDOW.labels("predictions").set(report["n_predictions"])
        prom.DRIFT_SHARE.set(report["drift_share"])
        prom.DRIFT_DETECTED.set(1.0 if report["drift_detected"] else 0.0)
        for name in (*NUMERIC, *CATEGORICAL):
            v = report["features"].get(name)
            prom.FEATURE_PSI.labels(name).set(v["psi"] if v else 0.0)
            prom.FEATURE_DRIFTED.labels(name).set(1.0 if v and v["drifted"] else 0.0)
            if name in NUMERIC:
                prom.FEATURE_KS_P.labels(name).set(v["ks_pvalue"] if v else 1.0)


def _dist(values: list[Any]) -> dict[str, float]:
    if not values:
        return {}
    keys = sorted(set(map(str, values)))
    return {k: round(sum(1 for v in values if str(v) == k) / len(values), 3) for k in keys}


monitor = DriftMonitor()
