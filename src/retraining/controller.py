"""API-side control of the retraining loop.

* ``start_retrain`` launches ``python -m src.retraining.pipeline`` as a child
  process (training never runs on a request thread) behind a lock + cooldown.
* ``maybe_auto_trigger`` is called after every drift report: when dataset
  drift is detected and auto-retraining is on, it starts a run by itself.
* ``Watcher`` polls the child process and the registry manifest: it updates
  Prometheus counters when a run finishes and, when the champion changes
  (promotion or rollback), swaps the drift reference and resets the window so
  the API hot-reloads without a restart.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Optional

from src.config import BASE_DIR, MONITORING_DIR, settings
from src.data.chess_com_client import load_params
from src.monitoring import prom
from src.registry.model_registry import get_registry
from src.retraining.pipeline import LOCK_PATH, read_status, write_status

logger = logging.getLogger(__name__)
LOG_PATH = MONITORING_DIR / "retrain.log"

_lock = threading.Lock()
_proc: Optional[subprocess.Popen] = None
_proc_trigger = "manual"


def _cfg() -> dict[str, Any]:
    return load_params().get("retrain", {})


def is_running() -> bool:
    return _proc is not None and _proc.poll() is None


def wait_until_idle(timeout: float = 20.0) -> bool:
    """The pipeline writes 'finished' just before it exits; give it a moment."""
    deadline = time.time() + timeout
    while is_running() and time.time() < deadline:
        if read_status().get("state") not in ("finished", "failed"):
            return False
        time.sleep(0.25)
    return not is_running()


def auto_enabled() -> bool:
    return settings.AUTO_RETRAIN and bool(_cfg().get("auto", True))


def cooldown_remaining() -> float:
    status = read_status()
    last = status.get("finished_ts") or status.get("started_ts") or 0
    return max(0.0, float(_cfg().get("cooldown_seconds", 300)) - (time.time() - float(last)))


def _clear_stale_lock() -> None:
    """A killed pipeline can leave its lock behind; remove it if the PID is gone."""
    if not LOCK_PATH.exists() or is_running():
        return
    try:
        pid = int(LOCK_PATH.read_text().strip() or 0)
        os.kill(pid, 0)  # raises if the process no longer exists
    except (ValueError, ProcessLookupError, PermissionError, OSError):
        LOCK_PATH.unlink(missing_ok=True)


def start_retrain(trigger: str, reason: str, sabotage: bool = False, respect_cooldown: bool = False) -> dict[str, Any]:
    global _proc, _proc_trigger
    with _lock:
        _clear_stale_lock()
        if is_running() or LOCK_PATH.exists():
            return {"started": False, "message": "a retraining run is already in progress"}
        if respect_cooldown and cooldown_remaining() > 0:
            return {"started": False, "message": f"cooldown: {cooldown_remaining():.0f}s left"}
        MONITORING_DIR.mkdir(parents=True, exist_ok=True)
        log = open(LOG_PATH, "a", encoding="utf-8")
        log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} trigger={trigger} reason={reason}\n")
        log.flush()
        cmd = [sys.executable, "-m", "src.retraining.pipeline", "--trigger", trigger, "--reason", reason]
        if shutil.which("nice"):
            cmd = ["nice", "-n", "10", *cmd]  # keep serving latency flat while training
        if sabotage:
            cmd.append("--sabotage")
        write_status(state="starting", step="spawning retraining process", trigger=trigger, reason=reason,
                     started_ts=time.time(), outcome=None, error=None, sabotage=sabotage)
        _proc = subprocess.Popen(cmd, cwd=BASE_DIR, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, "PYTHONUNBUFFERED": "1"})
        _proc_trigger = trigger
        prom.RETRAIN_IN_PROGRESS.set(1)
        logger.warning("Retraining started (pid %s, trigger=%s): %s", _proc.pid, trigger, reason)
        return {"started": True, "pid": _proc.pid, "message": "retraining started"}


def maybe_auto_trigger(report: dict[str, Any]) -> Optional[dict[str, Any]]:
    if not report.get("drift_detected") or not auto_enabled() or is_running():
        return None
    if cooldown_remaining() > 0:
        return None
    # Drift from live traffic alone raises the alert, but retraining needs NEW
    # labelled data; without a pending batch there is nothing to learn from.
    from src.retraining.batches import pending_batches

    if not pending_batches():
        return None
    features = ", ".join(report.get("drifted_features", []))
    return start_retrain("drift", f"drift detected on {features} (share={report.get('drift_share')})",
                         respect_cooldown=True)


class Watcher(threading.Thread):
    def __init__(self, interval: float = 3.0):
        super().__init__(daemon=True, name="pawnder-watcher")
        self.interval = interval
        self._champion: Optional[int] = None
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def sync_champion(self) -> None:
        from src.monitoring.drift import monitor

        registry = get_registry()
        champion = registry.champion_version()
        prom.CHAMPION_VERSION.set(champion or 0)
        if champion != self._champion:
            first = self._champion is None
            self._champion = champion
            monitor.set_reference(registry.reference_profile(champion), champion)
            if not first:
                monitor.reset()  # new champion: start a fresh live window
                logger.warning("Champion changed -> v%s; drift reference reloaded", champion)

    def poll_process(self) -> None:
        global _proc
        if _proc is not None and _proc.poll() is not None:
            status = read_status()
            if status.get("state") not in ("finished", "failed"):
                # Process died without reporting (killed, OOM): never leave "running".
                write_status(state="failed", step="process exited", outcome="failed",
                             error=f"retraining process exited with code {_proc.returncode}",
                             finished_ts=time.time())
                status = read_status()
            outcome = status.get("outcome") or ("failed" if _proc.returncode else "unknown")
            prom.RETRAIN_RUNS.labels(outcome, _proc_trigger).inc()
            if outcome == "promoted":
                prom.PROMOTIONS.inc()
            elif outcome == "rolled_back":
                prom.PROMOTIONS.inc()
                prom.ROLLBACKS.labels("automatic_canary").inc()
            prom.RETRAIN_IN_PROGRESS.set(0)
            logger.warning("Retraining finished: %s (%s)", outcome, status.get("why"))
            _proc = None

    def run(self) -> None:  # pragma: no cover - timing loop
        while not self._stop.is_set():
            try:
                self.poll_process()
                self.sync_champion()
            except Exception as exc:
                logger.warning("watcher error: %s", exc)
            self._stop.wait(self.interval)


watcher = Watcher()
