"""Champion / challenger model registry with safe promotion and rollback.

Two layers, kept in sync:

1. A local manifest (``models_saved/registry/manifest.json``) plus immutable
   ``vN.pt`` copies. This is what the API serves from: it works offline, is
   written atomically, and survives an MLflow outage.
2. The MLflow Model Registry. Every version is logged as a run with its
   metrics and checkpoint artifact, and the ``champion`` / ``challenger``
   aliases are moved on promotion and rollback so the history is auditable in
   the MLflow UI.

``models_saved/scenario_model.pt`` stays the DVC-tracked output of the
Deliverable 1 pipeline. It is registered as v1 on bootstrap and is never
overwritten by runtime promotions.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from src.config import MODELS_DIR, REGISTRY_DIR, settings

logger = logging.getLogger(__name__)

MANIFEST_NAME = "manifest.json"
DVC_CHECKPOINT = MODELS_DIR / "scenario_model.pt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    os.replace(tmp, path)


def atomic_copy(src: Path, dst: Path) -> None:
    """Copy via temp file + os.replace so readers never see a partial file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp")
    os.close(fd)
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


class ModelRegistry:
    def __init__(self, root: Optional[Path] = None, use_mlflow: Optional[bool] = None):
        self.root = Path(root) if root else REGISTRY_DIR
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / MANIFEST_NAME
        if use_mlflow is None:
            use_mlflow = os.getenv("PAWNDER_REGISTRY_MLFLOW", "1") != "0"
        self.use_mlflow = use_mlflow

    # ------------------------------------------------------------------ io
    def load(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {
                "model_name": settings.REGISTERED_MODEL_NAME,
                "champion": None,
                "previous_champion": None,
                "versions": {},
                "events": [],
            }
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def _save(self, manifest: dict[str, Any]) -> None:
        atomic_write_json(self.manifest_path, manifest)

    def mtime(self) -> float:
        try:
            return self.manifest_path.stat().st_mtime
        except FileNotFoundError:
            return 0.0

    # -------------------------------------------------------------- queries
    def champion_version(self) -> Optional[int]:
        champ = self.load().get("champion")
        return int(champ) if champ is not None else None

    def version_info(self, version: int) -> dict[str, Any]:
        return self.load()["versions"][str(version)]

    def champion_path(self) -> Optional[Path]:
        """Checkpoint currently serving traffic (falls back to the DVC output)."""
        manifest = self.load()
        champ = manifest.get("champion")
        if champ is not None:
            path = self.root / manifest["versions"][str(champ)]["file"]
            if path.exists():
                return path
        return DVC_CHECKPOINT if DVC_CHECKPOINT.exists() else None

    # ------------------------------------------------------------ mutations
    def bootstrap(self) -> Optional[int]:
        """Register the DVC-tracked checkpoint as v1 champion on first use."""
        manifest = self.load()
        if manifest.get("champion") is not None or not DVC_CHECKPOINT.exists():
            return manifest.get("champion")
        version = self.register(
            DVC_CHECKPOINT,
            source="dvc:train_base",
            metrics={},
            notes="Deliverable 1 checkpoint (dvc repro train_base)",
        )
        self.promote(version, reason="bootstrap from DVC checkpoint")
        return version

    def register(
        self,
        checkpoint: Path,
        source: str,
        metrics: dict[str, Any],
        notes: str = "",
        params: Optional[dict[str, Any]] = None,
        reference_profile: Optional[dict[str, Any]] = None,
    ) -> int:
        manifest = self.load()
        version = max([int(v) for v in manifest["versions"]] or [0]) + 1
        file_name = f"v{version}.pt"
        atomic_copy(Path(checkpoint), self.root / file_name)
        if reference_profile is not None:
            atomic_write_json(self.root / f"v{version}_reference.json", reference_profile)
        entry = {
            "version": version,
            "file": file_name,
            "sha256": sha256(self.root / file_name),
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source": source,
            "status": "challenger",
            "metrics": metrics,
            "params": params or {},
            "notes": notes,
            "mlflow_version": None,
        }
        entry["mlflow_version"] = self._mlflow_register(self.root / file_name, entry)
        manifest["versions"][str(version)] = entry
        manifest["events"].append(self._event("register", to=version, reason=source))
        self._save(manifest)
        self._mlflow_alias("challenger", entry.get("mlflow_version"))
        return version

    def promote(self, version: int, reason: str) -> None:
        manifest = self.load()
        key = str(version)
        if key not in manifest["versions"]:
            raise KeyError(f"Unknown model version {version}")
        old = manifest.get("champion")
        if old is not None and str(old) != key:
            manifest["versions"][str(old)]["status"] = "archived"
            manifest["previous_champion"] = old
        manifest["versions"][key]["status"] = "champion"
        manifest["champion"] = version
        manifest["events"].append(self._event("promote", frm=old, to=version, reason=reason))
        self._save(manifest)
        if old is not None and str(old) != key:
            self._mlflow_tag(manifest["versions"][str(old)].get("mlflow_version"), "archived")
        self._mlflow_alias("champion", manifest["versions"][key].get("mlflow_version"))
        logger.info("Promoted model v%s (previous champion v%s): %s", version, old, reason)

    def reject(self, version: int, reason: str) -> None:
        manifest = self.load()
        manifest["versions"][str(version)]["status"] = "rejected"
        manifest["events"].append(
            self._event("reject", frm=version, to=manifest.get("champion"), reason=reason)
        )
        self._save(manifest)
        self._mlflow_tag(manifest["versions"][str(version)].get("mlflow_version"), "rejected")

    def rollback(self, to_version: Optional[int] = None, reason: str = "manual rollback") -> int:
        """Restore a previous champion. Defaults to the one before the current."""
        manifest = self.load()
        current = manifest.get("champion")
        target = to_version if to_version is not None else manifest.get("previous_champion")
        if target is None:
            archived = [
                int(v) for v, e in manifest["versions"].items()
                if e["status"] == "archived" and int(v) != current
            ]
            target = max(archived) if archived else None
        if target is None or str(target) not in manifest["versions"]:
            raise ValueError("No earlier champion to roll back to")
        if current is not None:
            manifest["versions"][str(current)]["status"] = "rolled_back"
        manifest["versions"][str(target)]["status"] = "champion"
        manifest["champion"] = int(target)
        manifest["previous_champion"] = current
        manifest["events"].append(self._event("rollback", frm=current, to=int(target), reason=reason))
        self._save(manifest)
        if current is not None:
            self._mlflow_tag(manifest["versions"][str(current)].get("mlflow_version"), "rolled_back")
        self._mlflow_alias("champion", manifest["versions"][str(target)].get("mlflow_version"))
        logger.warning("Rolled back champion v%s -> v%s: %s", current, target, reason)
        return int(target)

    def reference_profile(self, version: Optional[int] = None) -> Optional[dict[str, Any]]:
        version = version if version is not None else self.champion_version()
        if version is None:
            return None
        path = self.root / f"v{version}_reference.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    @staticmethod
    def _event(action: str, frm: Any = None, to: Any = None, reason: str = "") -> dict[str, Any]:
        return {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "action": action,
            "from": frm,
            "to": to,
            "reason": reason,
        }

    # --------------------------------------------------------------- mlflow
    def _client(self):
        if not self.use_mlflow:
            return None
        try:
            from src.tracking import setup
            from mlflow.tracking import MlflowClient

            setup()
            return MlflowClient()
        except Exception as exc:  # pragma: no cover - registry is best effort
            logger.warning("MLflow unavailable, using local manifest only: %s", exc)
            return None

    def _mlflow_register(self, path: Path, entry: dict[str, Any]) -> Optional[str]:
        client = self._client()
        if client is None:
            return None
        try:
            import mlflow

            name = settings.REGISTERED_MODEL_NAME
            try:
                client.create_registered_model(name)
            except Exception:
                pass
            with mlflow.start_run(
                run_name=f"registry_v{entry['version']}",
                tags={"project": "pawnder", "stage": "registry", "source": entry["source"]},
            ) as run:
                mlflow.log_params({"local_version": entry["version"], "sha256": entry["sha256"][:16],
                                   **{k: v for k, v in (entry.get("params") or {}).items()}})
                numeric = {k: float(v) for k, v in entry["metrics"].items() if isinstance(v, (int, float))}
                if numeric:
                    mlflow.log_metrics(numeric)
                mlflow.log_artifact(str(path))
                source = f"{mlflow.get_artifact_uri()}/{path.name}"
                mv = client.create_model_version(name=name, source=source, run_id=run.info.run_id)
            client.set_model_version_tag(name, mv.version, "local_version", str(entry["version"]))
            return str(mv.version)
        except Exception as exc:  # pragma: no cover
            logger.warning("MLflow registration failed (local registry still updated): %s", exc)
            return None

    def _mlflow_alias(self, alias: str, mlflow_version: Optional[str]) -> None:
        if not mlflow_version:
            return
        client = self._client()
        if client is None:
            return
        try:
            client.set_registered_model_alias(settings.REGISTERED_MODEL_NAME, alias, mlflow_version)
            client.set_model_version_tag(settings.REGISTERED_MODEL_NAME, mlflow_version, "status", alias)
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not move MLflow alias %s: %s", alias, exc)

    def _mlflow_tag(self, mlflow_version: Optional[str], status: str) -> None:
        if not mlflow_version:
            return
        client = self._client()
        if client is None:
            return
        try:
            client.set_model_version_tag(settings.REGISTERED_MODEL_NAME, mlflow_version, "status", status)
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not tag MLflow version: %s", exc)


_default: Optional[ModelRegistry] = None


def get_registry() -> ModelRegistry:
    global _default
    if _default is None:
        _default = ModelRegistry()
    return _default


def champion_checkpoint() -> Path:
    """Path every caller should use for 'the production base model'."""
    path = get_registry().champion_path()
    return path if path is not None else DVC_CHECKPOINT


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Inspect or change the model registry")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("bootstrap")
    rb = sub.add_parser("rollback")
    rb.add_argument("--to", type=int, default=None)
    pr = sub.add_parser("promote")
    pr.add_argument("version", type=int)
    args = parser.parse_args()
    reg = get_registry()
    if args.cmd == "bootstrap":
        print("champion:", reg.bootstrap())
    elif args.cmd == "rollback":
        print("champion:", reg.rollback(args.to))
    elif args.cmd == "promote":
        reg.promote(args.version, reason="manual CLI promotion")
    m = reg.load()
    print(json.dumps({k: m[k] for k in ("champion", "previous_champion")}, indent=2))
    for v, e in sorted(m["versions"].items(), key=lambda kv: int(kv[0])):
        print(f"  v{v:<3} {e['status']:<12} {e['source']:<22} mlflow={e.get('mlflow_version')}")
