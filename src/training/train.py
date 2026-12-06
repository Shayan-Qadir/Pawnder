"""
Training Pipeline for Scenario Prediction Network
Logs metrics and parameters, saves checkpoints.
"""
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Optional
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.config import settings, MODELS_DIR, USER_MODEL_DIR
from src.models.scenario_network import ScenarioNetwork
from src.training.dataset import HistoryScenarioDataset, CandidateBankManager

logger = logging.getLogger(__name__)


def train_scenario_model(
    train_samples: list[dict[str, Any]],
    candidate_bank: list[dict[str, Any]],
    epochs: int = 5,
    batch_size: int = 8,
    lr: float = 1e-3,
    save_path: Optional[Path] = None,
    bank_mgr: Optional[CandidateBankManager] = None,
    init_from: Optional[Path] = None,
    persist_bank: bool = False,
    metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Trains multi-task scenario network.

    ``bank_mgr`` controls which bank the candidate embeddings are read from and
    written to. Callers for named users pass a private manager so their data
    never overwrites the global demo bank. ``init_from`` optionally fine-tunes
    an existing checkpoint instead of starting from random weights.
    """
    # Deterministic initialisation/shuffling so dvc repro reproduces the
    # committed checkpoint and the documented offline metrics.
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bank_mgr = bank_mgr or CandidateBankManager()
    if persist_bank:
        bank_mgr.save_candidates(candidate_bank)
    else:
        bank_mgr.candidates = candidate_bank

    model = ScenarioNetwork(
        board_embedding_dim=settings.EMBEDDING_DIM,
        history_hidden_dim=settings.HISTORY_HIDDEN_DIM,
        num_clock_buckets=len(settings.CLOCK_BUCKETS),
        num_rating_bands=len(settings.RATING_BANDS),
    )

    if init_from is not None and Path(init_from).exists():
        checkpoint = torch.load(init_from, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info("Fine-tuning from checkpoint %s", init_from)

    model = model.to(device)

    # The board encoder MUST stay trainable. The ranking score is dominated by
    # board similarity (history_similarity_weight=10), so a frozen encoder
    # leaves that signal at random-init noise and every FEN looks identical.
    # Recompute candidate embeddings each epoch so they track the encoder as
    # it learns instead of going stale.
    dataset = HistoryScenarioDataset(
        train_samples, board_encoder=model.board_encoder, trainable=True
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    criterion_ce = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history_loss = []
    model.train()

    for epoch in range(epochs):
        model.train()

        epoch_loss = 0.0
        for batch in dataloader:
            history = batch["history"].to(device)
            target_cand = batch["target_candidate_idx"].to(device)
            target_clock = batch["target_clock_bucket"].to(device)
            target_rating = batch["target_rating_band"].to(device)

            optimizer.zero_grad()
            # Fresh graph per batch so the encoder can learn from retrieval
            # without reusing a freed autograd graph across batches.
            batch_embeddings = bank_mgr.compute_embeddings(
                model.board_encoder, device=str(device), trainable=True
            ).to(device)
            outputs = model(history, batch_embeddings)

            loss_retrieval = criterion_ce(outputs["retrieval_logits"], target_cand)
            loss_clock = criterion_ce(outputs["clock_logits"], target_clock)
            loss_rating = criterion_ce(outputs["rating_logits"], target_rating)

            total_loss = loss_retrieval + 0.5 * loss_clock + 0.5 * loss_rating
            total_loss.backward()
            optimizer.step()

            epoch_loss += total_loss.item()

        avg_loss = epoch_loss / max(1, len(dataloader))
        history_loss.append(avg_loss)
        logger.info(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")

    # Save model
    out_path = save_path or (MODELS_DIR / "scenario_model.pt")
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "epochs": epochs,
        "final_loss": history_loss[-1] if history_loss else 0.0,
        "candidate_count": len(candidate_bank),
        "bank_md5": hashlib.md5(
            json.dumps(candidate_bank, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }
    if metadata:
        checkpoint.update(metadata)
    # Write-then-rename: the API may torch.load this path at any moment.
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, out_path)

    return {
        "status": "success",
        "final_loss": history_loss[-1] if history_loss else 0.0,
        "model_path": str(out_path),
    }


def train_personalized_model(
    username: str,
    bank: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    """Fine-tune the Lichess-pretrained base model on one player's Chess.com pairs.

    The global checkpoint is the base model trained on Lichess games, so a
    personalized model never depends on the player's data alone. Returns
    ``None`` when there is not enough data, so serving falls back to the base
    model while still restricting retrieval to this player's bank.
    """
    if len(pairs) < 2 or len(bank) < 2:
        return None

    from src.registry.model_registry import champion_checkpoint, get_registry

    bank_mgr = CandidateBankManager.for_user(username)
    # Fine-tune from whatever version is champion right now, and remember it,
    # so a later promotion/rollback can tell this private model is stale.
    global_checkpoint = champion_checkpoint()
    base_version = get_registry().champion_version()
    out_path = USER_MODEL_DIR / f"{username}.pt"

    result = train_scenario_model(
        pairs,
        bank,
        epochs=5,
        batch_size=min(8, max(1, len(pairs))),
        lr=1e-3,
        save_path=out_path,
        bank_mgr=bank_mgr,
        init_from=global_checkpoint if global_checkpoint.exists() else None,
        metadata={"base_version": base_version, "owner": username},
    )
    result["owner"] = username
    result["base_version"] = base_version
    result["personalized"] = True
    return result
