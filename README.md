# Pawnder: personalized chess-pressure drills, with full MLOps

Pawnder imports a player's Chess.com games and finds the positions where they blundered. A history-conditioned ranker (a CNN board encoder plus a GRU over past blunders), pretrained on Lichess and fine-tuned per player, then picks which of those positions the player should drill next. The player replays it against a Stockfish engine set to the strength of the original opponent.

* **Deliverable 1** covers the leak-free, versioned and reproducible training pipeline. See [`docs/DELIVERABLE1_OVERVIEW.md`](docs/DELIVERABLE1_OVERVIEW.md).
* **Deliverable 2** (this README) covers production serving with explanations, eval-gated CI/CD, live observability, and closed-loop retraining with promotion and rollback.

| Item | Link |
|---|---|
| Live app | `http://<your-vm-dns>.<region>.cloudapp.azure.com` (see [deployment guide](docs/DEPLOYMENT_AZURE.md)) |
| Grafana dashboard | `http://<vm>:3001` (anonymous read-only) |
| MLflow registry | `http://<vm>:5000` (model `pawnder-scenario-ranker`, aliases `champion` / `challenger`) |
| Demo video script | [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) |

---

## Architecture (Deliverable 2)

```
 Browser ──► nginx (React UI) ──/api──► FastAPI (1 worker)  ──/metrics──► Prometheus ──► Grafana
                                          │  predict + explain            ▲ alert rules
                                          │  drift monitor (PSI + KS) ────┘
                                          │       │ drift detected (auto, lock + cooldown)
                                          │       ▼
                                          │  retraining subprocess: challenger = fine-tune(champion,
                                          │       base + new batch) → score both on frozen test set
                                          │       + new-batch holdout → promote | reject → canary
                                          │       → auto-rollback on failure
                                          ▼
                        models_saved/registry/manifest.json  ◄──sync──►  MLflow Model Registry
                        (vN.pt, champion pointer, events)                (aliases: champion/challenger)

 GitHub PR ─► unit tests ─► dvc pull + data validation ─► eval gate (champion vs challenger on the
              frozen test set) ─► [main only] deploy to Azure VM over SSH ─► /health smoke test
```

## How each Deliverable 2 requirement is met

| Requirement | Implementation |
|---|---|
| **Containerized inference service** | `Dockerfile.api` (FastAPI + Stockfish + CPU torch, serving-only deps in `requirements-serve.txt`), orchestrated with `docker-compose.yml` on an Azure VM. |
| **Functional UI with live inputs** | React app (`frontend/`). Enter a Chess.com username, get a drill, play it against Stockfish. |
| **Model explanations** | Every `/api/scenario/predict` response includes an `explanation` (`src/explain/explainer.py`): **softmax confidence** and top-5 alternatives, an **exact split of the score** (learned GRU pattern vs. similarity to the last blunder), **occlusion influence** of each past blunder, a **gradient×input saliency map** drawn as a heatmap on the board, and the clock-pressure and opponent-band heads. UI: `components/ExplanationPanel.tsx`. |
| **CI: unit tests, data validation, eval gate on every PR** | `.github/workflows/ci.yml` runs these jobs: `unit-tests` (hermetic pytest), `frontend` (tsc + build), `data-validation` (`dvc pull` + `src/data/validation.py` + frozen-set hash check), and `eval-gate`. |
| **Block deployment if worse than production** | The `eval-gate` job pulls the **champion** checkpoint from the base branch's `dvc.lock` and **retrains the challenger** from the PR's code and params. It scores both *in the same job* on the frozen test set `data/eval/fixed_test_set.json` using `src/evaluation/gate.py`, and exits with code 1 if any gated metric (top-5, category, clock-bucket acc, rating-band acc) drops by more than `gate.tolerance`, legality falls below 100%, or latency exceeds 150 ms. The `deploy` job `needs:` the gate, and branch protection makes the gate a required check. The gate table is posted on the PR. |
| **Latency, error-rate, drift monitoring** | `src/monitoring/prom.py` exposes HTTP latency histograms per route, 5xx counters, inference latency, confidence, predictions per model version, **PSI and KS p-value per input feature**, a drift flag, and retrain, promotion and rollback counters. Prometheus alert rules live in `monitoring/prometheus/alerts.yml`. Grafana provisions the dashboard `monitoring/grafana/dashboards/pawnder.json`. |
| **Closed-loop retraining** | `POST /api/ops/simulate-drift` (or `/api/monitoring/batch` for a real new batch) sends data to validation, the incoming store and the drift monitor. On drift, `src/retraining/controller.py` starts `src/retraining/pipeline.py`, which trains the challenger, compares it with the champion, then **promotes** it or **rejects** it. A post-promotion **canary** check triggers an **automatic rollback** if it fails. Manual rollback is available from the Ops panel or with `python -m src.registry.model_registry rollback`. |
| **Registry** | `src/registry/model_registry.py` keeps an atomic local manifest (the serving source of truth, works offline) and mirrors every version, metric and alias move to the MLflow Model Registry. The API hot-reloads the champion without a restart, and per-user models fine-tuned from an older champion are detected as stale. |

---

## Run it locally in VS Code (Windows / macOS / Linux)

```powershell
git clone https://github.com/Shayan-Qadir/Pawnder.git ; cd Pawnder ; code .
py -3.12 -m venv .venv ; .\.venv\Scripts\Activate.ps1          # macOS/Linux: python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <dagshub-user>
dvc remote modify origin --local password <dagshub-token>
dvc pull                                                      # datasets + champion checkpoint
```
Put `stockfish.exe` in `bin\` (or have `stockfish` on PATH). Then:

* **F5 → "API (uvicorn, port 8000)"** (`.vscode/launch.json`). Docs at http://localhost:8000/docs, metrics at http://localhost:8000/metrics.
* **Terminal → Run Task → "Frontend: npm run dev"** (run `npm install` in `frontend/` once). Then open http://localhost:3000. The **MLOps** tab is the Ops control room.
* Tests: `pytest -q`. They are hermetic and never touch your real data, registry or Chess.com.

Full stack with monitoring: `cp .env.example .env` then `docker compose up -d --build`. The UI is on `WEB_PORT`, Grafana on 3001, Prometheus on 9090 and MLflow on 5000.

### One-time setup before opening the first PR (on real data)
```bash
python -m src.evaluation.fixed_test_set build      # freezes the chronological holdout of the demo users
python -m src.training.train_base --out models_saved/challenger.pt --no-register
python -m src.evaluation.gate --champion models_saved/scenario_model.pt \
       --challenger models_saved/challenger.pt --write-benchmark   # records benchmarks/production.json
git add data/eval/fixed_test_set.json benchmarks/production.json && git commit -m "Freeze eval set"
```
`fixed_test_set.json` is committed to git on purpose: it is small, CI needs it without credentials, and any edit shows up in the PR diff. The gate also refuses a file whose content hash doesn't match.

### Useful commands
| Command | What it does |
|---|---|
| `python -m src.evaluation.gate --champion A.pt --challenger B.pt` | Run the CI gate locally |
| `python -m src.retraining.pipeline --trigger manual [--sabotage]` | Run a retrain cycle (`--sabotage` trains a deliberately bad challenger, which must be rejected) |
| `python -m src.registry.model_registry status \| rollback [--to N] \| promote N` | Inspect or change the registry |
| `python scripts/simulate_drift.py --api http://<host> --token <OPS_TOKEN> --watch` | Feed a drifted batch to any deployment and follow the retrain |
| `python scripts/dev/make_synthetic_data.py` | Offline synthetic data for machines without DagsHub access (never commit it) |

---

## Key design decisions

* **Champion vs. challenger are always scored in the same process.** CI never compares against a number produced on another machine, because Windows and Linux CPUs give slightly different floats. `benchmarks/production.json` is a human-readable record only. `gate.tolerance = 0.05` is about one held-out pair (n≈29).
* **Promotion needs two things:** no regression on the frozen test set, *and* an improvement of at least `retrain.min_improvement` on the held-out 30% of the new data. A challenger that only fits the new data, or only overfits it, is rejected.
* **Training never runs on a request thread.** Retraining runs in a niced subprocess behind a file lock and a cooldown, and the API polls its status file.
* **Single uvicorn worker.** The drift window, Prometheus collectors and retrain controller are in-process state.
* **Ops endpoints are protected** by `OPS_TOKEN` (`X-Ops-Token` header) whenever it is set. Always set it on a public VM.
* **Simulated drift is labelled as such.** `src/retraining/drift_simulator.py` reaches legal positions by seeded random play, and its rows carry `_source: simulated`. It models a new population with 1800-2300 opponents, severe time trouble and endgames, and never overlaps the frozen test set.

## Repository layout (new in Deliverable 2)
```
src/explain/explainer.py        confidence, score split, occlusion, saliency
src/monitoring/{prom,drift}.py  Prometheus metrics, PSI/KS drift monitor
src/registry/model_registry.py  champion/challenger manifest + MLflow aliases, rollback
src/evaluation/                 shared metrics, frozen test set, CI gate
src/retraining/                 drift simulator, batches, pipeline (subprocess), controller
src/api/routes/ops.py           /api/ops/*, /api/monitoring/*
monitoring/                     Prometheus config + alert rules, Grafana provisioning + dashboard
.github/workflows/ci.yml        tests → data validation → eval gate → deploy
docs/DEPLOYMENT_AZURE.md        step-by-step Azure for Students deployment
docs/DEMO_SCRIPT.md             5-minute demo video script
```
