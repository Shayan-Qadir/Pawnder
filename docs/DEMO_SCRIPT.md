# 5-minute demo video script

Setup before recording:
* Open four browser tabs: the **app** (`http://<host>/`), **Grafana** (`:3001`), **MLflow** (`:5000` → Models → `pawnder-scenario-ranker`), and the GitHub repo **Actions / PR** page.
* Press *Reset drift window* in the MLOps tab so the drift panel starts green.
* Make sure the retrain cooldown shows 0 s. Set `retrain.cooldown_seconds` lower for the recording if you need to.

| Time | Show | Say |
|---|---|---|
| **0:00–0:20** | README architecture diagram | "Pawnder serves a personalized chess-drill ranker behind FastAPI. It has eval-gated CI/CD, Prometheus and Grafana monitoring, and a closed retraining loop with an MLflow registry." |
| **0:20–1:20** · *live prediction* | App → type a Chess.com username → **Import & Practice** | "It pulls my games, Stockfish finds my blunders, and a private model is fine-tuned from the champion." Scroll to **Why this drill?**: the confidence vs. uniform chance, the score split, which past blunders drove the pick, and the top-5 alternatives. Click **Show board saliency map** to show the red squares the model attended to. Play one move against Stockfish. |
| **1:20–2:00** · *CI gate* | GitHub → a PR that changes `train.lr` to `0.5` in `params.yaml` → Actions run | "Every PR runs unit tests, data validation, and the eval gate. The gate scores the production champion and this PR's retrained challenger on the frozen test set in the same job." Open the bot comment showing the ❌ table (on our data the bad learning rate wrecks the clock/rating heads) and that **deploy was skipped and merge is blocked**. Briefly show a green PR for contrast. |
| **2:00–2:50** · *drift alert* | MLOps tab → **1. Feed drifted batch** | "This is a new population: opponents rated 1800 and above, under 40 seconds on the clock, in endgames." The drift table turns red: PSI and KS p-value per feature. Switch to **Grafana**: *Input drift = DRIFT*, the PSI lines cross the 0.2 threshold, and Prometheus `/alerts` shows **PawnderInputDrift firing**. |
| **2:50–3:50** · *retraining trigger* | MLOps tab → Retraining card | "Drift started a retraining run automatically, as a background process with a lock and a cooldown." Show the steps advancing: training the challenger, evaluating on the frozen set, evaluating on the new-data holdout. Then show the comparison table: the challenger is not worse on the frozen set and is much better on the new data (clock-pressure accuracy goes up). |
| **3:50–4:30** · *promotion* | Registry card + MLflow tab | Outcome **PROMOTED**; v2 is now the `champion` and v1 is `archived`. In MLflow, refresh the model page: the **@champion alias moved to the new version**. In the app, generate a scenario for `drift_demo` and the badge now says *registry v2*. That is the hot reload, with no restart. Grafana shows the champion-changed annotation. |
| **4:30–5:00** · *safe rollback* | MLOps tab → **Retrain with a bad challenger** → then **Roll back champion** | "A deliberately bad challenger is **rejected** because it regresses on the frozen test set, so production is untouched." Then click **Roll back** and v1 is champion again; the event log shows promote → reject → rollback. Close with: "Every step is in the registry history and in Grafana." |

Backup if the live retrain is slow: run `python scripts/simulate_drift.py --api http://<host> --token $OPS_TOKEN --watch` in a terminal beforehand and record the finished state. The status card and the MLflow history still show every step.
