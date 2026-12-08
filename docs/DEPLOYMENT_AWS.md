# Deployment — AWS (production)

Pawnder runs on a single EC2 instance in `ap-southeast-2` (Sydney). GitHub Actions
builds, gates and deploys it from `main`.

## Host

| Item | Value |
|---|---|
| Instance | `i-093c7d936ffb33989` (`pawnder-vm`), `m7i-flex.large`, Ubuntu 26.04 |
| Static address | Elastic IP `13.238.244.26` (survives stop/start) |
| SSH user | `ubuntu` |
| Deploy key | `pawnder-deploy` (ed25519), public half in `/home/ubuntu/.ssh/authorized_keys` |
| App directory | `/home/ubuntu/Pawnder` (git clone, branch `main`) |
| Services | `docker compose`: backend 8000, frontend 80, mlflow 5000, prometheus 9090, grafana 3001 |
| Secrets on the host | `~/Pawnder/.env` (not in git) and `~/Pawnder/.dvc/config.local` (DagsHub credentials) |

Ports 80, 443, 3001, 5000 and 9090 are reachable from the internet; `OPS_TOKEN`
protects `/api/ops/*` and `/api/monitoring/batch`.

## Pipeline

`.github/workflows/ci.yml`, triggered on push to `main`, pull requests to `main`,
and manual dispatch:

1. **unit-tests** — Stockfish + `pytest` (44 tests).
2. **frontend** — `npm ci && npm run build` (type-check included).
3. **data-validation** — `dvc pull`, schema/FEN/range checks, frozen-test-set hash check.
4. **eval-gate** — retrains a challenger, scores it against the production checkpoint
   from the base commit on the frozen test set, fails on regression.
5. **deploy** — SSH to the Elastic IP, `git reset --hard origin/main`, `dvc pull`,
   `docker compose up -d --build`, then a `/health` smoke test.

Deploy only runs on `push` to `main` and only if every job above succeeded.

## Repository secrets

| Secret | Purpose |
|---|---|
| `DAGSHUB_USER` / `DAGSHUB_TOKEN` | pull DVC-tracked datasets from the DagsHub remote |
| `AWS_VM_HOST` | Elastic IP (or the instance public DNS name) |
| `AWS_VM_USER` | `ubuntu` |
| `AWS_VM_SSH_KEY` | private key matching the `pawnder-deploy` public key on the host |

`environment: production` is referenced by the deploy job. It is created on first
run; add required reviewers in repository settings if approval should gate deploys.

## Manual deploy

```bash
ssh -i pawnder-deploy.pem ubuntu@13.238.244.26
cd ~/Pawnder
git fetch origin main && git reset --hard origin/main
.venv/bin/dvc pull
docker compose up -d --build
```

## Notes / known gaps

- The host was provisioned by EC2 user-data, not IaC. Recreating it means repeating
  the bootstrap (Docker, `.venv`, DVC, `.env`, DVC credentials) by hand.
- Images are rebuilt on the instance at every deploy (torch build, ~10 min). Moving
  to ECR would make deploys pull-only.
- The root EBS volume is not encrypted and has no snapshot schedule; the champion
  checkpoint, per-user banks and the MLflow SQLite database live only on that disk.
- `docs/DEPLOYMENT_AZURE.md` describes the earlier Azure target and is superseded
  by this file.
