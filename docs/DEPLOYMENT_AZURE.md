# Deploying Pawnder on Azure for Students

**Target:** one Ubuntu VM running the `docker compose` stack: API, UI, MLflow, Prometheus and Grafana. GitHub Actions redeploys it over SSH after the eval gate passes.

**Why a VM and not Container Apps or App Service?** The API keeps state on local disk: per-user banks, fine-tuned models, the model registry and drift windows. Retraining also runs next to it, and Prometheus and Grafana must sit beside it. Managed container platforms wipe the disk on restart and charge extra for sidecar monitoring. One VM keeps every piece on one disk behind one public address.

---

## 1. Create the VM (about 10 minutes)

Azure for Students limits which **regions** and **VM sizes** your subscription can use, and caps you at **4 vCPUs**. First look up your allowed regions:

1. In the Portal, search for **Policy**.
2. Open **Authoring → Assignments → "Allowed resource deployment regions"**.
3. Write down the regions it lists.

Then pick a size in one of those regions:
* **Standard_B2s_v2** (2 vCPU, 8 GB): best choice.
* **Standard_B2s** (2 vCPU, 4 GB) also works if you add a swap file (step 2).

If the Portal says a size is *not available*, try another allowed region or another Bsv2 size.

**Portal:** Create a resource → Virtual machine:
* Image: **Ubuntu Server 24.04 LTS**, Size: from above. Authentication: **SSH public key**, username `azureuser`.
* Inbound ports: **SSH (22), HTTP (80)**.
* On the **Networking** tab, give the public IP a **static** assignment. Then, in the IP resource, set **Configuration → DNS name label** (for example `pawnder-shayan`). Your live URL becomes `http://pawnder-shayan.<region>.cloudapp.azure.com`.

**Or with the Azure CLI:**
```bash
az group create -n pawnder-rg -l <allowed-region>
az vm create -g pawnder-rg -n pawnder-vm --image Ubuntu2404 --size Standard_B2s_v2 \
  --admin-username azureuser --generate-ssh-keys \
  --public-ip-sku Standard --public-ip-address-dns-name pawnder-<yourname>
az vm open-port -g pawnder-rg -n pawnder-vm --port 80   --priority 1001
az vm open-port -g pawnder-rg -n pawnder-vm --port 3001 --priority 1002   # Grafana (read-only anonymous)
```
Expose MLflow (5000) and Prometheus (9090) **only to your own IP**. In the Portal: VM → Networking → Add inbound rule → Source: *My IP address*. Neither has authentication.

## 2. Prepare the VM
```bash
ssh azureuser@pawnder-<yourname>.<region>.cloudapp.azure.com
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER && newgrp docker
# 4 GB swap: torch + a retrain on a 4 GB VM needs it
sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
sudo apt-get install -y python3-venv git
```

## 3. Get the code and the data
```bash
git clone https://github.com/Shayan-Qadir/Pawnder.git ~/Pawnder && cd ~/Pawnder
python3 -m venv .venv && .venv/bin/pip install "dvc>=3.0"
.venv/bin/dvc remote modify origin --local auth basic
.venv/bin/dvc remote modify origin --local user <dagshub-user>
.venv/bin/dvc remote modify origin --local password <dagshub-token>
.venv/bin/dvc pull                       # datasets + champion checkpoint
cp .env.example .env && nano .env        # set OPS_TOKEN and GRAFANA_ADMIN_PASSWORD
docker compose up -d --build             # first build takes ~10 min (torch)
docker compose ps
curl http://localhost/health
```

## 4. Connect GitHub Actions (CI/CD)

Go to **Repository → Settings → Secrets and variables → Actions** and add these secrets:

| Secret | Value |
|---|---|
| `DAGSHUB_USER` | your DagsHub username |
| `DAGSHUB_TOKEN` | DagsHub access token (needed for `dvc pull` in CI) |
| `AZURE_VM_HOST` | `pawnder-<yourname>.<region>.cloudapp.azure.com` |
| `AZURE_VM_USER` | `azureuser` |
| `AZURE_VM_SSH_KEY` | a **private** key whose public half is in the VM's `~/.ssh/authorized_keys` |

To create a dedicated deploy key, run `ssh-keygen -t ed25519 -f pawnder_deploy -N ""` on your laptop. Append `pawnder_deploy.pub` to the VM's `~/.ssh/authorized_keys`, and paste the contents of `pawnder_deploy` into the secret.

Then go to **Settings → Environments** and create an environment named `production`. You can add yourself as a required reviewer if you want a manual approval step.

**Make the gate actually block merges.** Go to **Settings → Branches → Add rule** for `main`:
* ✅ Require a pull request before merging.
* ✅ Require status checks to pass. Add `unit-tests`, `frontend`, `data-validation` and `eval-gate`.

Without this rule, a failing gate only stops the `deploy` job; the PR could still be merged.

## 5. Verify
| URL | Expect |
|---|---|
| `http://<host>/` | Pawnder UI; the **MLOps** tab opens the control room |
| `http://<host>/health` | `{"status":"healthy","champion_version":1}` |
| `http://<host>:3001` | Grafana → dashboard "Pawnder — serving, drift & retraining" |
| `http://<host>:5000` | MLflow → Models → `pawnder-scenario-ranker` (aliases `champion`/`challenger`) |
| `http://<host>:9090/alerts` | Prometheus alert rules (PawnderInputDrift…) |

## 6. Cost control
A B2s_v2 VM uses roughly $1 a day of your $100 credit. When you aren't recording or being graded, **Stop** the VM in the Portal so it shows *Stopped (deallocated)*; the static IP and DNS name stay. After starting it again, run `docker compose up -d`. All state is kept in volumes and in `./data` and `./models_saved`.

## Troubleshooting
* **`RequestDisallowedByAzure` / size not available:** use a region from the policy assignment and a Bsv2 or B2s size.
* **Build killed (exit 137):** the VM ran out of memory. Add the swap file from step 2, or use B2s_v2.
* **The deploy job says "skipping deploy":** the `AZURE_VM_HOST` secret is missing.
* **Retrain fails with "Missing required dataset":** run `.venv/bin/dvc pull` on the VM. The retrain pipeline needs the Lichess base data.
