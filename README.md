# Company LLM Platform: 2× Dell GB10 "Spark" + LiteLLM + Open WebUI + Entra ID SSO

A self-hosted, SSO-protected AI platform for ~700 users.

- **3 open-weight models** on two Dell GB10 Spark nodes (128 GB unified memory each): one for deep thinking, one for coding, one for everyday use.
- **Hot-standby failover**: if one Spark dies, the other one already has the missing model(s) loaded and traffic moves within seconds.
- **LiteLLM** is the single OpenAI-compatible gateway (model routing, keys, budgets, usage tracking).
- **Open WebUI** is the user interface, with **Microsoft Entra ID single sign-on**.
- **Open MobileUI** is the iOS client for managed iPhones; Intune deploys everything.
- Everything runs from one internal Ubuntu 24.04 VM (`192.168.168.125`) that only has **outbound** internet access. It is published on a public domain through an **outbound-only tunnel**, so no inbound firewall rule is needed.

> Status: written 2026-12-09. The open-model landscape changes monthly. Model names, Hugging Face repo IDs and container tags marked `VERIFY` must be checked before you deploy. Replace every placeholder (`ai.example.com`, Spark IPs, secrets) with your own values.

---

## Table of contents

1. [Architecture](#1-architecture)
2. [Design decisions you should know about](#2-design-decisions-you-should-know-about)
3. [Prerequisites and firewall matrix](#3-prerequisites-and-firewall-matrix)
4. [Step 1: Prepare both Sparks](#step-1-prepare-both-sparks)
5. [Step 2: Download the models](#step-2-download-the-models)
6. [Step 3: Run the three vLLM servers on each Spark](#step-3-run-the-three-vllm-servers-on-each-spark)
7. [Step 4: Prepare the Ubuntu VM](#step-4-prepare-the-ubuntu-vm)
8. [Step 5: HAProxy (health-checked failover)](#step-5-haproxy-health-checked-failover)
9. [Step 6: LiteLLM proxy](#step-6-litellm-proxy)
10. [Step 7: Register the app in Entra ID](#step-7-register-the-app-in-entra-id)
11. [Step 8: Open WebUI with Entra SSO](#step-8-open-webui-with-entra-sso)
12. [Step 9: Publish on your public domain (outbound-only tunnel)](#step-9-publish-on-your-public-domain-outbound-only-tunnel)
13. [Step 10: Deploy to laptops and iPhones with Intune](#step-10-deploy-to-laptops-and-iphones-with-intune)
14. [Step 11: Test failover](#step-11-test-failover)
15. [Step 12: Hardening and operations](#step-12-hardening-and-operations)
16. [Troubleshooting](#troubleshooting)
17. [Alternatives](#alternatives)

---

## 1. Architecture

```mermaid
flowchart LR
  subgraph Clients
    L[Intune laptop<br/>Edge/Chrome web app]
    P[Managed iPhone<br/>Open MobileUI]
  end
  CF[Cloudflare edge<br/>ai.example.com]
  EN[(Microsoft Entra ID)]

  subgraph VM[Ubuntu 24.04 VM 192.168.168.125]
    CT[cloudflared<br/>outbound tunnel]
    OW[Open WebUI]
    LL[LiteLLM proxy]
    HP[HAProxy<br/>health checks]
    PG[(PostgreSQL)]
  end

  subgraph A[Spark A]
    A1[deep-thinking PRIMARY]
    A2[coding standby]
    A3[everyday standby]
  end
  subgraph B[Spark B]
    B1[coding PRIMARY]
    B2[everyday PRIMARY]
    B3[deep-thinking standby]
  end

  L --> CF
  P --> CF
  CF --> CT --> OW --> LL --> HP
  OW -. OIDC .-> EN
  L -. sign-in .-> EN
  OW --- PG
  LL --- PG
  HP --> A1
  HP --> B1
  HP --> B2
  HP -. backup .-> B3
  HP -. backup .-> A2
  HP -. backup .-> A3
```

**Request path:** user → Cloudflare → tunnel → Open WebUI → LiteLLM → HAProxy → vLLM on a Spark.
Users and mobile apps only ever talk to Open WebUI. LiteLLM, HAProxy and vLLM are never exposed publicly.

| Public alias (LiteLLM) | Model | Primary | Hot standby |
|---|---|---|---|
| `deep-thinking` | Qwen3.8-27B (NVFP4) | Spark A, port 8001 | Spark B, port 8001 |
| `coding` | Qwen3-Coder-Next 80B-A3B (NVFP4) | Spark B, port 8002 | Spark A, port 8002 |
| `everyday` | Qwen3.6-35B-A3B (NVFP4) | Spark B, port 8003 | Spark A, port 8003 |

---

## 2. Design decisions you should know about

### 2.1 Why "instant failover" shapes the model choice

A node can only take over instantly if the models are **already loaded in its memory**. If Spark A dies, Spark B must hold all three models at once, and the same is true the other way around. So the three models together (weights plus KV cache) must fit in one 128 GB node (about 121 GiB usable).

| Model | Role | Weights (approx., check with `du -sh`) | `--gpu-memory-utilization` |
|---|---|---|---|
| Qwen3-Coder-Next NVFP4 | coding | ~43 GB | 0.42 |
| Qwen3.8-27B NVFP4 | deep thinking | ~16-18 GB | 0.22 |
| Qwen3.6-35B-A3B NVFP4 | everyday | ~22 GB | 0.21 |
| **Total** | | **~82 GB** | **0.85** |

The remaining ~15 % is left for the OS, CUDA context and page cache. On unified memory, running out of host RAM and running out of GPU memory are the same event, so do not push the fractions higher.

Consequence: **every Spark permanently holds all three models**. The standby copies are idle (they cost memory, not compute). This is the price of failover that takes seconds instead of minutes.

### 2.2 Why not the biggest "deep thinking" model?

Qwen3.8-Flash-Next (180B total, 6B active) is a stronger option on paper, but its NVFP4 build is about 99 GiB and only fits a single Spark by memory-mapping part of the model. It leaves no room for the other two models, so failover would have to degrade to a smaller model. If you value maximum quality over failover, run it on Spark A alone and let LiteLLM fall back to `qwen3.8-27b` on Spark B (see [Alternatives](#alternatives)).

### 2.3 Model picks (December 2026)

| Role | Pick | Why | Runner-ups |
|---|---|---|---|
| Deep thinking | **Qwen3.8-27B** (dense, 262k context, thinking mode) | Top-tier quality per GB in the public DGX Spark benchmarks, only ~17 GB, leaves room for the others | gpt-oss-120b (Apache 2.0, ~65 GB), Qwen3.8-Flash-Next (too big for failover) |
| Coding | **Qwen3-Coder-Next 80B-A3B** (MoE, Apache-2.0 base model) | Purpose-built for coding agents, only 3B active parameters so it is fast | Qwen3.8-27B, Devstral Small 2 (dense, slower) |
| Everyday | **Qwen3.6-35B-A3B** (MoE, multimodal) | Very fast, scales to many concurrent users, images and long context | Gemma 4 26B-A4B, Nemotron 3 Nano 30B-A3B |

Sources for the numbers: [EdgeBench DGX Spark](https://qai.io/bench/edgebench/dgx-spark) (compact 86-task check, wide error bars), [GPUwerk Spark benchmarks](https://gpuwerk.com/docs/benchmarks/), [ThreatFrontier Spark model guide](https://threatfrontier.com/articles/best-local-ai-models-to-run-on-your-dgx-sparks). Treat all numbers as third-party measurements of a single model running alone.

### 2.4 Realistic performance expectations

The GB10 has about 273 GB/s of memory bandwidth, which is the limiting factor for token generation.

| Alias | Single-stream speed (third-party, one model alone) | Notes |
|---|---|---|
| `everyday` | roughly 70-120 tok/s, hundreds of tok/s aggregate at 64 streams | Fine for the whole company |
| `coding` | roughly 60 tok/s | Good for agentic coding for tens of developers |
| `deep-thinking` | roughly 12 tok/s, 20-27 tok/s with speculative decoding | Dense 27B is bandwidth-bound. Long reasoning chains take minutes |

With 700 users you will not have 700 concurrent requests; plan for roughly 20-60 at peak. Give `everyday` to everybody and restrict `deep-thinking` and `coding` to groups (Step 8.4). When one node carries all three models after a failure, expect noticeably lower speed for everything.

### 2.5 What "instant" means here

HAProxy checks every vLLM server every 2 seconds and marks it down after 2 failures, so **new requests move to the standby in about 4-6 seconds**. Requests that were mid-stream on the failed node are lost and the user has to resend. When the node returns and passes 3 health checks, traffic goes back automatically.

### 2.6 Remaining single points of failure

- The VM (LiteLLM, HAProxy, Open WebUI, PostgreSQL). Use VMware HA / vMotion and regular backups (Step 12).
- The tunnel provider and the public DNS zone.
- The network switch between the VM and the Sparks.

---

## 3. Prerequisites and firewall matrix

**Hardware and software**

- 2× Dell GB10 Spark nodes with DGX OS (Ubuntu-based), Docker and the NVIDIA container runtime (shipped with DGX OS), static IPs.
- 1× Ubuntu 24.04 VM on VMware: 8 vCPU, 16 GB RAM, 100 GB disk, VMXNET3, HA enabled.
- Entra ID tenant with Intune. Entra ID P1 (or higher) is needed for group-based app assignment and Conditional Access.
- A public domain whose DNS zone is hosted on Cloudflare (free plan is enough), for example `ai.example.com`.
- A Hugging Face account/token if a model repo requires one.

**Example addressing (change to yours)**

| Host | Address |
|---|---|
| Ubuntu VM (gateway) | `192.168.168.125` |
| Spark A | `192.168.168.131` |
| Spark B | `192.168.168.132` |

**Firewall rules**

| From | To | Port | Purpose |
|---|---|---|---|
| VM | Spark A, Spark B | TCP 8001-8003 | vLLM API and health checks |
| Admin PC | VM | TCP 22 | SSH |
| VM | Cloudflare (`region1.v2.argotunnel.com`, `region2.v2.argotunnel.com`) | TCP+UDP 7844 | Tunnel (outbound only) |
| VM | `login.microsoftonline.com`, `graph.microsoft.com` | TCP 443 | Open WebUI token exchange with Entra |
| VM | `download.docker.com`, `registry-1.docker.io`, `auth.docker.io`, `production.cloudflare.docker.com`, `ghcr.io` | TCP 443 | Install and pull images |
| VM, Sparks | `archive.ubuntu.com`, `security.ubuntu.com` | TCP 80/443 | OS updates |
| Sparks | `huggingface.co` and `*.hf.co`, `nvcr.io` or the registry of your vLLM image | TCP 443 | One-time model and image download (can be blocked afterwards) |
| Internet | VM | **none** | Nothing inbound is required |

If UDP 7844 is blocked, run `cloudflared` with `--protocol http2` (TCP 7844).

---

## Step 1: Prepare both Sparks

Run on **both** Spark A and Spark B.

```bash
# 1. Update the OS (follow Dell/NVIDIA guidance for firmware and DGX OS updates)
sudo apt update && sudo apt full-upgrade -y
sudo reboot

# 2. Verify GPU + container runtime
nvidia-smi
docker run --rm --gpus all ubuntu:24.04 nvidia-smi

# 3. Create the model directory
sudo mkdir -p /opt/models && sudo chown "$USER":"$USER" /opt/models

# 4. Restrict the vLLM ports to the gateway VM only
sudo ufw allow OpenSSH
sudo ufw allow from 192.168.168.125 to any port 8001:8003 proto tcp
sudo ufw enable
```

Pick a vLLM image that supports the GB10 (aarch64, CUDA 13) and a recent vLLM (the public benchmarks above used vLLM 0.31). Use NVIDIA's NGC vLLM container for DGX Spark or a community build such as `eugr/spark-vllm-docker`. Put the image reference in `.env` in Step 3. `VERIFY` the exact tag, then pin it.

---

## Step 2: Download the models

Download once on Spark A, then copy to Spark B over the LAN (saves bandwidth and avoids two different downloads).

```bash
# On Spark A
python3 -m pip install --user -U "huggingface_hub[cli]"
export HF_HOME=/opt/models
# export HF_TOKEN=hf_xxx        # only if a repo requires it

hf download saricles/Qwen3-Coder-Next-NVFP4-GB10        # coding, ~43 GB (community NVFP4 quant for GB10)
hf download nvidia/Qwen3.6-35B-A3B-NVFP4                # everyday  (VERIFY repo ID)
hf download nvidia/Qwen3.8-27B-NVFP4                    # thinking  (VERIFY repo ID; alternatives: RadixArk NVFP4, or Qwen/Qwen3.8-27B-FP8)

du -sh /opt/models/hub/models--*

# Copy to Spark B
rsync -a --info=progress2 /opt/models/ 192.168.168.132:/opt/models/
```

Supply-chain hygiene (recommended for production):

- The coding model is a **community** quantisation. Pin the exact Hugging Face commit hash, review the repo, and keep an internal copy. Alternatives are the official `Qwen/Qwen3-Coder-Next-FP8` (about 80 GB, does not fit this memory plan) or an INT4 build.
- After downloading, run vLLM offline (`HF_HUB_OFFLINE=1`, already set below).
- Check the licence on each model card before production use.

---

## Step 3: Run the three vLLM servers on each Spark

Use **the same files on both Sparks**. Every Spark loads all three models.

`/opt/llm/.env`

```bash
VLLM_IMAGE=REPLACE_WITH_YOUR_VERIFIED_VLLM_GB10_IMAGE   # VERIFY and pin the tag
VLLM_API_KEY=REPLACE_WITH_RANDOM_KEY                    # openssl rand -hex 32 (same on both Sparks and in the VM .env)

THINKING_MODEL=nvidia/Qwen3.8-27B-NVFP4                 # VERIFY repo ID
CODING_MODEL=saricles/Qwen3-Coder-Next-NVFP4-GB10
EVERYDAY_MODEL=nvidia/Qwen3.6-35B-A3B-NVFP4             # VERIFY repo ID
```

`/opt/llm/docker-compose.yml`

```yaml
name: spark-llm

x-vllm: &vllm
  image: ${VLLM_IMAGE}
  restart: unless-stopped
  entrypoint: ["vllm", "serve"]
  ipc: host
  shm_size: 16g
  ulimits:
    memlock: -1
  volumes:
    - /opt/models:/models
  environment: &vllm-env
    HF_HOME: /models
    HF_HUB_OFFLINE: "1"
  deploy:
    resources:
      reservations:
        devices:
          - driver: nvidia
            count: all
            capabilities: [gpu]

services:
  # Start order matters: each vLLM instance measures free memory at startup.
  vllm-coding:
    <<: *vllm
    container_name: vllm-coding
    ports: ["8002:8002"]
    environment:
      <<: *vllm-env
      # Settings from the community model card for this quant; may be unnecessary on newer vLLM.
      VLLM_NVFP4_GEMM_BACKEND: marlin
      VLLM_MARLIN_USE_ATOMIC_ADD: "1"
    command:
      - ${CODING_MODEL}
      - --served-model-name=qwen3-coder-next
      - --host=0.0.0.0
      - --port=8002
      - --api-key=${VLLM_API_KEY}
      - --gpu-memory-utilization=0.42
      - --max-model-len=131072
      - --max-num-seqs=16
      - --kv-cache-dtype=fp8
      - --enable-auto-tool-choice
      - --tool-call-parser=qwen3_coder
    healthcheck:
      test: ["CMD-SHELL", "curl -sf http://localhost:8002/health || exit 1"]
      interval: 15s
      timeout: 5s
      retries: 10
      start_period: 900s

  vllm-thinking:
    <<: *vllm
    container_name: vllm-thinking
    ports: ["8001:8001"]
    depends_on:
      vllm-coding: { condition: service_healthy }
    command:
      - ${THINKING_MODEL}
      - --served-model-name=qwen3.8-27b
      - --host=0.0.0.0
      - --port=8001
      - --api-key=${VLLM_API_KEY}
      - --gpu-memory-utilization=0.22
      - --max-model-len=131072
      - --max-num-seqs=16
      - --kv-cache-dtype=fp8
      - --reasoning-parser=qwen3
      - --enable-auto-tool-choice
      - --tool-call-parser=qwen3_coder        # VERIFY against the model card
    healthcheck:
      test: ["CMD-SHELL", "curl -sf http://localhost:8001/health || exit 1"]
      interval: 15s
      timeout: 5s
      retries: 10
      start_period: 900s

  vllm-everyday:
    <<: *vllm
    container_name: vllm-everyday
    ports: ["8003:8003"]
    depends_on:
      vllm-thinking: { condition: service_healthy }
    command:
      - ${EVERYDAY_MODEL}
      - --served-model-name=qwen3.6-35b-a3b
      - --host=0.0.0.0
      - --port=8003
      - --api-key=${VLLM_API_KEY}
      - --gpu-memory-utilization=0.21
      - --max-model-len=65536
      - --max-num-seqs=48
      - --kv-cache-dtype=fp8
      - --reasoning-parser=qwen3
      - --enable-auto-tool-choice
      - --tool-call-parser=qwen3_coder
    healthcheck:
      test: ["CMD-SHELL", "curl -sf http://localhost:8003/health || exit 1"]
      interval: 15s
      timeout: 5s
      retries: 10
      start_period: 900s
```

Start it on **Spark A first**, wait until healthy, then on Spark B:

```bash
cd /opt/llm
docker compose up -d
docker compose ps
docker logs -f vllm-everyday          # wait for "Application startup complete"

# Smoke test (replace the key)
curl -s http://localhost:8003/v1/models -H "Authorization: Bearer $VLLM_API_KEY" | head
free -g                                # confirm there is still free memory
```

Tuning notes:

- If a container is killed or the host freezes, lower the three `--gpu-memory-utilization` values by 0.02-0.03 each, or reduce `--max-model-len`.
- If vLLM cannot allocate memory at start-up, free the page cache once: `sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'`.
- `/health` is not protected by `--api-key`; that is why the ports are firewalled to the VM only.
- Speculative decoding (MTP / DFlash drafters) can raise `deep-thinking` from ~12 to ~20+ tok/s. Add it only after the base setup is stable.

---

## Step 4: Prepare the Ubuntu VM

On `192.168.168.125`:

```bash
sudo apt update && sudo apt install -y ca-certificates curl gnupg ufw
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list
sudo apt update
sudo apt install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker "$USER" && newgrp docker

# Firewall: SSH only. Nothing else needs to be reachable (the tunnel is outbound).
sudo ufw allow OpenSSH && sudo ufw enable

mkdir -p ~/llm-gateway/{haproxy,litellm,postgres} && cd ~/llm-gateway
```

Create `~/llm-gateway/.env` (generate every secret yourself, `chmod 600`):

```bash
# Databases
POSTGRES_PASSWORD=CHANGE_ME
LITELLM_DB_PASSWORD=CHANGE_ME
OPENWEBUI_DB_PASSWORD=CHANGE_ME

# LiteLLM (keys must start with sk-). The salt key cannot be changed later.
LITELLM_MASTER_KEY=sk-CHANGE_ME           # echo "sk-$(openssl rand -hex 24)"
LITELLM_SALT_KEY=sk-CHANGE_ME
VLLM_API_KEY=SAME_AS_ON_THE_SPARKS
OPENWEBUI_LITELLM_KEY=                    # filled in Step 6

# Open WebUI + Entra
PUBLIC_URL=https://ai.example.com
WEBUI_SECRET_KEY=CHANGE_ME                # openssl rand -hex 32
MICROSOFT_CLIENT_ID=                      # Step 7
MICROSOFT_CLIENT_SECRET=                  # Step 7
MICROSOFT_TENANT_ID=                      # Step 7

# Tunnel
CLOUDFLARE_TUNNEL_TOKEN=                  # Step 9
```

`~/llm-gateway/postgres/init.sh` (creates one database per application):

```bash
#!/bin/bash
set -e
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" <<-EOSQL
  CREATE USER litellm WITH PASSWORD '${LITELLM_DB_PASSWORD}';
  CREATE DATABASE litellm OWNER litellm;
  CREATE USER openwebui WITH PASSWORD '${OPENWEBUI_DB_PASSWORD}';
  CREATE DATABASE openwebui OWNER openwebui;
EOSQL
```

```bash
chmod +x postgres/init.sh
```

`~/llm-gateway/docker-compose.yml`

```yaml
name: llm-gateway

services:
  postgres:
    image: postgres:16
    restart: unless-stopped
    environment:
      POSTGRES_USER: postgres
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
      LITELLM_DB_PASSWORD: ${LITELLM_DB_PASSWORD}
      OPENWEBUI_DB_PASSWORD: ${OPENWEBUI_DB_PASSWORD}
    volumes:
      - pgdata:/var/lib/postgresql/data
      - ./postgres/init.sh:/docker-entrypoint-initdb.d/init.sh:ro
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U postgres"]
      interval: 10s
      timeout: 5s
      retries: 10

  haproxy:
    image: haproxy:lts
    restart: unless-stopped
    volumes:
      - ./haproxy/haproxy.cfg:/usr/local/etc/haproxy/haproxy.cfg:ro
    ports:
      - "127.0.0.1:8404:8404"        # stats page, local only

  litellm:
    image: ghcr.io/berriai/litellm:main-stable   # pin to a tested version after validation
    restart: unless-stopped
    command: ["--config", "/app/config.yaml", "--port", "4000"]
    environment:
      LITELLM_MASTER_KEY: ${LITELLM_MASTER_KEY}
      LITELLM_SALT_KEY: ${LITELLM_SALT_KEY}
      DATABASE_URL: postgresql://litellm:${LITELLM_DB_PASSWORD}@postgres:5432/litellm
      VLLM_API_KEY: ${VLLM_API_KEY}
    volumes:
      - ./litellm/config.yaml:/app/config.yaml:ro
    ports:
      - "127.0.0.1:4000:4000"        # admin only (use an SSH tunnel)
    depends_on:
      postgres: { condition: service_healthy }
      haproxy: { condition: service_started }

  open-webui:
    image: ghcr.io/open-webui/open-webui:main    # pin to a release tag after validation
    restart: unless-stopped
    environment:
      # --- Backend: only LiteLLM ---
      ENABLE_OLLAMA_API: "false"
      OPENAI_API_BASE_URL: http://litellm:4000/v1
      OPENAI_API_KEY: ${OPENWEBUI_LITELLM_KEY}
      ENABLE_FORWARD_USER_INFO_HEADERS: "true"   # lets LiteLLM attribute usage per user

      # --- Storage ---
      DATABASE_URL: postgresql://openwebui:${OPENWEBUI_DB_PASSWORD}@postgres:5432/openwebui
      WEBUI_SECRET_KEY: ${WEBUI_SECRET_KEY}
      WEBUI_URL: ${PUBLIC_URL}
      ENABLE_WEBSOCKET_SUPPORT: "true"

      # --- Entra ID SSO ---
      ENABLE_OAUTH_SIGNUP: "true"                # create the user on first SSO login
      OAUTH_MERGE_ACCOUNTS_BY_EMAIL: "true"
      MICROSOFT_CLIENT_ID: ${MICROSOFT_CLIENT_ID}
      MICROSOFT_CLIENT_SECRET: ${MICROSOFT_CLIENT_SECRET}
      MICROSOFT_CLIENT_TENANT_ID: ${MICROSOFT_TENANT_ID}
      MICROSOFT_OAUTH_SCOPE: "openid email profile"
      MICROSOFT_REDIRECT_URI: ${PUBLIC_URL}/oauth/microsoft/callback
      ENABLE_OAUTH_ROLE_MANAGEMENT: "true"       # Entra app roles -> Open WebUI roles
      OAUTH_ROLES_CLAIM: roles
      OAUTH_ALLOWED_ROLES: user,admin
      OAUTH_ADMIN_ROLES: admin
      DEFAULT_USER_ROLE: pending                 # safety net if no role arrives
      ENABLE_SIGNUP: "false"                     # no local self-registration
      # ENABLE_LOGIN_FORM: "false"               # switch on at the end of Step 8
    volumes:
      - open-webui:/app/backend/data
    ports:
      - "127.0.0.1:3000:8080"                    # local test access only
    depends_on:
      postgres: { condition: service_healthy }
      litellm: { condition: service_started }

  cloudflared:
    image: cloudflare/cloudflared:latest         # pin after validation
    restart: unless-stopped
    command: tunnel --no-autoupdate run
    environment:
      TUNNEL_TOKEN: ${CLOUDFLARE_TUNNEL_TOKEN}
    depends_on:
      - open-webui

volumes:
  pgdata:
  open-webui:
```

> Open WebUI adds and renames SSO variables between releases. Cross-check the names above with the [Open WebUI SSO documentation](https://docs.openwebui.com/) for the version you pin.

---

## Step 5: HAProxy (health-checked failover)

LiteLLM can retry and fall back between deployments, but a powered-off node can leave connections hanging until TCP times out. A tiny HAProxy layer with active health checks and a 2-second connect timeout gives predictable failover. LiteLLM then sees exactly one stable endpoint per model.

`~/llm-gateway/haproxy/haproxy.cfg`

```haproxy
global
    log stdout format raw local0
    maxconn 4096

defaults
    mode http
    log global
    option httplog
    option dontlognull
    option redispatch
    retries 2
    timeout connect 2s
    timeout client  30m
    timeout server  30m
    timeout tunnel  30m
    # Probe every 2 s, down after 2 misses, up after 3 successes.
    # on-marked-down: drop sessions to a dead server so clients fail fast.
    default-server inter 2s fastinter 1s downinter 2s fall 2 rise 3 on-marked-down shutdown-sessions

frontend stats
    bind *:8404
    stats enable
    stats uri /stats
    stats refresh 5s

# ---------- deep-thinking: A primary, B backup ----------
frontend fe_thinking
    bind *:9001
    default_backend be_thinking
backend be_thinking
    option httpchk
    http-check send meth GET uri /health
    http-check expect status 200
    server spark-a 192.168.168.131:8001 check
    server spark-b 192.168.168.132:8001 check backup

# ---------- coding: B primary, A backup ----------
frontend fe_coding
    bind *:9002
    default_backend be_coding
backend be_coding
    option httpchk
    http-check send meth GET uri /health
    http-check expect status 200
    server spark-b 192.168.168.132:8002 check
    server spark-a 192.168.168.131:8002 check backup

# ---------- everyday: B primary, A backup ----------
frontend fe_everyday
    bind *:9003
    default_backend be_everyday
backend be_everyday
    option httpchk
    http-check send meth GET uri /health
    http-check expect status 200
    server spark-b 192.168.168.132:8003 check
    server spark-a 192.168.168.131:8003 check backup
```

**Optional (more capacity, same failover):** because Spark A already holds idle copies of `coding` and `everyday`, you can use both nodes all the time. Remove the word `backup` from the `coding` and `everyday` backends and add `balance leastconn` to them. The thinking node then also serves everyday and coding traffic, and either node can still carry everything alone.

---

## Step 6: LiteLLM proxy

`~/llm-gateway/litellm/config.yaml`

```yaml
model_list:
  # Public aliases that users see. All traffic goes through HAProxy (health-checked, A/B failover).
  - model_name: deep-thinking
    litellm_params:
      model: openai/qwen3.8-27b
      api_base: http://haproxy:9001/v1
      api_key: os.environ/VLLM_API_KEY
      timeout: 1800
    model_info:
      description: "Deep reasoning (slow, thorough)"

  - model_name: coding
    litellm_params:
      model: openai/qwen3-coder-next
      api_base: http://haproxy:9002/v1
      api_key: os.environ/VLLM_API_KEY
      timeout: 900
    model_info:
      description: "Code generation and agentic coding"

  - model_name: everyday
    litellm_params:
      model: openai/qwen3.6-35b-a3b
      api_base: http://haproxy:9003/v1
      api_key: os.environ/VLLM_API_KEY
      timeout: 600
      # Fast answers by default: switch the hybrid model's thinking mode off
      extra_body:
        chat_template_kwargs:
          enable_thinking: false
    model_info:
      description: "Fast general assistant"

litellm_settings:
  drop_params: true
  request_timeout: 1800

router_settings:
  routing_strategy: simple-shuffle
  num_retries: 1
  # HAProxy owns node failover. A one-deployment model must not be put into
  # LiteLLM cooldown, otherwise users stay blocked after HAProxy already recovered.
  disable_cooldowns: true

general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
  # Attribute usage to the real user (sent by Open WebUI, see ENABLE_FORWARD_USER_INFO_HEADERS)
  user_header_name: X-OpenWebUI-User-Email
```

> `disable_cooldowns` and `user_header_name` are LiteLLM options that have moved between versions. If LiteLLM refuses to start, check the logs and the [LiteLLM proxy docs](https://docs.litellm.ai/docs/proxy/configs) for the version you pinned.

Start the backend part and create a restricted key for Open WebUI:

```bash
cd ~/llm-gateway
docker compose up -d postgres haproxy litellm
docker compose logs -f litellm            # wait until it listens on :4000

set -a; source .env; set +a
curl -s http://127.0.0.1:4000/key/generate \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"key_alias":"open-webui","models":["deep-thinking","coding","everyday"]}'
```

Copy the `key` value from the response into `OPENWEBUI_LITELLM_KEY=` in `.env`.

Test the whole chain from the VM:

```bash
curl -s http://127.0.0.1:4000/v1/chat/completions \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H "Content-Type: application/json" \
  -d '{"model":"everyday","messages":[{"role":"user","content":"Say hello in Dutch."}]}'
```

Open the HAProxy stats page through an SSH tunnel (`ssh -L 8404:127.0.0.1:8404 you@192.168.168.125`, then browse to `http://localhost:8404/stats`). All six servers should be green.

Optional admin UI: `ssh -L 4000:127.0.0.1:4000 ...` then `http://localhost:4000/ui`. End users never use LiteLLM directly, so its own SSO is not needed in this design; keep it internal and protected by the master key.

---

## Step 7: Register the app in Entra ID

In the **Microsoft Entra admin center**:

1. **App registrations → New registration**
   - Name: `Company AI (Open WebUI)`
   - Supported account types: **Single tenant**
   - Redirect URI: platform **Web**, value `https://ai.example.com/oauth/microsoft/callback`
2. Copy **Application (client) ID** and **Directory (tenant) ID** into `.env` (`MICROSOFT_CLIENT_ID`, `MICROSOFT_TENANT_ID`).
3. **Certificates & secrets → New client secret.** Copy the *value* into `MICROSOFT_CLIENT_SECRET`. Put the expiry date in your calendar; an expired secret breaks sign-in for everybody.
4. **API permissions → Add → Microsoft Graph → Delegated:** `openid`, `email`, `profile`, `User.Read`. Click **Grant admin consent**.
5. **App roles → Create app role** (twice):
   - Display name `Admin`, value `admin`, allowed member types *Users/Groups*
   - Display name `User`, value `user`, allowed member types *Users/Groups*
6. **Token configuration → Add optional claim → ID:** `email` (accept the Graph permission prompt).
7. **Enterprise applications → Company AI (Open WebUI) → Properties:** set **Assignment required = Yes**.
8. **Users and groups → Add assignment:**
   - Group `SG-AI-Users` (all 700 users) with role `User`
   - Group `SG-AI-Admins` (few people) with role `Admin`
9. **Conditional Access (recommended):** create a policy targeting this app that requires **MFA** and a **compliant device** (Intune). Exclude a break-glass account.

Why app roles instead of the `groups` claim: users in many groups hit Entra's group-overage limit and the token then contains no groups. App roles stay small and predictable.

> **iPhone note:** a *compliant device* requirement can only be evaluated in Safari / in-app browser sessions if the iPhone has the Microsoft Authenticator app and the **Microsoft Enterprise SSO plug-in** deployed through Intune (Device configuration → Apple → Single sign-on app extension). Without it, Conditional Access will block mobile sign-in even on a compliant device. On Entra-joined Windows laptops, Edge presents the device identity automatically.

---

## Step 8: Open WebUI with Entra SSO

### 8.1 Start the frontend (local test first)

```bash
cd ~/llm-gateway
docker compose up -d open-webui
docker compose logs -f open-webui
```

At this point the site is reachable only on the VM (`127.0.0.1:3000`). Finish Steps 9 before the first real sign-in, because the redirect URI points to the public name.

### 8.2 First sign-in

After Step 9 is done, browse to `https://ai.example.com` and choose **Continue with Microsoft**. The first user who signs in is the Open WebUI admin; make sure that is someone in `SG-AI-Admins`. Check **Admin Panel → Users** that roles were applied as expected.

### 8.3 Verify the connection and models

**Admin Panel → Settings → Connections:** the OpenAI-compatible connection to `http://litellm:4000/v1` should list `deep-thinking`, `coding` and `everyday`.

**Admin Panel → Settings → Models:** give them friendly names and descriptions (for example "Deep Thinking (slow, thorough)", "Coding", "Everyday (fast)") and set `everyday` as the default model.

### 8.4 Limit who can use the heavy models

In **Admin Panel → Settings → Models → (model) → Access**, make `everyday` available to all users and restrict `deep-thinking` and `coding` to Open WebUI groups (for example "Developers", "Power users"). This is the single most effective capacity control for 700 users on two nodes.

### 8.5 Disable the local password form (after everything works)

Create/keep one documented break-glass admin first. Then uncomment `ENABLE_LOGIN_FORM: "false"` in the compose file and run `docker compose up -d open-webui`. From then on only Entra ID can sign people in.

---

## Step 9: Publish on your public domain (outbound-only tunnel)

The VM can only initiate outbound connections, so a tunnel is the cleanest way to publish it. This guide uses a Cloudflare Tunnel (free). The tunnel client dials out to Cloudflare, and public traffic to `ai.example.com` flows back through that connection.

1. Add your domain's DNS zone to Cloudflare and switch the registrar's nameservers to Cloudflare (free plan).
2. **Cloudflare Zero Trust → Networks → Tunnels → Create a tunnel → Cloudflared.** Name it `llm-gateway`.
3. Copy the **tunnel token** into `CLOUDFLARE_TUNNEL_TOKEN` in `.env`.
4. **Public hostname:** subdomain `ai`, domain `example.com`, service type **HTTP**, URL `open-webui:8080`.
5. Start the connector:

   ```bash
   cd ~/llm-gateway
   docker compose up -d cloudflared
   docker compose logs -f cloudflared     # expect "Registered tunnel connection"
   ```
6. Browse to `https://ai.example.com`. TLS is terminated at Cloudflare; the origin stays plain HTTP inside the VM.

Publish **only** Open WebUI. Never add LiteLLM, HAProxy or vLLM as public hostnames.

Recommended Cloudflare settings: WAF managed rules on, a rate-limiting rule for `/api/*` and `/oauth/*`, and "Always use HTTPS".

> **Privacy trade-off:** with this option Cloudflare terminates TLS, so prompts and answers pass through its network in decrypted form. If your policy does not allow that, use Option B or C in [Alternatives](#alternatives).

---

## Step 10: Deploy to laptops and iPhones with Intune

### 10.1 Windows laptops: Open WebUI as an installed web app

**Intune → Devices → Configuration → Create → Settings catalog → Microsoft Edge → "Configure list of force-installed Web Apps"** (`WebAppInstallForceList`):

```json
[
  {
    "url": "https://ai.example.com",
    "default_launch_container": "window",
    "create_desktop_shortcut": true,
    "fallback_app_name": "Company AI"
  }
]
```

Assign it to the user group. Users on Entra-joined / hybrid-joined laptops sign in with their existing Windows session: one click on *Continue with Microsoft*, no password prompt.

### 10.2 iPhones: Open MobileUI

Open MobileUI is a free third-party iPhone client for Open WebUI ([App Store](https://apps.apple.com/app/open-mobileui/id6754266176), iOS 15.1+, developer Ronas IT OU).

1. **Intune → Apps → iOS/iPadOS → Add → iOS store app → Search the App Store →** "Open MobileUI".
2. Assign as **Required** (silent install needs Apple Business Manager / VPP licences) or **Available** in Company Portal.
3. Users open the app and enter `https://ai.example.com` as the server, then sign in with Microsoft.

Before rolling out to everybody:

- **Pilot the SSO flow** with 5-10 users. The app's description only mentions "strong authentication support", so confirm that the Entra sign-in works end to end, together with your Conditional Access policy and the Enterprise SSO plug-in from Step 7.
- Do a security review of this third-party app (data handling, token storage). It is a small vendor.
- Fallback 1: an Intune **Web link** (managed web clip) to `https://ai.example.com`, which opens in Safari and always works with Entra.
- Fallback 2: **Conduit**, an open-source (GPLv3) Open WebUI client that lists OAuth/SSO support ([App Store](https://apps.apple.com/app/id6749840287), paid).

---

## Step 11: Test failover

Run these on a quiet system.

**11.1 Container failure**

```bash
# On Spark A
docker stop vllm-thinking
```

On the VM, watch the stats page (`http://localhost:8404/stats` via SSH tunnel): `be_thinking` switches to `spark-b` within about 4-6 seconds. Then:

```bash
curl -s http://127.0.0.1:4000/v1/chat/completions \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H "Content-Type: application/json" \
  -d '{"model":"deep-thinking","messages":[{"role":"user","content":"What is 17*23? Think step by step."}]}'
```

Restore: `docker start vllm-thinking`. After 3 successful checks traffic returns to Spark A.

**11.2 Whole node failure**

Power off Spark B (or pull the network cable). `coding` and `everyday` must move to Spark A and keep answering. Power Spark B back on; vLLM needs several minutes to load the models, and HAProxy sends traffic back only when `/health` is OK.

**11.3 Check memory on the survivor**

```bash
free -g && nvidia-smi
```

If the surviving Spark is above ~90 % memory while serving all three models, reduce `--max-model-len` or `--max-num-seqs`.

---

## Step 12: Hardening and operations

**Security**

- Only Open WebUI is public. LiteLLM, HAProxy stats and vLLM are bound to localhost or firewalled to the VM.
- Keep `.env` at `chmod 600`, rotate the Entra client secret before it expires, and keep the vLLM key identical on all three machines.
- Keep inference servers patched. Several AI serving stacks had critical advisories in 2026, especially when exposed without authentication.
- Content filtering / guardrails: open-weight models can be talked into things. Add a system prompt in Open WebUI, and consider LiteLLM guardrails if your policy requires it.
- Tell users what is logged. Open WebUI stores chats in PostgreSQL; LiteLLM stores request metadata.

**Backups**

```bash
# nightly cron on the VM
docker exec llm-gateway-postgres-1 pg_dumpall -U postgres | gzip > /backup/pg-$(date +%F).sql.gz
docker run --rm -v llm-gateway_open-webui:/data -v /backup:/backup ubuntu tar czf /backup/openwebui-$(date +%F).tgz /data
```

**Updates**

1. Pin image tags in both compose files after your tests.
2. Update **Spark B first**, test, then Spark A. Because each node holds all three models, you can patch one node at a time without downtime.
3. Re-check the model landscape every quarter; swapping a model only means changing three lines (`.env`, `--served-model-name`, LiteLLM `model:`).

**Monitoring**

- HAProxy stats page, `docker compose ps`, and an uptime check against `https://ai.example.com/health`.
- LiteLLM spend/usage dashboard (per key and per forwarded user).
- Alert when a Spark leaves `UP` state in HAProxy; running on one node silently is the main operational risk.

---

## Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| vLLM container exits with out-of-memory or the Spark freezes | Fractions too high. Lower each `--gpu-memory-utilization` by 0.02-0.03 or reduce `--max-model-len`. Start containers sequentially. Free the page cache (see Step 3). |
| `Free memory ... less than desired GPU memory utilization` | Another container already took memory, or the page cache is full. Start in the compose order and drop caches. |
| Tool calls come back as plain text | Wrong `--tool-call-parser` for the model. Compare with the model card. |
| `deep-thinking` answer is empty or shows raw `<think>` text | Missing `--reasoning-parser=qwen3` (or the parser name for your model). |
| Entra error `AADSTS50011` (redirect URI mismatch) | The redirect URI in Entra must equal `${PUBLIC_URL}/oauth/microsoft/callback` exactly (https, no trailing slash). |
| User signs in but sees "pending" | No app role in the token. Check Enterprise app → *Users and groups* assignments and `OAUTH_ROLES_CLAIM=roles`. |
| Login loop / redirect problems behind the tunnel | `WEBUI_URL` must be the public HTTPS URL. |
| Cloudflare 524 on long answers | Cloudflare closes connections that send no bytes for ~100 s. Reasoning tokens stream continuously, so this mainly hits stuck backends. Check vLLM logs. |
| `cloudflared` cannot connect | Outbound TCP/UDP 7844 is blocked. Open it or start with `--protocol http2`. |
| LiteLLM reports `no healthy deployments` | Confirm `disable_cooldowns: true` is accepted by your version, and that HAProxy shows at least one server UP for that model. |
| Open MobileUI cannot sign in | Check Conditional Access (compliant device) and the Enterprise SSO plug-in; fall back to the Intune web link. |

---

## Alternatives

**Publishing options (Step 9)**

| Option | How it works | Pros | Cons |
|---|---|---|---|
| **A. Cloudflare Tunnel** (this guide) | Outbound tunnel from the VM | Free, simple, WebSockets work, no inbound rules | TLS terminates at a third party; DNS zone must be on Cloudflare |
| **B. Entra Application Proxy** | Connector on a Windows Server in the server VLAN dials out to Microsoft | Stays inside your Microsoft tenant, pre-authentication and Conditional Access at the edge | Needs a Windows Server connector host and P1 licences; test WebSocket/streaming behaviour with Open WebUI |
| **C. Publish via DMZ reverse proxy / WAF** | Your firewall team forwards 443 to a hardened reverse proxy | Full control, no third party | Needs an inbound rule, which this VLAN does not allow today |

**Maximum-quality thinking, degraded failover:** run Qwen3.8-Flash-Next (about 99 GiB) alone on Spark A, keep Qwen3.8-27B on Spark B as the HAProxy `backup` for `deep-thinking`, and drop the standby copies of `coding` and `everyday` from Spark A. Quality is higher in normal operation, but during an outage users get the smaller model and some capacity is lost.

**Cold standby:** keep only the primary models loaded and start the standby containers from a watchdog. This frees memory for larger primaries, but failover takes minutes (model load time), not seconds.

---

## References

- [EdgeBench: what runs best on a DGX Spark](https://qai.io/bench/edgebench/dgx-spark)
- [GPUwerk DGX Spark benchmarks](https://gpuwerk.com/docs/benchmarks/)
- [ThreatFrontier: best local models for DGX Sparks](https://threatfrontier.com/articles/best-local-ai-models-to-run-on-your-dgx-sparks)
- [Qwen3-Coder-Next NVFP4 for GB10 (model card)](https://huggingface.co/saricles/Qwen3-Coder-Next-NVFP4-GB10)
- [LiteLLM proxy documentation](https://docs.litellm.ai/docs/simple_proxy)
- [Open WebUI documentation](https://docs.openwebui.com/)
- [Open MobileUI on the App Store](https://apps.apple.com/app/open-mobileui/id6754266176)
- [Conduit (Open WebUI client)](https://github.com/cogwheel0/conduit)

## License

Documentation: MIT (or your choice). Each model, container image and tool keeps its own licence; check them before production use.
