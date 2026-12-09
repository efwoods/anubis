# Deployment plan: Neural Nexus production on AWS EC2 with deploy-on-push

Approved by Evan on 2026-12-07. The operating reference is `DEPLOY.md`; deployment_plan.md records the plan, the decisions and the progress.

## Status (2026-12-09)

| Step | State |
|---|---|
| 0.1 GitHub Actions billing lock | Done. The re-run of `deploy-production` received a runner and failed only at the AWS sign-in, as expected before the secrets exist. |
| 0.2 Stale Actions variables | Done. All 12 deleted. `HUGGINGFACE_TOKEN` and `LANGSMITH_API_KEY` differ from the keys in use. **`LLAMA_API_KEY` is the key still in `.env`: Evan rotates `LLAMA_API_KEY`.** |
| 1. `anubis` repository changes | Done on `f-anubis` and `test` (commit 6237134). Not yet on `main`. |
| 2. `anubis-customer-portal` repository changes | Done on the local `main` (commit 2624873; 20 portal tests pass). Not pushed. |
| 3. AWS setup | Pending (Evan). Needs step 1 on `main`, because `deploy/aws_setup.sh` and the instance user data read from `main`. |
| 4. Cutover | Pending. |

### Changes from the approved plan, made during step 1

- **No port is bound to `127.0.0.1`.** The production API reaches the portal server through `host.docker.internal:8200`, which is the Docker bridge address and not `127.0.0.1`, so a loopback binding would break the usage events. The same binding in `docker-compose-postgres.yml` would cut the local dev API off from the local Postgres. The security group already blocks every public port.
- **The EC2-only settings live in a new `docker-compose-ec2.yml`** and not in `docker-compose-prod.yml`. A `depends_on: postgres` inside `docker-compose-prod.yml` would make `docker-compose-prod.yml` invalid alone, and local production uses `docker-compose-prod.yml` alone until the cutover.
- **The workflow gate is a `validate` job, not a pytest job.** `validate` checks the syntax of the deploy scripts and the merge of the three compose files. A full pytest run needs the whole dependency install (torch and the audio stack) on the GitHub-hosted runner and was not verified, and an unverified gate in front of every production deploy is a risk of its own.
- **The instance has termination protection**, because terminating the instance deletes the volume that holds the database.

## Context

Production (Anubis API, customer portal server, Postgres, Redis) runs on the local development machine today and is reached through a Cloudflare tunnel on that machine. Production and dev share one Postgres database and one Redis. The goal: production lives on one EC2 instance; the local machine keeps a database and Redis for testing only, with the local portal as dev; a push to `main` in a repository deploys and restarts production automatically.

Decisions made (Evan, 2026-12-07):
- Evan runs every AWS step; Claude does the repository work and hands over exact commands.
- Portal **server** moves to EC2; portal browser client and the chat frontend stay on Vercel (Vercel already deploys on push to `main`).
- Postgres and Redis run as containers on the instance; today's local database is copied up as production.
- Trigger: GitHub Actions (design already in the repository). Blocked until the GitHub billing lock clears — see Step 0.

What already exists and is reused:
- `anubis/.github/workflows/deploy-production.yml` + `anubis/scripts/deploy.sh` — push to `main` → OIDC role → SSM runs `/opt/anubis/scripts/deploy.sh <sha>` (fetch, build image, `compose up -d`, wait healthy).
- `anubis-customer-portal/.github/workflows/deploy-production.yml` + `scripts/deploy.sh` — same pattern, drafted 2026-12-06, **uncommitted**.
- `anubis/docker-compose-postgres.yml` — the `pgvector/pgvector:pg16` service (compose project `anubis`, service `postgres`).
- `anubis/cloudflare/` (`config.yml`, `cloudflared.service`, `install.sh`) — tunnel routing `api.neuralnexus.site → localhost:8124` and `checkout-api.neuralnexus.site → localhost:8200`.
- `anubis/DEPLOY.md` §4 — one-time AWS setup notes.

## Target layout

One EC2 instance, `us-east-1`, **t3.medium** (4 GiB, Evan's choice), Ubuntu 24.04 x86_64, 80 GiB gp3 **encrypted**, IMDSv2 required. No S3 bucket (Evan's choice).

- Memory is tight: the stack idles near 3.2 GiB with the API peaking at 2.6 GiB, and the image is built on the box. The bootstrap script therefore creates a **4 GiB swap file**, and `deploy.sh` builds the new image while the old API is still serving, then swaps.
- CPU credits: **standard** (not `unlimited`), so a long image build can slow down but can never add a charge.
- Security group: one inbound rule, **port 22 from Evan's current IP only (/32)**, with key pair `aws-key-anubis`. With no bucket, `scp` is how the two `.env` files and the database dump reach the instance. Public traffic arrives through the Cloudflare tunnel (outbound) and deploys through SSM (outbound); neither needs an inbound port. The rule can be removed after cutover.
- Instance role: `AmazonSSMManagedInstanceCore` only.
- `/opt/anubis` — compose project `anubis`: `langgraph-api-prod` (8124), `redis`, `postgres`, `stripe-provision`.
- `/opt/anubis-customer-portal` — compose project `portal-live`: `portal-server` (8200).
- `cloudflared` systemd unit, same tunnel and hostnames as today, so no DNS, Stripe webhook, Auth0 or Vercel setting changes.

Local machine after cutover: `postgres16` + `anubis-redis-1` + `anubis-langgraph-api-dev-1` (:9600) + `portal-test` (:8202) remain as the test environment. Local prod API, `portal-live`, and the local `cloudflared` unit are stopped.

## Steps

### 0. Prerequisites (Evan)
1. **GitHub Actions billing lock** — Evan reports the lock cleared (2026-12-07). Claude confirms first thing by re-running the latest `deploy-production` run: the job must get past "not started" (the job will then fail on missing secrets, which is expected until Step 3).
2. **Remove the 12 stale Actions variables** on public `efwoods/anubis`. All were set on 2026-02-18 and no workflow reads them. Two (`POSTGRES_URI`, `ASYNC_POSTGRES_STORE_URI`) hold a connection string with a password for an old Supabase project (`db.pzeagvijkuyixurrdbla.supabase.co`) that Evan no longer uses; three hold keys (`HUGGINGFACE_TOKEN`, `LANGSMITH_API_KEY`, `LLAMA_API_KEY`). Claude deletes all 12 (`gh variable delete`) and compares each of the three keys against the current `.env` by hash, without printing either: a key still in use gets rotated by Evan, a retired key needs nothing. Evan deletes the old Supabase project if the project still exists.

### 1. Repository changes — `anubis` (Claude; in `wt/f-anubis`, committed to `f-anubis` and `test`)
- `docker-compose-prod.yml`:
  - unchanged. The new `docker-compose-ec2.yml` gives `langgraph-api-prod` `depends_on: postgres: condition: service_healthy` and `restart: unless-stopped` (today's restart policy is `no`; an instance reboot must bring production back).
- `docker-compose-postgres.yml`: add a healthcheck (`pg_isready`). `deploy.sh` runs three files together (`-f docker-compose-prod.yml -f docker-compose-postgres.yml -f docker-compose-ec2.yml`) so `postgres` joins the `anubis` project network and the API reaches the database as host `postgres`.
- `scripts/deploy.sh`:
  - use the three compose files;
  - before recreating the API, wait (bounded, about 10 minutes) while an upload batch is in flight — the same log check as release-flow step 2 in `CLAUDE.md`, because media jobs live in memory and a deploy kills them;
  - on an unhealthy result, print `docker compose logs --tail 80 langgraph-api-prod` so the Actions log shows the cause.
- New `scripts/backup_postgres.sh` + systemd timer unit under `deploy/`: nightly `pg_dump -Fc` to `/var/backups/anubis` on the instance, keep 7 days. This protects against a bad migration or deletion, **not** against losing the instance or the disk.
- New `deploy/ec2_bootstrap.sh`: idempotent first-boot script (swap file, Docker + compose plugin, git, clone both repositories to `/opt`, install `cloudflared` via the existing `cloudflare/install.sh` without starting the tunnel, install the backup timer).
- `.github/workflows/deploy-production.yml`: add a `validate` job in front of `deploy` (script syntax and compose merge). Keep `ubuntu-latest`.
- Docs: `DEPLOY.md` rewritten to the final layout; `CLAUDE.md` release-flow step 5 replaced ("push to `main` deploys; production no longer runs on the local machine") and the stale Python 3.11 / `uv.lock` lines corrected to match `Dockerfile.anubis.base` (3.12); delete `_CREATE_EC2_INSTANCE.md` (superseded, opens SSH to the world).
- No new environment variables. The production `.env` on the instance differs from the local one only in values: `POSTGRES_URI`, `VECTORSTORE_POSTGRES_URI`, `ASYNC_POSTGRES_STORE_URI` host `host.docker.internal` → `postgres`. `PORTAL_USAGE_EVENT_URL` stays `http://host.docker.internal:8200/...` (the portal publishes 8200 on the instance host).

### 2. Repository changes — `anubis-customer-portal` (Claude)
- Review and commit the drafted `.github/workflows/deploy-production.yml` and `scripts/deploy.sh`. `src/server/docker-compose.yml` stays unchanged.
- Portal `.env` on the instance is today's live file unchanged (`NN_API_BASE_URL=https://api.neuralnexus.site`).

### 3. AWS setup (Evan, in CloudShell; Claude supplies a single commented script)
1. Instance role + profile (SSM core).
2. Security group with the single port-22 rule from Evan's IP.
3. Launch the t3.medium with the profile, key pair `aws-key-anubis`, standard CPU credits, and `deploy/ec2_bootstrap.sh` as user data.
4. GitHub OIDC provider + one deploy role trusted only for `repo:efwoods/anubis:ref:refs/heads/main` and `repo:efwoods/anubis-customer-portal:ref:refs/heads/main`, allowed `ssm:SendCommand` (that instance, `AWS-RunShellScript` only) and `ssm:GetCommandInvocation`.
5. `gh secret set AWS_DEPLOY_ROLE_ARN` and `EC2_INSTANCE_ID` on both repositories (Claude can run these once Evan pastes the two values).

### 4. Cutover (together; about 15 minutes of downtime)
1. Confirm no upload batch is in flight on `anubis-langgraph-api-prod-1`; stop the local prod API and `portal-live`.
2. `pg_dump -Fc` from `postgres16` (71 MB); `scp` the dump and the two production `.env` files to the instance (`/opt/anubis/.env`, `/opt/anubis-customer-portal/src/server/.env`, mode 600).
3. On the instance (SSM session): start `postgres`, `pg_restore`, compare row counts for `thread`, `assistant`, `store`, `checkpoints`, `api_metrics`; confirm extensions `vector`, `ltree`, `btree_gin`.
4. First deploy of both repositories via `workflow_dispatch`.
5. Stop and disable local `cloudflared`; start it on the instance. (Never both: two connectors on one tunnel split traffic between the machines.)
6. Local test side: nothing to change — dev API and `portal-test` already point at the local database and Redis.

Rollback: stop `cloudflared` on the instance, re-enable locally, start the local prod stack. Data written on EC2 after cutover would need a dump back, so decide within the first hour.

## Verification
- Billing lock: re-run shows the job starting.
- `curl https://api.neuralnexus.site/ok` and `https://checkout-api.neuralnexus.site/healthz` answer from the instance (local stack stopped).
- Send a message to an existing avatar on neuralnexus.site: reply streams, earlier thread history is present (data migrated), a new `api_metrics` row appears on the instance.
- Open billing in the app: portal loads usage (API → portal usage event and portal → API both work).
- Push a trivial commit through `f-anubis → test → merge-deploy`: the Actions run goes green and `docker inspect` on the instance shows a new container start time; repeat with a portal commit.
- Reboot the instance: all services return unaided.
- Next morning: a dump exists in `/var/backups/anubis`.
- `free -h` on the instance during a deploy build: swap in use is acceptable, the running API staying healthy is the test.
- Local: `:9600` dev API and `:8202` portal still work against the local database.

## Costs and known limits
- Fixed: about $40/month (t3.medium on demand ≈ $30, 80 GiB gp3 ≈ $6.40, public IPv4 address ≈ $3.65). The instance bills whether or not anything is pushed.
- Per push: $0. GitHub-hosted runners are free on public repositories, SSM Run Command is free, inbound data (image layers, packages) is free, and standard CPU credits cannot overrun.
- Single instance, backups on the same disk: losing the instance or volume loses production data back to whatever copy exists elsewhere. Optional off-box protection without a bucket: a daily EBS snapshot policy (Data Lifecycle Manager), roughly $0.05 per GB-month of changed data — well under $1/month at 71 MB. Not included unless Evan asks.
- If 4 GiB proves too little (API killed during builds or large uploads), resizing to t3.large is a stop / change type / start, about two minutes of downtime.
- Each deploy restarts the API (a few seconds to a minute of refused requests) and runs `stripe-provision --live` (idempotent writes to live Stripe), as today.
- A commit to the frontend deploys through Vercel, not this pipeline.
