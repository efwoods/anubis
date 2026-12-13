# Deploying Anubis to AWS EC2

Sections 1 to 3 were written 2026-10-02 and record the measurements and the options considered; sections 4 onward describe the layout chosen on 2026-12-07. Region: `us-east-1` (chosen; change the region and re-read the price lists if the deployment goes elsewhere).

Costs below exclude data transfer out, burstable-CPU surplus credit charges, and API CPU use under load. Those three values are **not measured**.

## 1. Measured resource use

Measured on the local host on 2026-10-02 against the running prod stack.

| Component | Measured value | Source |
|---|---|---|
| API container `anubis-langgraph-api-prod-1` | 1.668 GiB in use; 2.606 GiB peak (2,798,063,616 B, includes page cache) | `docker stats`; cgroup `memory.peak` |
| API container average CPU (idle, 1,318 s uptime) | 50.254 s ÷ 1,318 s = 0.0381 cores | cgroup `cpu.stat` `usage_usec` |
| Postgres 16 (`pgvector` 0.8.2, `ltree` 1.2, `btree_gin` 1.3) | 291.7 MiB RAM; database `postgres` = 24,390,204,439 B, shared by dev and prod | `docker stats`; `pg_database_size` |
| Redis | 1,286,440 B used; 1,344,408 B peak; 0 keys | `redis-cli info memory`; `redis-cli dbsize` |
| Grafana + Prometheus + `phone_worker` | 233.6 + 40.9 + 18.73 = 293.23 MiB | `docker stats` |
| API image `evdev3/anubis-langgraph-api:latest` | 14.6 GB | `docker images` |
| Hugging Face cache `~/.cache/huggingface` | 11,756,179,369 B | `du -sb` |
| NLTK cache `~/.cache/nltk_data` | 73,725,591 B | `du -sb` |

Idle peak RAM for the whole prod stack: 2.606 GiB + (291.7 + 233.6 + 40.9 + 18.73 + 4.492) MiB = 3.182 GiB.

**Not measured:**
- Peak RAM and CPU under request load. To measure, sample `docker stats --no-stream` every second while sending a batch of `/message` requests plus one audio upload, then read `memory.peak` and `cpu.stat` from `/sys/fs/cgroup/system.slice/docker-<container id>.scope/`.
- The prod-only share of the 24,390,204,439 B Postgres database.

## 2. AWS prices

Sources: AWS public price lists for `us-east-1`, on-demand, Linux, 730 hours per month.
- EC2 and EBS: `b0.p.awsstatic.com` meteredUnitMaps, published 2026-09-25.
- RDS: `AmazonRDS` offer, published 2026-10-01.
- ElastiCache: `AmazonElastiCache` offer, published 2026-09-14.
- Public IPv4: `AmazonVPC` offer.

| Item | Rate | Per month |
|---|---|---|
| EC2 t3.medium (2 vCPU, 4 GiB) | $0.0416/h | $30.368 |
| EC2 t3.large (2 vCPU, 8 GiB) | $0.0832/h | $60.736 |
| EC2 m7i.large (2 vCPU, 8 GiB, not burstable) | $0.1008/h | $73.584 |
| EC2 t3.xlarge (4 vCPU, 16 GiB) | $0.1664/h | $121.472 |
| EBS gp3 storage | $0.08/GB-month | — |
| Public IPv4 address | $0.005/h | $3.65 |
| RDS PostgreSQL db.t4g.small (2 vCPU, 2 GiB), Single-AZ | $0.032/h | $23.36 |
| RDS gp3 storage | $0.115/GB-month | — |
| RDS backup storage | $0.095/GB-month | — |
| ElastiCache cache.t4g.micro, Redis engine (0.5 GiB) | $0.016/h | $11.68 |
| ElastiCache cache.t4g.micro, Valkey engine (0.5 GiB) | $0.0128/h | $9.344 |

## 3. Deployment options and monthly cost

### Option A: everything on one EC2 instance (Docker Compose)

Disk needed (measured): 14.6 + 11.756 + 0.074 + 24.39 = 50.82 GB. Chosen EBS size: 60 GiB × $0.08 = $4.80.

| Instance | Arithmetic | Per month |
|---|---|---|
| t3.large | $60.736 + $4.80 + $3.65 | **$69.186** |
| t3.medium | $30.368 + $4.80 + $3.65 | **$38.818** |

The t3.medium leaves 4 − 3.182 = 0.818 GiB above the measured idle peak. Whether 0.818 GiB of headroom survives load is not measured.

### Option B: EC2 for the API, RDS for Postgres, ElastiCache for Redis

Chosen sizes: 30 GiB EC2 disk ($2.40), 30 GiB RDS storage (30 × $0.115 = $3.45).

$60.736 (t3.large) + $2.40 + $3.65 + $23.36 + $3.45 + $11.68 = **$105.276/month**

Verify before choosing Option B:
- Which `pgvector`, `ltree`, and `btree_gin` versions RDS PostgreSQL 16 offers.
- Whether `langgraph-api` works against the Valkey engine (Valkey is $2.336/month cheaper than Redis).

### Option C: Option B with Redis kept on the instance

Redis holds 1,344,408 B at peak, so a managed cache adds cost without a measured need.

$105.276 − $11.68 = **$93.596/month**

## 4. Production layout (decided 2026-12-07)

Option A on a **t3.medium**, with no S3 bucket. One EC2 instance in `us-east-1` runs everything:

| Path on the instance | Compose project | Services | Published on the instance |
|---|---|---|---|
| `/opt/anubis` | `anubis` | `langgraph-api-prod`, `postgres`, `redis`, `stripe-provision` | API on 8124, Postgres on 5432 |
| `/opt/anubis-customer-portal` | `portal-live` | `portal-server` | portal server on 8200 |

- **Public traffic** arrives through the Cloudflare tunnel (`deploy/cloudflared/`): `api.neuralnexus.site → localhost:8124`, `checkout-api.neuralnexus.site → localhost:8200`. The tunnel is outbound, so no public port is open and no DNS record, Stripe webhook address or Vercel setting changed in the move.
- **Deploys** arrive through AWS Systems Manager Run Command, also outbound.
- **The security group has one inbound rule:** SSH from one administrator address. With no bucket, `scp` is how `.env` files reach the instance. Remove the rule when no copy is pending.
- **The portal browser client and the chat frontend stay on Vercel.** Vercel builds both on push to `main`.
- **The local machine is the test environment:** `postgres16`, `anubis-redis-1`, the dev API on :9600 and the `portal-test` server on :8202. Production no longer runs on the local machine.

Three compose files make up the production stack on the instance; `scripts/deploy.sh` always passes all three:

```bash
docker compose -f docker-compose-prod.yml -f docker-compose-postgres.yml -f docker-compose-ec2.yml <command>
```

The production `.env` on the instance differs from the local `.env` in one way: `POSTGRES_URI`, `VECTORSTORE_POSTGRES_URI` and `ASYNC_POSTGRES_STORE_URI` use the host `postgres` where the local `.env` uses `host.docker.internal`. `PORTAL_USAGE_EVENT_URL` keeps `http://host.docker.internal:8200/internal/usage-event`, because the portal server is published on the instance host.

**Memory.** A t3.medium has 4 GiB; the stack idles near 3.2 GiB. `deploy/ec2_bootstrap.sh` creates a 4 GiB swap file. When the production API is killed during a build or a large upload, resize to t3.large: stop the instance, change the instance type, start the instance (about two minutes offline).

**Cost.** About $40 a month: t3.medium on demand (about $30), 80 GiB gp3 (about $6.40), one public IPv4 address (about $3.65). CPU credits are `standard`, so a long build slows down and never adds a charge. A push to `main` costs nothing: GitHub-hosted runners are free on a public repository and Run Command is free.

## 5. Automatic deploy on push to `main`

### Why not a self-hosted GitHub runner

`efwoods/anubis` is a **public** repository. A self-hosted runner on a public repository can be made to run code from outside contributors on the same machine that holds `.env`.

Instead, a GitHub-hosted job signs in to AWS through OpenID Connect (no stored AWS keys) and uses Run Command to execute a deploy script on the instance. No image registry is needed: the image is built on the instance.

### What a push does

`.github/workflows/deploy-production.yml` (anubis) and the workflow of the same name in `anubis-customer-portal`:

1. `validate` (anubis) checks the syntax of the deploy scripts and that the three compose files still merge. `test` (portal) runs the portal unit tests.
2. `deploy` assumes the role `anubis-github-deploy` and runs `/opt/anubis/scripts/deploy.sh <commit>` (or `/opt/anubis-customer-portal/scripts/deploy.sh <commit>`) on the instance.
3. `scripts/deploy.sh` checks out the commit, builds the image while the previous production container is still serving, waits up to ten minutes for a running upload batch, recreates the changed containers, and fails the workflow when the production container is not healthy within five minutes.

The portal workflow runs only when a push touches `src/server/**`, `scripts/deploy.sh` or the workflow file.

To deploy by hand, on the instance: `sudo /opt/anubis/scripts/deploy.sh $(git -C /opt/anubis rev-parse origin/main)`.

### One-time setup

1. **AWS** (AWS CloudShell, `us-east-1`):
   ```bash
   curl -fsSLO https://raw.githubusercontent.com/efwoods/anubis/main/deploy/aws_setup.sh
   ADMINISTRATOR_ADDRESS=<public IPv4 address of the local machine> bash aws_setup.sh
   ```
   `deploy/aws_setup.sh` creates the instance role, the security group, the instance, the GitHub OpenID Connect provider and the deploy role, and prints the instance identifier, the deploy role ARN and the public address. The instance runs `deploy/ec2_bootstrap.sh` on first boot (swap file, Docker, both clones, the backup timer, `cloudflared` installed but stopped).
   **An EC2 instance made by hand** (the production EC2 instance `anubis-prod`, Ubuntu 26.04, adopted on 2026-12-10): pass the Name tag of the existing EC2 instance as `INSTANCE_NAME`, and `deploy/aws_setup.sh` creates the roles for the existing EC2 instance and launches nothing. `deploy/aws_setup.sh` does three things only for an EC2 instance that `deploy/aws_setup.sh` launches, so do the three things by hand: attach the instance profile (`aws ec2 associate-iam-instance-profile --instance-id <instance identifier> --iam-instance-profile Name=anubis-ec2-instance`), turn on termination protection (`aws ec2 modify-instance-attribute --instance-id <instance identifier> --disable-api-termination`), and run `deploy/ec2_bootstrap.sh` as root over SSH. The existing EC2 instance keeps the security group of the existing EC2 instance; the security group `anubis-production` that `deploy/aws_setup.sh` creates stays unattached.
2. **GitHub secrets**, on both repositories:
   ```bash
   for repository in efwoods/anubis efwoods/anubis-customer-portal; do
       gh secret set EC2_INSTANCE_ID --repo "$repository" --body "<instance identifier>"
       gh secret set AWS_DEPLOY_ROLE_ARN --repo "$repository" --body "<deploy role ARN>"
   done
   ```

### Cutover (run from the local machine)

**Carried out on 2026-12-10 with a fresh production database (Evan's decision):** steps 3 and 6 (the dump and the restore) were skipped, and the production API created an empty schema on first start. The earlier production data remains in the local `postgres16` database, which is now the dev database only.

`ADDRESS` is the public address printed by `deploy/aws_setup.sh`; `KEY` is `~/.ssh/aws-key-anubis.pem`.

1. Wait for the bootstrap: `ssh -i $KEY ubuntu@$ADDRESS 'sudo tail -n 5 /var/log/anubis-bootstrap.log'` ends with `Bootstrap finished.`
2. Confirm no upload batch is running on the local production API, then stop local production: the `langgraph-api-prod` container and the `portal-live` project.
3. Dump the local database: `docker exec postgres16 sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" --format=custom' > anubis.dump`
4. Prepare the production `.env` for the instance: a copy of the local production `.env` with `@host.docker.internal:5432` replaced by `@postgres:5432` in the three Postgres addresses.
5. Copy to the instance with `scp -i $KEY`, then move into place with `sudo` (mode 600):
   - the prepared `.env` → `/opt/anubis/.env`
   - the portal `src/server/.env` → `/opt/anubis-customer-portal/src/server/.env`
   - `~/.cloudflared/980ecf10-3835-4226-a164-dc22d13b2dc9.json` → `/etc/cloudflared/`
   - `anubis.dump` → `/home/ubuntu/anubis.dump`
   - optional, saves a 1.5 GB download on first start: `~/.cache/huggingface` → `/root/.cache/huggingface`
6. On the instance, start Postgres alone and restore:
   ```bash
   cd /opt/anubis
   sudo docker compose -f docker-compose-prod.yml -f docker-compose-postgres.yml -f docker-compose-ec2.yml up -d postgres
   sudo docker exec -i postgres16 sh -c 'pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" --no-owner' < /home/ubuntu/anubis.dump
   ```
   Compare the row counts of `thread`, `assistant`, `store`, `checkpoints` and `api_metrics` with the local database, and confirm the extensions `vector`, `ltree` and `btree_gin`.
7. Run the `deploy-production` workflow once by hand in each repository (`gh workflow run deploy-production --repo <repository>`). The first anubis deploy builds the base image and takes the longest.
8. Move the tunnel. On the local machine: `sudo systemctl disable --now cloudflared`. On the instance: `sudo systemctl enable --now cloudflared`. Never run both: two connectors on one tunnel split public traffic between the two machines.
9. Point the local `portal-test` server at the dev API: `NN_API_BASE_URL` in the portal `.env.dev` names port 8124, the local production API that no longer runs; change the port to 9600 and recreate the `portal-test` container.

**Rollback:** stop `cloudflared` on the instance, enable `cloudflared` on the local machine, start the local production stack. Rows written on the instance after the cutover need a dump back to the local database, so decide early.

## 6. Backups

`deploy/anubis-postgres-backup.timer` runs `scripts/backup_postgres.sh` nightly at 08:30 UTC: a `pg_dump` custom-format file in `/var/backups/anubis`, seven days kept. The header of `scripts/backup_postgres.sh` carries the restore command.

**The dump files live on the same volume as the database.** The dump files protect against a bad migration or a deletion, and do not protect against losing the instance or the volume. A daily EBS snapshot policy (Amazon Data Lifecycle Manager) closes the gap for well under $1 a month and is not set up.

The instance has termination protection (`--disable-api-termination`), because terminating the instance deletes the volume.

## 7. Media downloads from YouTube (cookies file or proxy)

YouTube answers a request from a data-centre address with "Sign in to confirm you're not a bot" and serves no media. The EC2 instance has a data-centre address, so since the cutover on 2026-12-10 every YouTube address submitted to the production API fails unless one of the two settings below is present (found on 2026-12-12, when the audio of a YouTube video was added to the NAVI avatar). Every `yt_dlp` call of the API reads both settings through `src/anubis/utils/media_download_access.py`.

**Cookies file (try the cookies file first).**

1. Sign in to YouTube with a Google account kept for this purpose only, in a private browser window. Never use a personal account: YouTube can suspend an account whose cookies are used from a server.
2. Export the cookies of `youtube.com` in Netscape format (the `cookies.txt` format `yt_dlp` documents), then close the private window without signing out. Signing out invalidates the exported cookies.
3. Copy the cookies file to the instance: `scp youtube_cookies.txt anubis-prod:/opt/anubis/secrets/youtube_cookies.txt`. `secrets/` is in `.gitignore` and `.dockerignore`, so the cookies file is never committed and never built into the image. `/opt/anubis` is mounted at `/deps/anubis` in the API container.
4. Add to `/opt/anubis/.env`: `MEDIA_DOWNLOAD_COOKIES_FILE=/deps/anubis/secrets/youtube_cookies.txt`
5. Recreate the production API (a restart keeps the old environment).
6. Check from the instance: `docker exec anubis-langgraph-api-prod-1 yt-dlp --cookies /deps/anubis/secrets/youtube_cookies.txt --skip-download https://www.youtube.com/watch?v=Ib5QwG4ScFI`

The API downloads with a private copy of the cookies file for each call, so the cookies file on the instance is never rewritten. Exported cookies expire: when YouTube uploads start failing with the same refusal again, export the cookies file again.

**Proxy.** When YouTube refuses the instance even with cookies, set `MEDIA_DOWNLOAD_PROXY_URL` in `/opt/anubis/.env` to a proxy with a residential address (`http://user:password@host:port`). The proxy carries `yt_dlp` downloads only, never web page fetches.

**All three parts are needed (measured on the instance on 2026-12-12 with the video `Ib5QwG4ScFI`).**

| Cookies file | Deno and `yt-dlp-ejs` | `yt-dlp` | Answer of YouTube |
| --- | --- | --- | --- |
| no | no | 2026.8.19 | "Sign in to confirm you're not a bot" |
| yes | no | 2026.8.19 | "The page needs to be reloaded" (no format without the solved challenge script) |
| yes | yes | 2026.8.19 with `yt-dlp-ejs` 0.8.0 | the challenge solver fails on the current player script |
| yes | yes | 2026.12.6 with `yt-dlp-ejs` 0.9.0 | the audio is served |
| no | yes | 2026.12.6 | "Sign in to confirm you're not a bot" |

YouTube changes the player script often. When signed-in downloads fail again with "n challenge solving failed", raise `yt-dlp` and `yt-dlp-ejs` together in `pyproject.toml` and `production-constraints.txt` (`uv pip install --dry-run "yt-dlp[default]"` names the matching pair).

**Exporting the cookies file from Chrome on the development machine.** `yt_dlp.cookies.extract_cookies_from_browser("chrome")` reads the cookie store of the Chrome profile; the `secretstorage` package must be installed, or the GNOME keyring key is not read and the sign-in cookies come out empty. Keep only the cookies of `youtube.com` (the cookie store holds every site of the profile), and do not browse YouTube in that profile afterwards: YouTube rotates the cookies of a session in use, which ends the exported copy early.

**Native packages are pinned.** `Dockerfile.anubis.base` pins `ffmpeg-7`, `libsndfile`, `libgomp` and `chromium` and ends the native section with a check that `ffmpeg`, `ffprobe`, `chromium` and `deno` start. The unpinned install of 2026-12-10 took builds that need glibc 2.44 on a base image with glibc 2.43, so `ffmpeg`, `ffprobe` and `chromium` could not start in production until the release of this section.

## 8. Reading a production conversation (conversation trace export)

`scripts/export_conversation_traces.py` reads a conversation from Postgres as JSON: the turns, the tool calls, the newest system prompt, and the store records the avatar holds about the person. The export is read-only and makes no model call. The production database is reachable only on the instance, so run the export inside the production API container and send the JSON to standard output:

```bash
# On the instance: list the conversations of an avatar.
sudo docker compose -f docker-compose-prod.yml -f docker-compose-postgres.yml -f docker-compose-ec2.yml exec -T langgraph-api-prod \
    python scripts/export_conversation_traces.py --assistant-id <assistant id> --list

# One conversation as JSON (standard output; copy the file to the development machine with scp).
sudo docker compose -f docker-compose-prod.yml -f docker-compose-postgres.yml -f docker-compose-ec2.yml exec -T langgraph-api-prod \
    python scripts/export_conversation_traces.py --thread-id <thread id> --stdout > /tmp/<thread id>.json
```

Run both commands from `/opt/anubis`, with the same three compose files `scripts/deploy.sh` passes. The exported file holds the words of a real conversation: delete `/tmp/<thread id>.json` on the instance after the copy.

## 9. Warnings

- **Live Stripe writes on every deploy.** Every production `up` runs `stripe-provision --live`, which writes to the live Stripe account. Re-running `stripe-provision` changes nothing, so the writes are safe, but the writes happen on every deploy.
- **Downtime.** Each deploy that changes the image recreates the production container: requests are refused from the recreate until the healthcheck passes. `dcrp.sh` runs `down` before `up` and is not used on the instance.
- **Upload batches.** Media jobs live in memory. `scripts/deploy.sh` waits up to ten minutes for a running upload batch and then deploys anyway.
- **Branch.** The integration branch is `test`. Only a push to `main` triggers a deploy.
- **One instance.** No failover; see Backups.
