# Running production locally behind the Cloudflare tunnel

This guide serves `api.neuralnexus.site` and `checkout-api.neuralnexus.site` from the local machine through the Cloudflare tunnel `980ecf10-3835-4226-a164-dc22d13b2dc9`. Production has run on EC2 since the cutover of 2026-12-10 (`DEPLOY.md` section 5). Use this guide for the rollback, or for a deliberate return to local hosting.

The tunnel is outbound only. No router port, public IP or TLS certificate is needed on the local machine: Cloudflare terminates HTTPS and forwards each request over the tunnel to a local port.

## Limits of the tunnel

- **Every request body is capped at 100 MB** (Cloudflare Free and Pro plans). The tunnel cannot lift the cap: tunnel traffic passes through the same Cloudflare proxy as an orange-cloud DNS record. When an upload goes over the cap, Cloudflare drops the connection before the API sees the request. The browser reports `NetworkError when attempting to fetch resource` (Firefox) or `Failed to fetch` (Chrome), and the API log has no line for the request. A two-minute iPhone `.MOV` is usually over 100 MB.
- A request that waits more than 100 seconds for the first response byte gets a Cloudflare 524 error. `/update_avatar_identity_with_media` answers 202 as soon as the files are read, so the 100-second limit only matters for slow synchronous endpoints.

To upload files larger than 100 MB, follow `docs/EC2_WITHOUT_TUNNEL.md`.

## Files

| File | Purpose |
|---|---|
| `cloudflare/config.yml` | Ingress rules for the local machine. Copy `cloudflare/config.yml` to `~/.cloudflared/config.yml`. |
| `cloudflare/cloudflared.service` | systemd unit that runs the tunnel with `~/.cloudflared/config.yml`. Install the unit at `/etc/systemd/system/cloudflared.service`. |
| `cloudflare/install.sh` | First-time install of the `cloudflared` package and service. |
| `~/.cloudflared/980ecf10-3835-4226-a164-dc22d13b2dc9.json` | Tunnel credentials. Not in git; keep the file at mode 600. |

Ingress (`cloudflare/config.yml`):

| Public hostname | Local service |
|---|---|
| `api.neuralnexus.site` | `http://localhost:8124`, the `langgraph-api-prod` container (`docker-compose-prod.yml`, `8124:8000`) |
| `checkout-api.neuralnexus.site` | `http://localhost:8200`, the `portal-live` portal server (container port 8080) |

## Rule: one connector at a time

Never run `cloudflared` for this tunnel on the local machine and the EC2 instance at the same time. With two connectors, Cloudflare splits public traffic between the two machines, and requests land on two different databases. Check before starting either one:

```bash
ssh anubis-prod 'systemctl is-active cloudflared'   # must print "inactive" before cloudflared starts locally
systemctl is-active cloudflared                      # local machine
```

## First-time setup on the local machine

1. Put the credentials file in place: `~/.cloudflared/980ecf10-3835-4226-a164-dc22d13b2dc9.json` (mode 600). The EC2 instance has a copy at `/etc/cloudflared/`.
2. Copy the config: `cp cloudflare/config.yml ~/.cloudflared/config.yml`. The `credentials-file:` line in the config points to `/home/user/.cloudflared/`; change the line if the home directory is different.
3. Install the `cloudflared` package from the Cloudflare apt repository (the `curl`, `tee` and `apt-get` lines of `cloudflare/install.sh`). Do not run the `cloudflared service install` line of `cloudflare/install.sh`: `cloudflared service install` writes a token-based unit that ignores `~/.cloudflared/config.yml`. Then install the unit: `sudo cp cloudflare/cloudflared.service /etc/systemd/system/cloudflared.service && sudo systemctl daemon-reload`. Check that the `ExecStart` path matches `command -v cloudflared`: the local unit installed now uses `/usr/local/bin/cloudflared`.
4. Do not enable the service yet. Follow the next section.

## Switching production from EC2 to the local machine

1. **Check for a running upload batch on EC2.** Media jobs live in memory and are lost when the API stops. Every `POST /update_avatar_identity_with_media` in `ssh anubis-prod 'docker logs anubis-langgraph-api-prod-1'` must have a later `Upload batch <id> billed …` or `Upload batch <id> consumed no vendor tokens` line.
2. **Decide what happens to the data.** Since 2026-12-10, production rows have been written to the EC2 database. To keep the EC2 rows, dump the EC2 database and restore the dump into the local `postgres16` (the restore command is in the header of `scripts/backup_postgres.sh`). The local `postgres16` is also the dev database, so take a local dump first.
3. **Start the local production stack:** `./dcrp.sh`, which runs `docker compose -f docker-compose-prod.yml down` and then `up`. The local `.env` uses `host.docker.internal` in `POSTGRES_URI`, `VECTORSTORE_POSTGRES_URI` and `ASYNC_POSTGRES_STORE_URI`. Start the portal `portal-live` project on :8200 from `anubis-customer-portal`.
4. **Wait for health:** `curl -fsS http://localhost:8124/ok` and `curl -fsS http://localhost:8200/` must both answer.
5. **Move the tunnel:**
   ```bash
   ssh anubis-prod 'sudo systemctl disable --now cloudflared'
   sudo systemctl enable --now cloudflared
   ```
6. **Check from outside:** `curl -fsS https://api.neuralnexus.site/ok`, then `journalctl -u cloudflared -n 20` should show four registered tunnel connections.
7. **Stop EC2 production** so a deploy started by a push to `main` cannot serve stale data: on the instance, `cd /opt/anubis && sudo docker compose -f docker-compose-prod.yml -f docker-compose-postgres.yml -f docker-compose-ec2.yml stop langgraph-api-prod`. Remember that a push to `main` starts the `deploy-production` workflow, which restarts the EC2 production API.
8. **Point the local `portal-test` server back** if needed: `NN_API_BASE_URL` in the portal `.env.dev` was changed to port 9600 at the cutover.

No DNS record, Vercel variable (`VITE_NEURAL_NEXUS_API_BASE_URL`) or Stripe webhook address changes: the hostnames stay the same.

## Switching back to EC2

Follow step 8 of the cutover in `DEPLOY.md` section 5 in reverse: `sudo systemctl disable --now cloudflared` locally, then `ssh anubis-prod 'sudo systemctl enable --now cloudflared'`.

## Day-to-day commands

```bash
systemctl status cloudflared --no-pager      # running, and which config file
journalctl -u cloudflared -f                 # connection log
cloudflared tunnel info 980ecf10-3835-4226-a164-dc22d13b2dc9   # connectors per machine (needs ~/.cloudflared/cert.pem)
sudo systemctl restart cloudflared           # after editing ~/.cloudflared/config.yml
```

## Troubleshooting

| Symptom | Cause |
|---|---|
| `NetworkError` / `Failed to fetch` on a large upload, nothing in the API log | Request body over 100 MB. See `docs/EC2_WITHOUT_TUNNEL.md`. |
| Cloudflare 502 or 1033 | The tunnel is up but nothing answers on :8124 or :8200, or no connector is running. |
| Cloudflare 524 | The origin took over 100 seconds to send the first byte. |
| Some requests reach old data | Two connectors are running. Stop one. |
