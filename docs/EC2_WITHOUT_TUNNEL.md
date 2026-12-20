# Serving production from EC2 without the Cloudflare tunnel

This guide moves `api.neuralnexus.site` off the Cloudflare tunnel, so browsers connect to the EC2 instance `anubis-prod` directly. Caddy on the EC2 instance terminates HTTPS with a Let's Encrypt certificate and forwards each request to the production API on port 8124.

**`checkout-api.neuralnexus.site` stays on the Cloudflare tunnel** (decided 2026-12-19). The portal has no large uploads, so the portal keeps Cloudflare's TLS and protection, and `cloudflared` keeps running on the EC2 instance.

To run production on the local machine behind the tunnel instead, see `docs/LOCAL_WITH_TUNNEL.md`.

## Why

Cloudflare caps every request body at 100 MB (Free and Pro plans), and traffic through a Cloudflare tunnel passes through the same Cloudflare proxy, so the tunnel has the same cap. An upload over 100 MB never reaches the API: the browser shows `NetworkError when attempting to fetch resource` and the API log has no line for the request. On 2026-12-19, a two-minute `.MOV` uploaded in the Voice section failed this way. Without the tunnel, the upload size is limited only by Caddy (`request_body max_size` below) and by the memory of the EC2 instance.

## What changes

| | With the tunnel (now) | Without the tunnel |
|---|---|---|
| Upload size limit | 100 MB | `max_size` in `deploy/caddy/Caddyfile` (500 MB) |
| TLS | Cloudflare | Caddy on the EC2 instance, Let's Encrypt, renewed automatically |
| Inbound ports | SSH from one administrator address only | 80 and 443 from anywhere, plus SSH |
| `checkout-api.neuralnexus.site` | Tunnel | Tunnel (unchanged) |
| Public IP of the EC2 instance | Hidden | Published in DNS |
| DDoS protection and WAF for the API | Cloudflare | None: the EC2 instance takes every API request directly |
| Public hostnames, Vercel `VITE_NEURAL_NEXUS_API_BASE_URL`, Stripe webhook address | — | Unchanged |

**Memory warning.** `update_avatar_identity_with_media` (`src/api/webapp.py`) reads each uploaded file whole into memory (`await uf.read()`), and processing a video holds further copies. The t3.medium has 4 GiB and the stack idles near 3.2 GiB. A video of several hundred megabytes can get the production API killed. Keep the Caddy `max_size` small enough for the instance type, or resize to t3.large first (`DEPLOY.md` section 4, "Memory").

## Before starting

- AWS CLI signed in for `us-east-1` (`aws login`).
- Access to the Cloudflare DNS records of `neuralnexus.site` (dashboard, or an API token with DNS edit permission for the `neuralnexus.site` zone).
- No upload batch running on the production API: every `POST /update_avatar_identity_with_media` in `ssh anubis-prod 'docker logs anubis-langgraph-api-prod-1'` has a later `Upload batch <id> billed …` or `Upload batch <id> consumed no vendor tokens` line.

## Steps

### 1. Look up the EC2 instance and the security group

```bash
aws ec2 describe-instances --region us-east-1 \
    --filters Name=tag:Name,Values=anubis-prod Name=instance-state-name,Values=running \
    --query 'Reservations[].Instances[].{instance:InstanceId,address:PublicIpAddress,groups:SecurityGroups[].GroupId}'
```

Write down the instance identifier and the security group identifier.

### 2. Give the EC2 instance a fixed address (Elastic IP)

The automatic public address of the EC2 instance changes on every stop and start, which would break the DNS record.

`anubis-prod` already holds the Elastic IP `52.44.2.239` (`eipalloc-0879a131e149529ed`, checked 2026-12-20 with `aws ec2 describe-addresses`), so skip step 2 for `anubis-prod`.

```bash
aws ec2 allocate-address --region us-east-1 --domain vpc \
    --tag-specifications 'ResourceType=elastic-ip,Tags=[{Key=Name,Value=anubis-prod}]'
aws ec2 associate-address --region us-east-1 --instance-id <instance identifier> --allocation-id <allocation identifier>
```

Associating the Elastic IP replaces the current public address, so the `HostName ec2-52-44-2-239.compute-1.amazonaws.com` line under `Host anubis-prod` in `~/.ssh/config` stops working. Change `HostName` to the Elastic IP, then check `ssh anubis-prod true`. An associated Elastic IP costs the same as the current public IPv4 address (about $3.65 a month). An Elastic IP left unassociated is still billed.

### 3. Open ports 80 and 443

```bash
for port in 80 443; do
    aws ec2 authorize-security-group-ingress --region us-east-1 --group-id <security group identifier> \
        --ip-permissions "IpProtocol=tcp,FromPort=${port},ToPort=${port},IpRanges=[{CidrIp=0.0.0.0/0}],Ipv6Ranges=[{CidrIpv6=::/0}]"
done
```

The security group `sg-0f37f453fdb64bb96` (`launch-wizard-1`) of `anubis-prod` already allows 80 and 443 from anywhere (checked 2026-12-20), and also allows SSH from anywhere, not from one administrator address as `DEPLOY.md` says. Port 80 is needed for the Let's Encrypt HTTP challenge and for the redirect to HTTPS. **Never open 8124, 8200 or 5432.** The containers publish 8124 (API), 8200 (portal) and 5432 (Postgres) on every interface of the EC2 instance, so the security group is the only guard in front of the containers. Step 9 adds a second guard.

### 4. Install Caddy

```bash
ssh anubis-prod
sudo apt-get install -y debian-keyring debian-archive-keyring apt-transport-https curl gpg
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | sudo gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' | sudo tee /etc/apt/sources.list.d/caddy-stable.list
sudo chmod o+r /usr/share/keyrings/caddy-stable-archive-keyring.gpg /etc/apt/sources.list.d/caddy-stable.list
sudo apt-get update && sudo apt-get install -y caddy
sudo systemctl disable --now caddy   # start again in step 6, after DNS points at the EC2 instance
```

### 5. Install `deploy/caddy/Caddyfile` at `/etc/caddy/Caddyfile`

```bash
scp deploy/caddy/Caddyfile anubis-prod:/tmp/Caddyfile
ssh anubis-prod 'sudo install -m 644 /tmp/Caddyfile /etc/caddy/Caddyfile && rm /tmp/Caddyfile'
```

`deploy/caddy/Caddyfile` serves only `api.neuralnexus.site`: a `checkout-api.neuralnexus.site` block would make Caddy request a certificate for a hostname that still points at the tunnel. Check the file with `sudo caddy validate --config /etc/caddy/Caddyfile`. Caddy sets no read or response timeout by default, so a slow upload and a long stream are not cut off.

### 6. Switch DNS, then start Caddy

In the Cloudflare dashboard, **DNS → Records** of `neuralnexus.site`:

1. Delete the `CNAME api` record that points to `980ecf10-3835-4226-a164-dc22d13b2dc9.cfargotunnel.com`.
2. Add `A api <Elastic IP>`, **Proxy status: DNS only** (grey cloud), TTL Auto. The orange cloud (Proxied) brings back the 100 MB cap and also blocks the Let's Encrypt HTTP challenge.
Leave the `checkout-api` record (the tunnel CNAME, Proxied) untouched.

Then, on the EC2 instance:

```bash
dig +short api.neuralnexus.site            # must print the Elastic IP, not 104.x / 172.x Cloudflare addresses
sudo systemctl enable --now caddy
journalctl -u caddy -f                     # wait for "certificate obtained successfully" for api.neuralnexus.site
```

Requests fail from the DNS change until Caddy holds the certificates, usually under a minute.

Install the systemd drop-in `deploy/caddy/caddy-restart.conf`, so Caddy also comes back after a crash. `systemctl enable` already makes Caddy start at every boot, but the package unit sets no `Restart=`:

```bash
scp deploy/caddy/caddy-restart.conf anubis-prod:/tmp/restart.conf
ssh anubis-prod 'sudo install -d /etc/systemd/system/caddy.service.d \
    && sudo install -m 644 /tmp/restart.conf /etc/systemd/system/caddy.service.d/restart.conf \
    && sudo systemctl daemon-reload && systemctl show caddy -p UnitFileState -p Restart'
# UnitFileState=enabled  Restart=on-failure
```

After a stop and start of the EC2 instance, Docker restarts the containers (`restart: unless-stopped`), and Caddy and `cloudflared` start as systemd units. Caddy answers 502 until the production API finishes starting, about 50 seconds.

### 7. Check from outside

```bash
curl -sI https://api.neuralnexus.site/ok | grep -iE '^(HTTP|server|cf-ray|via)'
```

The answer must be `HTTP/2 200` with no `cf-ray` header and no `server: cloudflare` header. Then upload a file larger than 100 MB in the Voice section: the API log shows `POST /update_avatar_identity_with_media 202`.

### 8. Leave the tunnel running

`cloudflared` keeps serving `checkout-api.neuralnexus.site`. The `api.neuralnexus.site` rule in `/etc/cloudflared/config.yml` (and in `deploy/cloudflared/config.yml`) can stay: Cloudflare sends a request into the tunnel only for a hostname whose DNS record points at the tunnel, so the rule is unused once the `api` record is an A record. Keeping the rule makes the rollback a DNS change only. Check: `curl -sI https://checkout-api.neuralnexus.site/ | grep -i cf-ray` still prints a `cf-ray` header.

### 9. Optional: publish the API and Postgres on loopback only

A second guard against a security group opened by mistake. Add to `docker-compose-ec2.yml` (the `!override` tag needs Docker Compose 2.24 or later; the EC2 instance runs v5.8.1):

```yaml
services:
    postgres:
        ports: !override
            - "127.0.0.1:5432:5432"

    langgraph-api-prod:
        ports: !override
            - "127.0.0.1:8124:8000"
```

Do not bind the portal (8200) to loopback: the production API reaches the portal at `PORTAL_USAGE_EVENT_URL=http://host.docker.internal:8200/...`, and `host.docker.internal` is the Docker bridge address of the EC2 instance, not `127.0.0.1`. The portal reaches the API through `NN_API_BASE_URL=https://api.neuralnexus.site`, so the portal goes through Caddy and is not affected. Change the compose file through the release flow in `CLAUDE.md`; the deploy recreates the containers.

### 10. Update the repository

- `DEPLOY.md` section 4: "Public traffic arrives through the Cloudflare tunnel" and "The security group has one inbound rule" no longer hold. Point to this guide.
- `deploy/caddy/Caddyfile` is the version-controlled copy of `/etc/caddy/Caddyfile`. Have `deploy/ec2_bootstrap.sh` install Caddy and `deploy/caddy/Caddyfile` for a rebuilt EC2 instance.

## Rollback to the tunnel

1. `ssh anubis-prod 'sudo systemctl disable --now caddy'`. `cloudflared` is already running for `checkout-api.neuralnexus.site` and still holds the `api.neuralnexus.site` rule.
2. In Cloudflare DNS, delete the `A api` record and add `CNAME api 980ecf10-3835-4226-a164-dc22d13b2dc9.cfargotunnel.com`, **Proxied**. On a machine holding `~/.cloudflared/cert.pem`, `cloudflared tunnel route dns 980ecf10-3835-4226-a164-dc22d13b2dc9 api.neuralnexus.site` creates the same record.
3. Optionally close ports 80 and 443 (`aws ec2 revoke-security-group-ingress` with the same arguments as step 3) and release the Elastic IP.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `curl` still shows `cf-ray` | The DNS record is Proxied (orange cloud), or the old DNS answer is cached. Check with `dig +short api.neuralnexus.site @1.1.1.1`. |
| Caddy log: `challenge failed` / `timeout during connect` | Port 80 is closed in the security group, or DNS does not yet point at the Elastic IP. |
| 413 on upload | The upload is larger than `max_size` in the Caddyfile. |
| Upload accepted, then the API restarts | The EC2 instance ran out of memory (`dmesg | grep -i oom`). Lower `max_size` or resize the instance. |
| Chat replies arrive all at once instead of streaming | `flush_interval -1` is missing from the `reverse_proxy` block. |
| `ssh anubis-prod` hangs after step 2 | `HostName` in `~/.ssh/config` still names the old public address. |
