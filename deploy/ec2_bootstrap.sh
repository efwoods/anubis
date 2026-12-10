#!/usr/bin/env bash
# First-boot preparation of the production EC2 instance (Ubuntu 24.04, x86_64).
# deploy/aws_setup.sh passes a short user-data script that clones the anubis
# repository and runs ec2_bootstrap.sh as root. Output goes to
# /var/log/anubis-bootstrap.log.
#
# ec2_bootstrap.sh is safe to run again: every step checks for existing state
# before changing anything.
#
# ec2_bootstrap.sh installs software and clones the two repositories.
# ec2_bootstrap.sh does NOT start production: the two .env files, the database
# dump and the Cloudflare tunnel credentials arrive later by scp (DEPLOY.md,
# "Cutover").
set -euo pipefail

anubis_directory=/opt/anubis
portal_directory=/opt/anubis-customer-portal
swap_file=/swapfile
swap_size=4G
cloudflare_tunnel_identifier=980ecf10-3835-4226-a164-dc22d13b2dc9

if [ "$(id -u)" -ne 0 ]; then
    echo "ec2_bootstrap.sh must run as root." >&2
    exit 1
fi

export DEBIAN_FRONTEND=noninteractive

# A t3.medium has 4 GiB of memory. The production stack idles near 3.2 GiB and
# the image build runs beside the serving production container, so the swap
# file keeps the kernel from killing the production API during a build.
if ! swapon --show | grep -q "$swap_file"; then
    fallocate -l "$swap_size" "$swap_file"
    chmod 600 "$swap_file"
    mkswap "$swap_file"
    swapon "$swap_file"
fi
if ! grep -q "^$swap_file " /etc/fstab; then
    echo "$swap_file none swap sw 0 0" >> /etc/fstab
fi

apt-get update
apt-get install -y git curl ca-certificates

# An EC2 instance prepared by hand may already carry Docker from the Docker
# package repository (docker-ce, docker-compose-plugin, docker-buildx-plugin).
# The Ubuntu Docker packages own the same files as the Docker repository
# packages, so installing the Ubuntu Docker packages beside the Docker
# repository packages fails and removes the running Docker engine. The Ubuntu
# Docker packages are installed only when a Docker command is missing.
if ! command -v docker >/dev/null 2>&1 ||
    ! docker compose version >/dev/null 2>&1 ||
    ! docker buildx version >/dev/null 2>&1; then
    apt-get install -y docker.io docker-compose-v2 docker-buildx
fi

# Docker keeps container logs forever by default; cap the container logs so the
# production API log cannot fill the EC2 disk.
if [ ! -f /etc/docker/daemon.json ]; then
    cat > /etc/docker/daemon.json <<'DOCKER_DAEMON_CONFIGURATION'
{
    "log-driver": "json-file",
    "log-opts": { "max-size": "50m", "max-file": "5" }
}
DOCKER_DAEMON_CONFIGURATION
    systemctl restart docker
fi
systemctl enable --now docker
usermod -aG docker ubuntu

# Both repositories are public, so the clones need no credentials.
if [ ! -d "$anubis_directory/.git" ]; then
    git clone https://github.com/efwoods/anubis.git "$anubis_directory"
fi
if [ ! -d "$portal_directory/.git" ]; then
    git clone https://github.com/efwoods/anubis-customer-portal.git "$portal_directory"
fi

# scripts/deploy.sh pins HOME to /root, so the two cache directories mounted by
# docker-compose-prod.yml live under /root.
mkdir -p /root/.cache/huggingface /root/.cache/nltk_data

# Nightly Postgres dump to /var/backups/anubis.
install -m 644 "$anubis_directory/deploy/anubis-postgres-backup.service" /etc/systemd/system/
install -m 644 "$anubis_directory/deploy/anubis-postgres-backup.timer" /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now anubis-postgres-backup.timer

# cloudflared is installed and configured but NOT started. Two connectors on
# one tunnel split public traffic between the two machines, so cloudflared
# starts on the EC2 instance only at cutover, after cloudflared has stopped on
# the previous host.
if ! command -v cloudflared >/dev/null 2>&1; then
    curl -fsSL https://pkg.cloudflare.com/cloudflare-main.gpg \
        -o /usr/share/keyrings/cloudflare-main.gpg
    echo 'deb [signed-by=/usr/share/keyrings/cloudflare-main.gpg] https://pkg.cloudflare.com/cloudflared any main' \
        > /etc/apt/sources.list.d/cloudflared.list
    apt-get update
    apt-get install -y cloudflared
fi
mkdir -p /etc/cloudflared
chmod 700 /etc/cloudflared
install -m 644 "$anubis_directory/deploy/cloudflared/config.yml" /etc/cloudflared/config.yml
install -m 644 "$anubis_directory/deploy/cloudflared/cloudflared.service" /etc/systemd/system/cloudflared.service
systemctl daemon-reload

echo "Bootstrap finished."
echo "Still needed before the first deploy:"
echo "  $anubis_directory/.env"
echo "  $portal_directory/src/server/.env"
echo "  /etc/cloudflared/$cloudflare_tunnel_identifier.json"
