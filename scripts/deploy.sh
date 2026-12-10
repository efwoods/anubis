#!/usr/bin/env bash
# Production deploy for the Anubis API. deploy.sh runs ON the EC2 instance,
# started by .github/workflows/deploy-production.yml through AWS Systems Manager
# Run Command.
#
#   sudo /opt/anubis/scripts/deploy.sh <commit hash>
#
# Every command lives inside main() so bash has parsed the whole of deploy.sh
# before `git checkout` replaces deploy.sh on disk.
set -euo pipefail

repository_directory=/opt/anubis
production_service=langgraph-api-prod
health_wait_seconds=300
upload_wait_seconds=600

# Run Command executes as root with HOME unset. docker-compose-prod.yml mounts
# ~/.cache/huggingface and ~/.cache/nltk_data, so HOME is pinned to /root: every
# deploy, whether started by Run Command or by hand through sudo, then mounts the
# same two cache directories.
export HOME=/root

# docker-compose-postgres.yml adds the Postgres service and
# docker-compose-ec2.yml makes the production API depend on the Postgres
# service; see the header of docker-compose-ec2.yml.
run_compose() {
    docker compose \
        -f docker-compose-prod.yml \
        -f docker-compose-postgres.yml \
        -f docker-compose-ec2.yml \
        "$@"
}

# Run Command executes as root while the clone may belong to another account;
# without safe.directory, git refuses to operate on the clone ("dubious
# ownership").
run_git() {
    git -c safe.directory="$repository_directory" "$@"
}

# Media jobs live in an in-memory registry, so recreating the production
# container ends a running upload batch. An accepted upload request logs
# `POST /update_avatar_identity_with_media 202`, and a finished upload batch
# logs `Upload batch <id> billed ...` or `Upload batch <id> consumed no vendor
# tokens`. More accepted requests than finished batches means an upload batch is
# still running.
upload_batch_is_running() {
    local production_container="$1"
    local accepted_upload_count finished_upload_count
    accepted_upload_count=$(docker logs "$production_container" 2>&1 |
        grep -c 'POST /update_avatar_identity_with_media 202' || true)
    finished_upload_count=$(docker logs "$production_container" 2>&1 |
        grep -cE 'Upload batch [^ ]+ (billed|consumed no vendor tokens)' || true)
    [ "$accepted_upload_count" -gt "$finished_upload_count" ]
}

wait_for_running_upload_batches() {
    local production_container
    production_container=$(run_compose ps -q "$production_service" 2>/dev/null || true)
    if [ -z "$production_container" ]; then
        return 0
    fi
    local waited_seconds=0
    while upload_batch_is_running "$production_container"; do
        if [ "$waited_seconds" -ge "$upload_wait_seconds" ]; then
            echo "An upload batch is still running after ${upload_wait_seconds}s; deploying anyway." >&2
            return 0
        fi
        echo "Waiting for a running upload batch to finish (${waited_seconds}s)"
        sleep 15
        waited_seconds=$((waited_seconds + 15))
    done
}

main() {
    local target_commit="$1"
    cd "$repository_directory"

    if [ ! -f .env ]; then
        echo "Missing $repository_directory/.env; copy the production .env to the EC2 instance first." >&2
        exit 1
    fi

    local previous_commit
    previous_commit=$(run_git rev-parse HEAD)
    run_git fetch origin main
    run_git checkout --force "$target_commit"

    # The base image carries the full dependency install, so rebuild the base
    # image only when a base image input changed or the base image is missing.
    if ! docker image inspect anubis-base:latest >/dev/null 2>&1 ||
        run_git diff --name-only "$previous_commit" "$target_commit" |
        grep -qE '^(Dockerfile\.anubis\.base|pyproject\.toml|uv\.lock|production-constraints\.txt)$'; then
        docker build -t anubis-base:latest -f Dockerfile.anubis.base .
    fi

    # Both builds finish while the previous production container is still
    # serving, so the API is offline only for the recreate below.
    docker build -t evdev3/anubis-langgraph-api:latest .

    wait_for_running_upload_batches

    # `up -d` recreates only containers whose image or configuration changed,
    # and re-runs the idempotent stripe-provision one-shot against live Stripe.
    run_compose up -d --remove-orphans

    # `up -d` returns before the production container is healthy, so wait for
    # the healthcheck and fail the deploy when the production container never
    # becomes healthy.
    local production_container health_status="unknown" waited_seconds=0
    production_container=$(run_compose ps -q "$production_service")
    while [ "$waited_seconds" -lt "$health_wait_seconds" ]; do
        health_status=$(docker inspect --format '{{.State.Health.Status}}' "$production_container")
        if [ "$health_status" = "healthy" ]; then
            break
        fi
        sleep 5
        waited_seconds=$((waited_seconds + 5))
    done
    if [ "$health_status" != "healthy" ]; then
        echo "Production container is '$health_status' after ${health_wait_seconds}s" >&2
        docker logs --tail 80 "$production_container" >&2
        exit 1
    fi

    # Each rebuild orphans the previous 14.6 GB image; reclaim the disk space.
    docker image prune -f
    echo "Deployed $target_commit"
}

main "$@"
