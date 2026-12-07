#!/usr/bin/env bash
# Production deploy for the Anubis API. deploy.sh runs ON the EC2 instance,
# started by .github/workflows/deploy-production.yml through AWS Systems Manager
# Run Command.
#
#   /opt/anubis/scripts/deploy.sh <commit hash>
#
# Every command lives inside main() so bash has parsed the whole of deploy.sh
# before `git checkout` replaces deploy.sh on disk.
set -euo pipefail

repository_directory=/opt/anubis
compose_file=docker-compose-prod.yml
production_service=langgraph-api-prod
health_wait_seconds=300

# Run Command executes as root while the clone may belong to another account;
# without safe.directory, git refuses to operate on the clone ("dubious
# ownership").
run_git() {
    git -c safe.directory="$repository_directory" "$@"
}

main() {
    local target_commit="$1"
    cd "$repository_directory"

    local previous_commit
    previous_commit=$(run_git rev-parse HEAD)
    run_git fetch origin main
    run_git checkout --force "$target_commit"

    # The base image carries the full dependency install, so rebuild the base
    # image only when a base image input changed or the base image is missing.
    if ! docker image inspect anubis-base:latest >/dev/null 2>&1 ||
        run_git diff --name-only "$previous_commit" "$target_commit" |
        grep -qE '^(Dockerfile\.anubis\.base|pyproject\.toml|uv\.lock)$'; then
        docker build -t anubis-base:latest -f Dockerfile.anubis.base .
    fi

    docker build -t evdev3/anubis-langgraph-api:latest .

    # `up -d` recreates only containers whose image or configuration changed,
    # and re-runs the idempotent stripe-provision one-shot against live Stripe.
    docker compose -f "$compose_file" up -d --remove-orphans

    # `up -d` returns before the production container is healthy, so wait for
    # the healthcheck and fail the deploy when the production container never
    # becomes healthy.
    local production_container health_status="unknown" waited_seconds=0
    production_container=$(docker compose -f "$compose_file" ps -q "$production_service")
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
