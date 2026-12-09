#!/usr/bin/env bash
# Nightly dump of the production Postgres database on the EC2 instance, run by
# deploy/anubis-postgres-backup.timer.
#
#   sudo /opt/anubis/scripts/backup_postgres.sh
#
# The dump files stay on the EC2 disk beside the database. A dump file protects
# against a bad migration or an accidental deletion; a dump file does NOT
# protect against losing the EC2 instance or the EC2 volume.
#
# Restore a dump file with:
#   docker exec -i postgres16 sh -c \
#       'pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" --clean --if-exists' \
#       < /var/backups/anubis/<dump file>
set -euo pipefail

postgres_container=postgres16
backup_directory=/var/backups/anubis
retention_days=7

mkdir -p "$backup_directory"
chmod 700 "$backup_directory"

dump_file="$backup_directory/postgres-$(date -u +%Y%m%dT%H%M%SZ).dump"
partial_dump_file="$dump_file.partial"

# pg_dump reads the account name and the database name from the environment of
# the Postgres container, so backup_postgres.sh never parses .env. The dump is
# written under a .partial name and renamed only after pg_dump succeeds, so an
# interrupted dump never looks like a complete dump file.
docker exec "$postgres_container" sh -c \
    'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" --format=custom' \
    > "$partial_dump_file"
mv "$partial_dump_file" "$dump_file"

find "$backup_directory" -name 'postgres-*.dump' -mtime +"$retention_days" -delete
find "$backup_directory" -name 'postgres-*.dump.partial' -mtime +1 -delete

echo "Wrote $dump_file ($(du -h "$dump_file" | cut -f1))"
