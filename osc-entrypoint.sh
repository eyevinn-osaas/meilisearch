#!/bin/sh
set -e

# Upgrade existing on-disk DBs in place when the engine version is bumped
export MEILI_UPGRADE_DB="${MEILI_UPGRADE_DB:-true}"

mkdir -p /data/meili_data

exec /bin/meilisearch --http-addr 0.0.0.0:${PORT:-7700} --db-path /data/meili_data --no-analytics --env production
