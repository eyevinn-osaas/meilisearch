#!/bin/sh
set -e

mkdir -p /data/meili_data

exec /bin/meilisearch --http-addr 0.0.0.0:${PORT:-7700} --db-path /data/meili_data --no-analytics --env production
