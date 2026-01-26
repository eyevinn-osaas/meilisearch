#!/bin/sh
set -e

exec /bin/meilisearch --http-addr 0.0.0.0:${PORT:-7700} --db-path /data --no-analytics --env production --experimental-dumpless-upgrade
