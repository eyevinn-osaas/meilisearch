#!/bin/sh
set -e

echo "=== /data contents ==="
ls -la /data 2>/dev/null || echo "/data does not exist"
echo "======================"

exec /bin/meilisearch --http-addr 0.0.0.0:${PORT:-7700} --db-path /data --no-analytics --env production
