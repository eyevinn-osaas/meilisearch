#!/bin/sh
set -e

# Run database upgrade if existing database is detected
if [ -d "/data" ] && [ "$(ls -A /data 2>/dev/null)" ]; then
  echo "Existing database found, checking for upgrades..."
  /bin/meilitool upgrade --db-path /data || echo "Upgrade check completed (may have failed if db is fresh)"
fi

exec /bin/meilisearch --http-addr 0.0.0.0:${PORT:-7700} --db-path /data --no-analytics --env production
