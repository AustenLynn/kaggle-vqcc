#!/bin/bash
# Twice-daily public-frontier check for the Kaggle VQCC competition. Remove after 2027-01-20.
[ "$(date +%Y%m%d)" -gt 20270120 ] && exit 0
cd /home/maik/QuantumAI || exit 1
mkdir -p data/frontier
exec flock -n data/frontier/track.lock bash -c 'echo "=== $(date -u +%FT%TZ)"; .venv/bin/python tools/track_frontier.py --top 8 --skip-dqi --submit' >> data/frontier/track.log 2>&1
