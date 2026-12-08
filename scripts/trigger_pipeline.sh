#!/usr/bin/env bash
# Triggers the scheduled pipeline run on a deployed API: POST <BASE_URL>/pipeline/run (decision D3).
# Used by .github/workflows/daily-pipeline.yml; also works by hand against a local or deployed API.
#
#   PIPELINE_TOKEN=... bash scripts/trigger_pipeline.sh https://<api>.onrender.com [JSON_BODY]
#
#   1. GET /health until it answers: wakes a free Render instance (cold start ~1 min). Only GETs are retried.
#   2. One POST /pipeline/run, never retried (a retry after a timeout could start a second run). The call waits
#      for the run (seconds; ~15 s when it retrains) and prints its summary, or the error body with its request_id.
#
# Time budget (the workflow's `timeout-minutes` must stay above it): wake ≤ 5 × 50 s + 4 × 15 s ≈ 5 min,
# run ≤ 5 min.
#
# Exit code: 0 if the run succeeded, non-zero otherwise (curl 22 for an HTTP error), so a CI job goes red.
# The token is read from the environment and given to curl on stdin, never as an argument (visible in `ps`) or
# printed.
set -euo pipefail

BASE_URL="${1:?usage: trigger_pipeline.sh BASE_URL [JSON_BODY]}"
BASE_URL="${BASE_URL%/}"
BODY="${2:-"{}"}"
: "${PIPELINE_TOKEN:?PIPELINE_TOKEN must be set}"

echo "Waking ${BASE_URL} ..."
curl --silent --show-error --fail --max-time 50 --retry 4 --retry-delay 15 --retry-all-errors \
    --output /dev/null "${BASE_URL}/health"

echo "POST ${BASE_URL}/pipeline/run ${BODY}"
# `printf` is a shell builtin, so the token never appears in a process's arguments
printf 'Authorization: Bearer %s\n' "${PIPELINE_TOKEN}" | curl --silent --show-error --fail-with-body --max-time 300 \
    --request POST "${BASE_URL}/pipeline/run" \
    --header @- \
    --header "Content-Type: application/json" \
    --data "${BODY}"
echo
