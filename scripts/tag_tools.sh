#!/usr/bin/env bash
set -euo pipefail

# -----------------------------------------------------------------------------
# Editable defaults (change these as needed)
# -----------------------------------------------------------------------------
BASE_DIR="data/get_tools"
SCHEMA_PATH="data/get_tools/_meta/label_schema.json"
GUIDELINE_PATH="data/get_tools/_meta/labeling_guideline.md"

INPUT_FILENAME="decoupled_tools.jsonl"
OUTPUT_FILENAME="labeled_tools.jsonl"
REVIEW_SAMPLE_FILENAME="label_review_sample.jsonl"
REVIEW_SAMPLE_SIZE="100"
REVIEW_SAMPLE_SEED="42"

MODEL="${TAG_TOOLS_MODEL:-gpt-4.1-mini}"
API_KEY_ENV="OPENAI_API_KEY"
API_BASE_URL="${OPENAI_BASE_URL:-https://api.openai.com/v1}"

TEMPERATURE="0.0"
MAX_TOKENS="1500"
TIMEOUT_SECONDS="120"
RETRIES="3"
RETRY_SLEEP_SECONDS="1.5"

# Set to "1" to overwrite existing output files.
OVERWRITE="0"

# Set to "1" for setup check only (no LLM calls).
DRY_RUN="0"

# Set to >0 to process only first N tools per source.
LIMIT="0"

# Optional sources. Keep empty to auto-discover all.
# Example: SOURCES=("toolace" "nemotron")
SOURCES=()

# -----------------------------------------------------------------------------
# Script
# -----------------------------------------------------------------------------
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CMD=(
  python -m tracegen.tool_labeling.tag_tools
  --base-dir "$BASE_DIR"
  --schema-path "$SCHEMA_PATH"
  --guideline-path "$GUIDELINE_PATH"
  --input-filename "$INPUT_FILENAME"
  --output-filename "$OUTPUT_FILENAME"
  --review-sample-filename "$REVIEW_SAMPLE_FILENAME"
  --review-sample-size "$REVIEW_SAMPLE_SIZE"
  --review-sample-seed "$REVIEW_SAMPLE_SEED"
  --model "$MODEL"
  --api-key-env "$API_KEY_ENV"
  --api-base-url "$API_BASE_URL"
  --temperature "$TEMPERATURE"
  --max-tokens "$MAX_TOKENS"
  --timeout-seconds "$TIMEOUT_SECONDS"
  --retries "$RETRIES"
  --retry-sleep-seconds "$RETRY_SLEEP_SECONDS"
  --limit "$LIMIT"
)

if [[ "$OVERWRITE" == "1" ]]; then
  CMD+=(--overwrite)
fi

if [[ "$DRY_RUN" == "1" ]]; then
  CMD+=(--dry-run)
fi

for src in "${SOURCES[@]}"; do
  CMD+=(--source "$src")
done

# Allow ad-hoc overrides from CLI, e.g.:
#   bash scripts/tag_tools.sh --dry-run --source toolace --limit 20
CMD+=("$@")

printf 'Running command:\n%s\n' "${CMD[*]}"
"${CMD[@]}"
