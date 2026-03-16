#!/bin/bash

# Base directories
DATASETS_ROOT="/mnt/public_02/zhennanshen/datasets"
GORILLA_ROOT="/mnt/public_02/zhennanshen/gorilla"
TAU2_ROOT="/mnt/public_02/zhennanshen/tau2-bench"
OUTPUT_ROOT="data/get_tools"

# Ensure output directory exists
mkdir -p "$OUTPUT_ROOT"

# Function to run conversion
convert_source() {
    local source=$1
    local input_path=$2
    local output_file="$OUTPUT_ROOT/$source/tools.jsonl"
    
    echo "Converting $source from $input_path..."
    python -m tracegen.get_tools.convert_all \
        --source "$source" \
        --input_path "$input_path" \
        --output_path "$output_file"
}

# 1. BFCL (from gorilla repo)
convert_source "bfcl" "$GORILLA_ROOT"

# 2. Nemotron (Nemotron-Agentic-v1)
convert_source "nemotron" "$DATASETS_ROOT/Nemotron-Agentic-v1"

# 3. AgentSkiller (AgentSkiller-11K)
convert_source "agentskiller" "$DATASETS_ROOT/AgentSkiller-11K"

# 4. Hermes (hermes-function-calling-v1)
convert_source "hermes" "$DATASETS_ROOT/hermes-function-calling-v1"

# 5. ToolACE (ToolACE)
convert_source "toolace" "$DATASETS_ROOT/ToolACE"

# 6. Toucan (Toucan-1.5M)
convert_source "toucan" "$DATASETS_ROOT/Toucan-1.5M"

# 7. TAU2 (tau2-bench repo)
convert_source "tau2" "$TAU2_ROOT"

echo "All conversions completed. Data stored in $OUTPUT_ROOT"
