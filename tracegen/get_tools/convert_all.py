import argparse
import json
import os
from pathlib import Path

from tracegen.get_tools.bfcl_adapter import collect_bfcl_tools, convert_bfcl_tools_to_unified
from tracegen.get_tools.nemotron_adapter import collect_nemotron_tools, convert_nemotron_tools_to_unified
from tracegen.get_tools.agentskiller_adapter import collect_agentskiller_tools, convert_agentskiller_tools_to_unified
from tracegen.get_tools.hermes_adapter import collect_hermes_tools, convert_hermes_tools_to_unified
from tracegen.get_tools.toolace_adapter import collect_toolace_tools, convert_toolace_tools_to_unified
from tracegen.get_tools.toucan_adapter import collect_toucan_tools, convert_toucan_tools_to_unified
from tracegen.get_tools.tau2_adapter import collect_tau2_tools, convert_tau2_tools_to_unified

def main():
    parser = argparse.ArgumentParser(description="Convert various tool datasets to UnifiedTool format.")
    parser.add_argument("--source", type=str, required=True, choices=["bfcl", "nemotron", "agentskiller", "hermes", "toolace", "toucan", "tau2"], help="Source dataset name")
    parser.add_argument("--input_path", type=str, required=True, help="Path to the input dataset")
    parser.add_argument("--output_path", type=str, required=True, help="Path to the output jsonl file")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    unified_tools = []

    if args.source == "bfcl":
        raw_tools = collect_bfcl_tools(args.input_path)
        unified_tools = convert_bfcl_tools_to_unified(raw_tools)
    elif args.source == "nemotron":
        raw_tools = collect_nemotron_tools(args.input_path)
        unified_tools = convert_nemotron_tools_to_unified(raw_tools)
    elif args.source == "agentskiller":
        raw_tools = collect_agentskiller_tools(args.input_path)
        unified_tools = convert_agentskiller_tools_to_unified(raw_tools)
    elif args.source == "hermes":
        raw_tools = collect_hermes_tools(args.input_path)
        unified_tools = convert_hermes_tools_to_unified(raw_tools)
    elif args.source == "toolace":
        raw_tools = collect_toolace_tools(args.input_path)
        unified_tools = convert_toolace_tools_to_unified(raw_tools)
    elif args.source == "toucan":
        raw_tools = collect_toucan_tools(args.input_path)
        unified_tools = convert_toucan_tools_to_unified(raw_tools)
    elif args.source == "tau2":
        raw_tools = collect_tau2_tools(args.input_path)
        unified_tools = convert_tau2_tools_to_unified(raw_tools)

    with open(args.output_path, "w", encoding="utf-8") as f:
        for tool in unified_tools:
            f.write(tool.to_jsonl_row() + "\n")

    print(f"Successfully converted {len(unified_tools)} tools from {args.source} to {args.output_path}")

if __name__ == "__main__":
    main()
