"""
Adapter for collecting and converting Nemotron-Agentic-v1 tools into UnifiedTool.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable

from ..schema import UnifiedTool


_DEFAULT_SPLITS = ("tool_calling", "interactive_agent")


def collect_nemotron_tools(
    dataset_root: str | os.PathLike[str],
    *,
    splits: Iterable[str] = _DEFAULT_SPLITS,
    max_rows_per_split: int | None = None,
) -> list[dict[str, Any]]:
    """Collect raw tool definitions from Nemotron-Agentic-v1 JSONL files.

    Args:
        dataset_root: Root path of the Nemotron-Agentic-v1 dataset.
        splits: Data splits to read from ``data/{split}.jsonl``.
        max_rows_per_split: Optional cap for how many rows to read per split.

    Returns:
        Flat tool records with split-level metadata and original tool object.
    """
    records: list[dict[str, Any]] = []
    root = Path(dataset_root)

    for split in splits:
        split_file = root / "data" / f"{split}.jsonl"
        if not split_file.exists():
            continue

        with split_file.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if max_rows_per_split is not None and line_number > max_rows_per_split:
                    break

                line = line.strip()
                if not line:
                    continue

                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue

                tools = row.get("tools", [])
                if not isinstance(tools, list):
                    continue

                for tool in tools:
                    if not isinstance(tool, dict):
                        continue
                    records.append(
                        {
                            "split": split,
                            "source_file": str(split_file.relative_to(root)),
                            "line_number": line_number,
                            "uuid": row.get("uuid"),
                            "used_in": row.get("used_in"),
                            "tool": tool,
                        }
                    )

    return records


def convert_nemotron_tools_to_unified(
    nemotron_tools: list[dict[str, Any]],
    *,
    dataset: str = "nemotron-agentic-v1",
    url: str | None = None,
    deduplicate: bool = True,
) -> list[UnifiedTool]:
    """Convert collected Nemotron tool records to UnifiedTool objects."""
    unified_tools: list[UnifiedTool] = []
    seen_signatures: set[str] = set()

    for record in nemotron_tools:
        tool = record.get("tool")
        if not isinstance(tool, dict):
            continue

        function_def = tool.get("function") if tool.get("type") == "function" else tool
        if not isinstance(function_def, dict):
            continue

        name = function_def.get("name")
        if not isinstance(name, str) or not name:
            continue

        parameters = _ensure_object_schema(function_def.get("parameters"))

        signature = f"{name}::{json.dumps(parameters, ensure_ascii=False, sort_keys=True)}"
        if deduplicate and signature in seen_signatures:
            continue
        seen_signatures.add(signature)

        normalized_tool = dict(tool)
        if normalized_tool.get("type") == "function":
            normalized_function = dict(function_def)
            normalized_function["parameters"] = parameters
            normalized_tool["function"] = normalized_function
        else:
            normalized_tool["parameters"] = parameters

        unified = UnifiedTool.from_openai(
            normalized_tool,
            dataset=dataset,
            url=url,
            tags={
                "domain": "",
                "subdomain": "",
                "others": [],
            },
        )
        unified.raw_definition = {
            "split": record.get("split"),
            "source_file": record.get("source_file"),
            "line_number": record.get("line_number"),
            "uuid": record.get("uuid"),
            "used_in": record.get("used_in"),
            "tool": normalized_tool,
        }
        unified_tools.append(unified)

    return unified_tools


def _ensure_object_schema(parameters: Any) -> dict[str, Any]:
    """Ensure top-level tool parameters is a valid object schema."""
    if not isinstance(parameters, dict):
        return {"type": "object", "properties": {}, "required": []}

    normalized = dict(parameters)
    normalized.setdefault("type", "object")
    normalized.setdefault("properties", {})
    normalized.setdefault("required", [])

    if normalized.get("type") != "object":
        normalized["type"] = "object"
    if not isinstance(normalized.get("properties"), dict):
        normalized["properties"] = {}
    if not isinstance(normalized.get("required"), list):
        normalized["required"] = []

    return normalized

