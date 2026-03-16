"""
Adapter for collecting and converting ToolACE tools into UnifiedTool.
"""

from __future__ import annotations

import json
import os
from json import JSONDecoder
from pathlib import Path
from typing import Any

from ..schema import UnifiedTool


_TOOLS_MARKER = "Here is a list of functions in JSON format that you can invoke:"
_JSON_SCHEMA_TYPES = {"string", "number", "integer", "boolean", "array", "object", "null"}


def collect_toolace_tools(
    dataset_root: str | os.PathLike[str],
    *,
    data_file: str = "data.json",
    max_rows: int | None = None,
) -> list[dict[str, Any]]:
    """Collect raw tool definitions from ToolACE data."""
    records: list[dict[str, Any]] = []
    root = Path(dataset_root)
    file_path = root / data_file

    with file_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, list):
        return records

    for idx, row in enumerate(payload):
        if max_rows is not None and idx >= max_rows:
            break
        if not isinstance(row, dict):
            continue

        tools = _parse_tools_from_system(row.get("system", ""))
        if not tools:
            continue

        for tool in tools:
            if not isinstance(tool, dict):
                continue
            if not isinstance(tool.get("name"), str):
                continue
            records.append(
                {
                    "source_file": data_file,
                    "row_index": idx,
                    "tool": tool,
                }
            )

    return records


def convert_toolace_tools_to_unified(
    toolace_tools: list[dict[str, Any]],
    *,
    dataset: str = "toolace",
    url: str | None = None,
    deduplicate: bool = True,
) -> list[UnifiedTool]:
    """Convert collected ToolACE tools to UnifiedTool objects."""
    unified_tools: list[UnifiedTool] = []
    seen_signatures: set[str] = set()

    for record in toolace_tools:
        tool = record.get("tool")
        if not isinstance(tool, dict):
            continue

        name = tool.get("name")
        if not isinstance(name, str) or not name:
            continue

        description = tool.get("description", "")
        if not isinstance(description, str):
            description = ""

        parameters = _normalize_toolace_parameters(tool.get("parameters"))

        signature = f"{name}::{json.dumps(parameters, ensure_ascii=False, sort_keys=True)}"
        if deduplicate and signature in seen_signatures:
            continue
        seen_signatures.add(signature)

        normalized_tool = {
            "name": name,
            "description": description,
            "parameters": parameters,
        }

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
            "source_file": record.get("source_file"),
            "row_index": record.get("row_index"),
            "tool": normalized_tool,
        }
        unified_tools.append(unified)

    return unified_tools


def _parse_tools_from_system(system_prompt: Any) -> list[dict[str, Any]]:
    if not isinstance(system_prompt, str):
        return []

    marker_idx = system_prompt.find(_TOOLS_MARKER)
    if marker_idx < 0:
        return []

    tail = system_prompt[marker_idx + len(_TOOLS_MARKER) :].lstrip()
    list_start = tail.find("[")
    if list_start < 0:
        return []

    decoder = JSONDecoder()
    try:
        tools, _ = decoder.raw_decode(tail[list_start:])
    except json.JSONDecodeError:
        return []

    if not isinstance(tools, list):
        return []
    return [tool for tool in tools if isinstance(tool, dict)]


def _normalize_toolace_parameters(parameters: Any) -> dict[str, Any]:
    if not isinstance(parameters, dict):
        return {"type": "object", "properties": {}, "required": []}

    normalized = _normalize_schema_node(parameters)
    if not isinstance(normalized, dict):
        return {"type": "object", "properties": {}, "required": []}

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


def _normalize_schema_node(node: Any) -> Any:
    if isinstance(node, list):
        return [_normalize_schema_node(item) for item in node]
    if not isinstance(node, dict):
        return node

    normalized: dict[str, Any] = {}
    for key, value in node.items():
        normalized[key] = _normalize_schema_node(value)

    node_type = normalized.get("type")
    if isinstance(node_type, str):
        normalized["type"] = _map_type(node_type)

    return normalized


def _map_type(type_name: str) -> str:
    t = type_name.strip().lower()
    if t == "dict":
        return "object"
    if t in {"float", "double"}:
        return "number"
    if t in {"int"}:
        return "integer"
    if t in {"list", "tuple", "set"}:
        return "array"
    if t in _JSON_SCHEMA_TYPES:
        return t
    return "string"

