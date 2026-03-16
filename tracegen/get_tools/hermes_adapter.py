"""
Adapter for collecting and converting Hermes function-calling tools into UnifiedTool.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any, Iterable

from ..schema import UnifiedTool


_DEFAULT_FILES = (
    "func-calling.json",
    "func-calling-singleturn.json",
    "glaive-function-calling-5k.json",
)


def collect_hermes_tools(
    dataset_root: str | os.PathLike[str],
    *,
    data_files: Iterable[str] = _DEFAULT_FILES,
    max_rows_per_file: int | None = None,
) -> list[dict[str, Any]]:
    """Collect raw tool definitions from Hermes function-calling datasets."""
    records: list[dict[str, Any]] = []
    root = Path(dataset_root)

    for filename in data_files:
        file_path = root / filename
        if not file_path.exists():
            continue

        with file_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        if not isinstance(payload, list):
            continue

        for idx, row in enumerate(payload):
            if max_rows_per_file is not None and idx >= max_rows_per_file:
                break
            if not isinstance(row, dict):
                continue

            tools = _parse_tools_field(row.get("tools"))
            if not tools:
                continue

            for tool in tools:
                if not isinstance(tool, dict):
                    continue
                records.append(
                    {
                        "source_file": filename,
                        "row_index": idx,
                        "id": row.get("id"),
                        "category": row.get("category"),
                        "subcategory": row.get("subcategory"),
                        "task": row.get("task"),
                        "tool": tool,
                    }
                )

    return records


def convert_hermes_tools_to_unified(
    hermes_tools: list[dict[str, Any]],
    *,
    dataset: str = "hermes-function-calling-v1",
    url: str | None = None,
    deduplicate: bool = True,
) -> list[UnifiedTool]:
    """Convert collected Hermes tools to UnifiedTool objects."""
    unified_tools: list[UnifiedTool] = []
    seen_signatures: set[str] = set()

    for record in hermes_tools:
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
                "others": [
                    value
                    for value in [
             
                        str(record.get("category", "")).strip(),
                        str(record.get("subcategory", "")).strip(),
                    ]
                    if value
                ],
            },
        )
        unified.raw_definition = {
            "source_file": record.get("source_file"),
            "row_index": record.get("row_index"),
            "id": record.get("id"),
            "category": record.get("category"),
            "subcategory": record.get("subcategory"),
            "task": record.get("task"),
            "tool": normalized_tool,
        }
        unified_tools.append(unified)

    return unified_tools


def _parse_tools_field(tools_value: Any) -> list[dict[str, Any]]:
    if isinstance(tools_value, list):
        return [t for t in tools_value if isinstance(t, dict)]

    if isinstance(tools_value, str):
        text = tools_value.strip()
        if not text:
            return []

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            try:
                parsed = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return []

        if isinstance(parsed, list):
            return [t for t in parsed if isinstance(t, dict)]
        return []

    return []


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

