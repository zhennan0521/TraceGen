"""
Adapter for collecting and converting BFCL tools into UnifiedTool.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ..schema import UnifiedTool


_BFCL_DATA_REL_PATH = os.path.join("berkeley-function-call-leaderboard", "bfcl_eval", "data")
_JSON_SCHEMA_TYPES = {"string", "number", "integer", "boolean", "array", "object", "null"}


def collect_bfcl_tools(gorilla_root: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Collect raw tool definitions from BFCL data files.

    Notes:
    - BFCL tool datasets are stored as line-delimited JSON records in files
      named like ``BFCL_v4_*.json``.
    - Each record may contain a ``function`` list with one or more tools.
    """
    data_dir = Path(gorilla_root) / _BFCL_DATA_REL_PATH
    records: list[dict[str, Any]] = []

    for file_path in sorted(data_dir.glob("BFCL_v4_*.json")):
        subdomain = file_path.stem.removeprefix("BFCL_v4_")
        relative_path = str(file_path.relative_to(gorilla_root))
        rows = _load_bfcl_rows(file_path)
        for row in rows:
            if not isinstance(row, dict):
                continue
            functions = row.get("function", [])
            if not isinstance(functions, list):
                continue

            for tool in functions:
                if not isinstance(tool, dict):
                    continue
                if not isinstance(tool.get("name"), str):
                    continue

                records.append(
                    {
                        "source_file": relative_path,
                        "line_number": row.get("__line_number__"),
                        "task_id": row.get("id"),
                        "subdomain": subdomain,
                        "tool": tool,
                    }
                )

    return records


def convert_bfcl_tools_to_unified(
    bfcl_tools: list[dict[str, Any]],
    *,
    dataset: str = "bfcl",
    url: str | None = None,
    deduplicate: bool = True,
) -> list[UnifiedTool]:
    """Convert collected BFCL tools to UnifiedTool objects."""
    unified_tools: list[UnifiedTool] = []
    seen_signatures: set[str] = set()

    for record in bfcl_tools:
        tool = record.get("tool")
        if not isinstance(tool, dict):
            continue

        name = tool.get("name")
        if not isinstance(name, str) or not name:
            continue

        parameters = _normalize_bfcl_parameters(tool.get("parameters", {}))
        description = tool.get("description", "")
        if not isinstance(description, str):
            description = ""

        signature = f"{name}::{json.dumps(parameters, ensure_ascii=False, sort_keys=True)}"
        if deduplicate and signature in seen_signatures:
            continue
        seen_signatures.add(signature)

        converted = UnifiedTool.from_openai(
            {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
            dataset=dataset,
            url=url,
            tags={
                "domain": "",
                "subdomain": "",
                "others": [
                    value
                    for value in [str(record.get("subdomain", "")).strip()]
                    if value
                ],
            },
        )
        converted.raw_definition = {
            "source_file": record.get("source_file"),
            "line_number": record.get("line_number"),
            "task_id": record.get("task_id"),
            "subdomain": record.get("subdomain"),
            "tool": tool,
        }
        unified_tools.append(converted)

    return unified_tools


def _normalize_bfcl_parameters(parameters: Any) -> dict[str, Any]:
    """Normalize BFCL parameter schema into JSON-Schema-like object format."""
    if not isinstance(parameters, dict):
        return {"type": "object", "properties": {}, "required": []}

    normalized = _normalize_schema_node(parameters)
    if not isinstance(normalized, dict):
        return {"type": "object", "properties": {}, "required": []}

    normalized_type = str(normalized.get("type", "")).lower()
    if normalized_type != "object":
        normalized["type"] = "object"

    normalized.setdefault("properties", {})
    normalized.setdefault("required", [])

    if not isinstance(normalized["properties"], dict):
        normalized["properties"] = {}
    if not isinstance(normalized["required"], list):
        normalized["required"] = []

    return normalized


def _load_bfcl_rows(file_path: Path) -> list[dict[str, Any]]:
    """Load BFCL records from a file supporting both jsonl and standard json."""
    rows: list[dict[str, Any]] = []

    # Prefer jsonl parsing (most BFCL files)
    jsonl_ok = True
    with file_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError:
                jsonl_ok = False
                break

            if isinstance(row, dict):
                row["__line_number__"] = line_number
                rows.append(row)

    if jsonl_ok:
        return rows

    # Fallback: full JSON file (dict or list)
    with file_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        return [payload]
    return []


def _normalize_schema_node(node: Any) -> Any:
    """Recursively normalize BFCL schema node types to JSON Schema types."""
    if isinstance(node, list):
        return [_normalize_schema_node(item) for item in node]

    if not isinstance(node, dict):
        return node

    normalized: dict[str, Any] = {}
    for key, value in node.items():
        normalized[key] = _normalize_schema_node(value)

    node_type = normalized.get("type")
    if isinstance(node_type, str):
        normalized["type"] = _map_bfcl_type_to_json_type(node_type)

    return normalized


def _map_bfcl_type_to_json_type(type_name: str) -> str:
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

