"""
Adapter for collecting and converting AgentSkiller-11K tools into UnifiedTool.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any

from ..schema import UnifiedTool


_JSON_SCHEMA_TYPES = {"string", "number", "integer", "boolean", "array", "object", "null"}


def collect_agentskiller_tools(
    dataset_root: str | os.PathLike[str],
    *,
    data_file: str = "train.parquet",
    max_rows: int | None = None,
) -> list[dict[str, Any]]:
    """Collect raw tool definitions from AgentSkiller-11K parquet data."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("pyarrow is required to read AgentSkiller parquet files") from exc

    records: list[dict[str, Any]] = []
    root = Path(dataset_root)
    parquet_path = root / data_file

    parquet_file = pq.ParquetFile(parquet_path)
    columns = ["id", "data_source", "use_cot", "tools"]

    seen_rows = 0
    for batch in parquet_file.iter_batches(columns=columns, batch_size=1024):
        rows = batch.to_pylist()
        for row in rows:
            if max_rows is not None and seen_rows >= max_rows:
                break
            row_index = seen_rows
            seen_rows += 1

            tools = row.get("tools", [])
            if not isinstance(tools, list):
                continue

            for tool in tools:
                if not isinstance(tool, dict):
                    continue
                records.append(
                    {
                        "source_file": data_file,
                        "row_index": row_index,
                        "id": row.get("id"),
                        "data_source": row.get("data_source"),
                        "use_cot": row.get("use_cot"),
                        "tool": tool,
                    }
                )

        if max_rows is not None and seen_rows >= max_rows:
            break

    return records


def convert_agentskiller_tools_to_unified(
    agentskiller_tools: list[dict[str, Any]],
    *,
    dataset: str = "agentskiller-11k",
    url: str | None = None,
    deduplicate: bool = True,
) -> list[UnifiedTool]:
    """Convert collected AgentSkiller tools to UnifiedTool objects."""
    unified_tools: list[UnifiedTool] = []
    seen_signatures: set[str] = set()

    for record in agentskiller_tools:
        tool = record.get("tool")
        if not isinstance(tool, dict):
            continue

        function_def = tool.get("function") if tool.get("type") == "function" else tool
        if not isinstance(function_def, dict):
            continue

        name = function_def.get("name")
        if not isinstance(name, str) or not name:
            continue

        description = function_def.get("description", "")
        if not isinstance(description, str):
            description = ""

        parameters = _normalize_parameters(function_def.get("parameters"))
        signature = f"{name}::{json.dumps(parameters, ensure_ascii=False, sort_keys=True)}"
        if deduplicate and signature in seen_signatures:
            continue
        seen_signatures.add(signature)

        normalized_tool = dict(tool)
        if normalized_tool.get("type") == "function":
            normalized_function = dict(function_def)
            normalized_function["name"] = name
            normalized_function["description"] = description
            normalized_function["parameters"] = parameters
            normalized_tool["function"] = normalized_function
        else:
            normalized_tool["name"] = name
            normalized_tool["description"] = description
            normalized_tool["parameters"] = parameters

        others = _extract_classification_others(record)

        unified = UnifiedTool.from_openai(
            normalized_tool,
            dataset=dataset,
            url=url,
            tags={"domain": "", "subdomain": "", "others": others},
        )
        unified.raw_definition = {
            "source_file": record.get("source_file"),
            "row_index": record.get("row_index"),
            "id": record.get("id"),
            "data_source": record.get("data_source"),
            "use_cot": record.get("use_cot"),
            "tool": normalized_tool,
        }
        unified_tools.append(unified)

    return unified_tools


def _extract_classification_others(record: dict[str, Any]) -> list[str]:
    """Only include strong existing classification fields for clustering."""
    candidates = [
        str(record.get("data_source", "")).strip(),
        str(record.get("id", "")).strip(),
    ]
    # `use_cot` is usually None/boolean and not a strong domain signal.
    values = [v for v in candidates if v and v.lower() != "none"]
    return _deduplicate_preserve_order(values)


def _normalize_parameters(parameters: Any) -> dict[str, Any]:
    parsed = _maybe_parse_json_like(parameters)
    if not isinstance(parsed, dict):
        return {"type": "object", "properties": {}, "required": []}

    normalized = _normalize_schema_node(parsed)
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


def _maybe_parse_json_like(value: Any) -> Any:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return value

    text = value.strip()
    if not text:
        return {}

    # AgentSkiller sometimes stores schema as JSON string, or JSON-stringified JSON string.
    for _ in range(2):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            break
        if isinstance(parsed, str):
            text = parsed
            continue
        return parsed

    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return {}
    return parsed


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


def _deduplicate_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out

