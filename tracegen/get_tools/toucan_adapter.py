"""
Adapter for collecting and converting Toucan-1.5M tools into UnifiedTool.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable

from ..schema import UnifiedTool


_DEFAULT_CONFIGS = ("SFT", "Qwen3", "OSS", "Kimi-K2")


def collect_toucan_tools(
    dataset_root: str | os.PathLike[str],
    *,
    configs: Iterable[str] = _DEFAULT_CONFIGS,
    max_rows_per_config: int | None = None,
) -> list[dict[str, Any]]:
    """Collect raw tool definitions from Toucan parquet files."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("pyarrow is required to read Toucan parquet files") from exc

    records: list[dict[str, Any]] = []
    root = Path(dataset_root)

    for config in configs:
        config_dir = root / config
        if not config_dir.exists():
            continue

        needed_columns = ["uuid", "subset_name", "target_tools"]
        tools_column = "tools" if config == "SFT" else "available_tools"
        needed_columns.append(tools_column)
        if config != "SFT":
            needed_columns.append("metadata")

        seen_rows = 0
        for parquet_path in sorted(config_dir.glob("train-*.parquet")):
            parquet_file = pq.ParquetFile(parquet_path)
            for batch in parquet_file.iter_batches(columns=needed_columns, batch_size=1024):
                rows = batch.to_pylist()
                for row in rows:
                    if max_rows_per_config is not None and seen_rows >= max_rows_per_config:
                        break
                    seen_rows += 1

                    tools_raw = row.get(tools_column)
                    tools = _parse_tools_field(tools_raw)
                    if not tools:
                        continue

                    for tool in tools:
                        if not isinstance(tool, dict):
                            continue
                        records.append(
                            {
                                "config": config,
                                "source_file": str(parquet_path.relative_to(root)),
                                "uuid": row.get("uuid"),
                                "subset_name": row.get("subset_name"),
                                "target_tools": row.get("target_tools"),
                                "metadata": row.get("metadata"),
                                "tool": tool,
                            }
                        )

                if max_rows_per_config is not None and seen_rows >= max_rows_per_config:
                    break

            if max_rows_per_config is not None and seen_rows >= max_rows_per_config:
                break

    return records


def convert_toucan_tools_to_unified(
    toucan_tools: list[dict[str, Any]],
    *,
    dataset: str = "toucan-1.5m",
    url: str | None = None,
    deduplicate: bool = True,
) -> list[UnifiedTool]:
    """Convert collected Toucan tools to UnifiedTool objects."""
    unified_tools: list[UnifiedTool] = []
    seen_signatures: set[str] = set()

    for record in toucan_tools:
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

        parameters = _ensure_object_schema(function_def.get("parameters"))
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

        unified = UnifiedTool.from_openai(
            normalized_tool,
            dataset=dataset,
            url=url,
            tags={
                "domain": "",
                "subdomain": "",
                "others": _deduplicate_preserve_order(
                    [
                        value
                        for value in [
                            *_extract_metadata_others(record.get("metadata")),
                        ]
                        if value
                    ]
                ),
            },
        )
        unified.raw_definition = {
            "config": record.get("config"),
            "source_file": record.get("source_file"),
            "uuid": record.get("uuid"),
            "subset_name": record.get("subset_name"),
            "target_tools": record.get("target_tools"),
            "tool": normalized_tool,
        }
        unified_tools.append(unified)

    return unified_tools


def _parse_tools_field(tools_raw: Any) -> list[dict[str, Any]]:
    if isinstance(tools_raw, list):
        return [tool for tool in tools_raw if isinstance(tool, dict)]

    if isinstance(tools_raw, str):
        text = tools_raw.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return []
        if isinstance(parsed, list):
            return [tool for tool in parsed if isinstance(tool, dict)]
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


def _extract_metadata_others(metadata_raw: Any) -> list[str]:
    """Extract name/overview/tags/categories from Toucan metadata."""
    if not isinstance(metadata_raw, str) or not metadata_raw.strip():
        return []

    try:
        metadata = json.loads(metadata_raw)
    except json.JSONDecodeError:
        return []

    if not isinstance(metadata, dict):
        return []

    mcp_servers = metadata.get("mcp_servers")
    if not isinstance(mcp_servers, list):
        return []

    extras: list[str] = []
    for server in mcp_servers:
        if not isinstance(server, dict):
            continue

        server_info = server.get("server_info", {})
        if not isinstance(server_info, dict):
            server_info = {}

        for key in ("name", "overview"):
            value = str(server_info.get(key, "")).strip()
            if value:
                extras.append(value)

        for key in ("tags", "categories"):
            values = server_info.get(key, [])
            if isinstance(values, list):
                for value in values:
                    text = str(value).strip()
                    if text:
                        extras.append(text)

    return _deduplicate_preserve_order(extras)


def _deduplicate_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out

