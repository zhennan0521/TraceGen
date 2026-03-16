"""
This script is used to adapt the tools from the tau2-bench dataset to the tracegen format.
"""

import json
import os
from pathlib import Path
from typing import Any

from ..schema import UnifiedTool


_TAU2_TOOLS_REL_PATH = os.path.join(
    "web", "leaderboard", "public", "task-data", "tools-data.json"
)
_JSON_SCHEMA_TYPES = {"string", "number", "integer", "boolean", "array", "object", "null"}


def collect_tau2_tools(tau2_root: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Collect raw tool definitions from tau2-bench.

    Args:
        tau2_root: Root directory of the tau2-bench repository.

    Returns:
        A flat list of records, each containing:
        - domain: tau2 domain key (e.g. airline, retail, telecom)
        - domain_description: domain-level description
        - tool: original tool object from tau2 tools-data.json
    """
    tools_file = Path(tau2_root) / _TAU2_TOOLS_REL_PATH
    with tools_file.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    collected: list[dict[str, Any]] = []
    for domain, domain_data in payload.items():

        # skip mock domain
        if domain == "mock":
            continue
            
        domain_description = domain_data.get("description", "")
        for tool in domain_data.get("tools", []):
            collected.append(
                {
                    "domain": domain,
                    "domain_description": domain_description,
                    "tool": tool,
                }
            )
    return collected


def convert_tau2_tools_to_unified(
    tau2_tools: list[dict[str, Any]],
    *,
    dataset: str = "tau2-bench",
    url: str | None = None,
) -> list[UnifiedTool]:
    """Convert collected tau2 tools to UnifiedTool objects."""
    unified_tools: list[UnifiedTool] = []
    for record in tau2_tools:
        domain = str(record.get("domain", ""))
        tool = record["tool"]

        parameters = _tau2_parameters_to_json_schema(tool.get("parameters", []))
        raw_definition = {
            "domain": domain,
            "domain_description": record.get("domain_description", ""),
            "tool": tool,
        }

        unified_tools.append(
            UnifiedTool.from_openai(
                {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "parameters": parameters,
                },
                dataset=dataset,
                url=url,
                tags={"domain": "", "subdomain": "", "others": [domain]},
            )
        )
        unified_tools[-1].raw_definition = raw_definition

    return unified_tools


def _tau2_parameters_to_json_schema(parameters: Any) -> dict[str, Any]:
    """Convert tau2 parameter list to JSON Schema object."""
    schema: dict[str, Any] = {"type": "object", "properties": {}, "required": []}
    if not isinstance(parameters, list):
        return schema

    properties: dict[str, Any] = {}
    required: list[str] = []

    for param in parameters:
        if not isinstance(param, dict):
            continue

        name = param.get("name")
        if not isinstance(name, str) or not name:
            continue

        param_type = str(param.get("type", "string")).lower()
        if param_type not in _JSON_SCHEMA_TYPES:
            param_type = "string"

        prop_schema: dict[str, Any] = {"type": param_type}
        description = param.get("description")
        if isinstance(description, str) and description:
            prop_schema["description"] = description

        if param_type == "array":
            # tau2 does not provide array item schema in tools-data.json
            prop_schema["items"] = {"type": "object"}

        properties[name] = prop_schema

        if bool(param.get("required", False)):
            required.append(name)

    schema["properties"] = properties
    schema["required"] = required
    return schema