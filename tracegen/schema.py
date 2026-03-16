"""Unified tool schema for aggregating tools from MCP servers, function-calling
trajectory datasets, and other sources.

Every tool — regardless of its original format (MCP, OpenAI function-calling,
Anthropic tool_use, or custom) — is normalised into a single `UnifiedTool`
representation so that downstream consumers (registry, trace synthesis, etc.)
only need to handle one format.

The parameter specification is stored as a standard **JSON Schema** ``object``
(the shared denominator across all major formats), which means nested types,
enums, ``anyOf`` / ``oneOf``, and other advanced constructs are preserved
without information loss.
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class SourceFormat(str, Enum):
    """Original format the tool definition was scraped / parsed from."""
    MCP = "mcp"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    CUSTOM = "custom"


# ---------------------------------------------------------------------------
# Source provenance
# ---------------------------------------------------------------------------

class SourceInfo(BaseModel):
    """Where a tool came from — enough to trace it back to the raw data."""
    dataset: str = Field(
        ...,
        description=(
            "Identifier for the dataset or project, e.g. "
            "'mcp:filesystem', 'toolbench', 'bfcl', 'gorilla'."
        ),
    )
    format: SourceFormat = Field(
        ...,
        description="The original serialisation format of the tool definition.",
    )
    url: str | None = Field(
        default=None,
        description="URL or local path pointing to the original source.",
    )
    extra: dict[str, Any] = Field(
        default_factory=dict,
        description="Any additional provenance metadata (commit hash, version, …).",
    )


# ---------------------------------------------------------------------------
# Unified tool
# ---------------------------------------------------------------------------

def _make_tool_id(source_dataset: str, name: str) -> str:
    """Deterministic, collision-resistant ID from (source, name)."""
    key = f"{source_dataset}::{name}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _default_tags() -> dict[str, str | list[str]]:
    """Default categorisation tags."""
    return {"domain": "", "subdomain": "", "others": []}


class UnifiedTool(BaseModel):
    """Canonical representation of a single tool / function."""

    tool_id: str = Field(
        default="",
        description=(
            "Globally unique identifier. Auto-generated from (source.dataset, name) "
            "if left empty."
        ),
    )
    name: str = Field(..., description="Tool / function name.")
    description: str = Field(default="", description="Human-readable description.")
    parameters: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}, "required": []},
        description=(
            "JSON Schema describing the input parameters. "
            "Always an 'object' schema with 'properties' and 'required'."
        ),
    )
    source: SourceInfo = Field(..., description="Provenance information.")
    tags: dict[str, str | list[str]] = Field(
        default_factory=_default_tags,
        description=(
            "Categorisation tags with fixed keys: "
            "{'domain': str, 'subdomain': str, 'others': list[str]}."
        ),
    )
    raw_definition: dict[str, Any] = Field(
        default_factory=dict,
        description="Original tool definition verbatim, for auditing / debugging.",
    )

    # -- auto-fill tool_id ---------------------------------------------------

    @model_validator(mode="after")
    def _ensure_tool_id(self) -> "UnifiedTool":
        if not self.tool_id:
            self.tool_id = _make_tool_id(self.source.dataset, self.name)
        return self

    @model_validator(mode="after")
    def _ensure_tags_shape(self) -> "UnifiedTool":
        tags = self.tags or {}
        domain = tags.get("domain", "")
        subdomain = tags.get("subdomain", "")
        others = tags.get("others", [])

        self.tags = {
            "domain": str(domain) if domain is not None else "",
            "subdomain": str(subdomain) if subdomain is not None else "",
            "others": [str(tag) for tag in others] if isinstance(others, list) else [],
        }
        return self

    # -- convenience constructors --------------------------------------------

    @classmethod
    def from_mcp(
        cls,
        definition: dict[str, Any],
        *,
        dataset: str,
        url: str | None = None,
        tags: dict[str, str | list[str]] | None = None,
    ) -> "UnifiedTool":
        """Create from an MCP ``tools/list`` entry.

        Expected shape::

            {
              "name": "read_file",
              "description": "…",
              "inputSchema": { "type": "object", "properties": {…}, "required": […] }
            }
        """
        params = definition.get("inputSchema", {})
        params.setdefault("type", "object")
        params.setdefault("properties", {})
        params.setdefault("required", [])

        return cls(
            name=definition["name"],
            description=definition.get("description", ""),
            parameters=params,
            source=SourceInfo(dataset=dataset, format=SourceFormat.MCP, url=url),
            tags=tags or _default_tags(),
            raw_definition=definition,
        )

    @classmethod
    def from_openai(
        cls,
        definition: dict[str, Any],
        *,
        dataset: str,
        url: str | None = None,
        tags: dict[str, str | list[str]] | None = None,
    ) -> "UnifiedTool":
        """Create from an OpenAI function-calling tool definition.

        Accepts both the *bare function* shape and the *wrapped* shape::

            # bare
            {"name": "…", "description": "…", "parameters": {…}}

            # wrapped (``type: "function"``)
            {"type": "function", "function": {"name": "…", …}}
        """
        if definition.get("type") == "function" and "function" in definition:
            definition = definition["function"]

        params = definition.get("parameters", {})
        params.setdefault("type", "object")
        params.setdefault("properties", {})
        params.setdefault("required", [])

        return cls(
            name=definition["name"],
            description=definition.get("description", ""),
            parameters=params,
            source=SourceInfo(dataset=dataset, format=SourceFormat.OPENAI, url=url),
            tags=tags or _default_tags(),
            raw_definition=definition,
        )

    # -- parameter introspection ---------------------------------------------

    @property
    def parameter_names(self) -> list[str]:
        """Flat list of top-level parameter names."""
        return list(self.parameters.get("properties", {}).keys())

    @property
    def required_parameter_names(self) -> list[str]:
        return list(self.parameters.get("required", []))

    @property
    def num_parameters(self) -> int:
        return len(self.parameter_names)

    # -- serialisation --------------------------------------------------------

    def to_jsonl_row(self) -> str:
        """Single JSON line suitable for appending to a ``.jsonl`` file."""
        return self.model_dump_json()

    @classmethod
    def from_jsonl_row(cls, line: str) -> "UnifiedTool":
        return cls.model_validate_json(line)

    # -- human-readable repr --------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"UnifiedTool(id={self.tool_id!r}, name={self.name!r}, "
            f"params={self.num_parameters}, source={self.source.dataset!r})"
        )

