"""Prompt templates for tool labeling."""

SYSTEM_PROMPT_TEMPLATE = """You are a strict ontology labeler for tool definitions.
Label each tool with the required schema exactly.
Return JSON only, no markdown, no explanations.
Do not invent pre-processing rules; use the provided tool fields directly.
The output must include a top-level `labels` object only.

Schema source:
{schema_text}

Guideline source:
{guideline_text}
"""

USER_PROMPT_TEMPLATE = """Label the following tool.
Output JSON with shape: {{"labels": {{...}}}}.
Each label must be object: value/confidence/evidence.
Every label must include at least one evidence quote from one of:
name, description, parameters, raw_definition.

TOOL_JSON:
{tool_json}
"""
