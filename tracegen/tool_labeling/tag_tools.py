"""LLM-only structured tool labeling with manual review sample export."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import error, request

from tracegen.tool_labeling.tag_tools_prompt import (
    SYSTEM_PROMPT_TEMPLATE,
    USER_PROMPT_TEMPLATE,
)


LABEL_KEYS = [
    "domain",
    "subdomain",
    "capability",
    "input_entities",
    "output_entities",
    "side_effect",
    "statefulness",
    "risk_level",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{i}: {exc}") from exc
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()
    return json.loads(text)


def _validate_confidence(value: Any, field_name: str) -> float:
    if not isinstance(value, (float, int)):
        raise ValueError(f"{field_name}.confidence must be a number")
    value = float(value)
    if value < 0.0 or value > 1.0:
        raise ValueError(f"{field_name}.confidence out of range [0.0, 1.0]")
    return value


def _validate_evidence_item(item: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError(f"{field_name}.evidence item must be an object")
    source_field = item.get("source_field")
    snippet = item.get("snippet")
    reason = item.get("reason")
    if source_field not in {"name", "description", "parameters", "raw_definition"}:
        raise ValueError(f"{field_name}.evidence.source_field invalid: {source_field}")
    if not isinstance(snippet, str) or not snippet.strip():
        raise ValueError(f"{field_name}.evidence.snippet must be non-empty string")
    out: dict[str, Any] = {
        "source_field": source_field,
        "snippet": snippet,
    }
    if reason is not None:
        if not isinstance(reason, str):
            raise ValueError(f"{field_name}.evidence.reason must be string if present")
        out["reason"] = reason
    return out


def _validate_label_value(
    label_name: str,
    value_obj: Any,
    label_schema: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(value_obj, dict):
        raise ValueError(f"{label_name} must be an object")
    if "value" not in value_obj or "confidence" not in value_obj or "evidence" not in value_obj:
        raise ValueError(f"{label_name} missing one of value/confidence/evidence")

    value = value_obj["value"]
    confidence = _validate_confidence(value_obj["confidence"], label_name)
    evidence = value_obj["evidence"]
    if not isinstance(evidence, list) or len(evidence) == 0:
        raise ValueError(f"{label_name}.evidence must be non-empty array")
    evidence_checked = [_validate_evidence_item(e, label_name) for e in evidence]

    label_spec = label_schema["labels"][label_name]
    value_type = label_spec["value_type"]
    if value_type == "string":
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label_name}.value must be non-empty string")
        allowed = label_spec.get("allowed_values")
        if allowed and value not in allowed:
            raise ValueError(f"{label_name}.value must be one of {allowed}, got {value}")
    elif value_type == "array[string]":
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"{label_name}.value must be array of strings")
        if label_name == "capability" and len(value) == 0:
            raise ValueError("capability.value must contain at least one item")
        seen: set[str] = set()
        for item in value:
            if not item:
                raise ValueError(f"{label_name}.value contains empty string")
            if item in seen:
                raise ValueError(f"{label_name}.value contains duplicate item: {item}")
            seen.add(item)
    else:
        raise ValueError(f"Unsupported value_type in schema: {value_type}")

    return {
        "value": value,
        "confidence": confidence,
        "evidence": evidence_checked,
    }


def _validate_labels(labels: Any, label_schema: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(labels, dict):
        raise ValueError("labels must be an object")
    missing = [k for k in LABEL_KEYS if k not in labels]
    extra = [k for k in labels.keys() if k not in LABEL_KEYS]
    if missing:
        raise ValueError(f"labels missing keys: {missing}")
    if extra:
        raise ValueError(f"labels has unexpected keys: {extra}")
    return {k: _validate_label_value(k, labels[k], label_schema) for k in LABEL_KEYS}


def _build_system_prompt(schema_text: str, guideline_text: str) -> str:
    return SYSTEM_PROMPT_TEMPLATE.format(
        schema_text=schema_text,
        guideline_text=guideline_text,
    )


def _build_user_prompt(tool: dict[str, Any]) -> str:
    payload = {
        "tool_id": tool.get("tool_id"),
        "name": tool.get("name"),
        "description": tool.get("description"),
        "parameters": tool.get("parameters"),
        "source": tool.get("source"),
        "raw_definition": tool.get("raw_definition"),
    }
    return USER_PROMPT_TEMPLATE.format(tool_json=json.dumps(payload, ensure_ascii=False))


@dataclass
class OpenAIChatClient:
    api_key: str
    model: str
    api_base_url: str
    timeout_seconds: int
    temperature: float
    max_tokens: int

    def label_once(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        url = self.api_base_url.rstrip("/") + "/chat/completions"
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        req = request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
        except error.URLError as exc:
            raise RuntimeError(f"Network error: {exc}") from exc

        data = json.loads(raw)
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected API response: {data}") from exc
        return _extract_json_object(content)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LLM-only structured tool labeling with manual review export."
    )
    parser.add_argument(
        "--base-dir",
        default="data/get_tools",
        help="Base get_tools directory containing <source>/decoupled_tools.jsonl",
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        help="Specific source(s) to process. Repeatable. Default: all sources with decoupled_tools.jsonl",
    )
    parser.add_argument(
        "--schema-path",
        default="data/get_tools/_meta/label_schema.json",
        help="Path to label schema JSON.",
    )
    parser.add_argument(
        "--guideline-path",
        default="data/get_tools/_meta/labeling_guideline.md",
        help="Path to labeling guideline markdown.",
    )
    parser.add_argument(
        "--input-filename",
        default="decoupled_tools.jsonl",
        help="Input filename under each source directory.",
    )
    parser.add_argument(
        "--output-filename",
        default="labeled_tools.jsonl",
        help="Output filename under each source directory.",
    )
    parser.add_argument(
        "--review-sample-filename",
        default="label_review_sample.jsonl",
        help="Manual review sample output filename under each source directory.",
    )
    parser.add_argument(
        "--review-sample-size",
        type=int,
        default=100,
        help="Number of labeled rows exported for manual spot checks per source.",
    )
    parser.add_argument(
        "--review-sample-seed",
        type=int,
        default=42,
        help="Random seed for review sample export.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("TAG_TOOLS_MODEL", "gpt-4.1-mini"),
        help="Chat model name.",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Environment variable storing API key.",
    )
    parser.add_argument(
        "--api-base-url",
        default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        help="OpenAI-compatible base URL.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for labeling.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1500,
        help="Max generated tokens per tool.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=120,
        help="HTTP timeout per LLM call.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Retries per tool when API/validation fails.",
    )
    parser.add_argument(
        "--retry-sleep-seconds",
        type=float,
        default=1.5,
        help="Base sleep between retries (linear backoff).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max tools processed per source (0 means all).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files. Default is fail if output exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate setup and input files only; skip LLM calls and outputs.",
    )
    return parser


def _discover_sources(base_dir: Path, input_filename: str) -> list[str]:
    out: list[str] = []
    for subdir in sorted(base_dir.iterdir()):
        if not subdir.is_dir():
            continue
        if (subdir / input_filename).exists():
            out.append(subdir.name)
    return out


def _label_tool_with_retries(
    tool: dict[str, Any],
    client: OpenAIChatClient,
    system_prompt: str,
    label_schema: dict[str, Any],
    retries: int,
    retry_sleep_seconds: float,
) -> tuple[dict[str, Any], int]:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            user_prompt = _build_user_prompt(tool)
            model_out = client.label_once(system_prompt=system_prompt, user_prompt=user_prompt)
            labels = _validate_labels(model_out.get("labels"), label_schema)
            return labels, attempt
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(retry_sleep_seconds * attempt)
    assert last_err is not None
    raise RuntimeError(
        f"Failed labeling tool_id={tool.get('tool_id')} after {retries} attempts: {last_err}"
    )


def _export_review_sample(
    labeled_rows: list[dict[str, Any]],
    output_path: Path,
    sample_size: int,
    seed: int,
) -> int:
    rng = random.Random(seed)
    if sample_size <= 0:
        sample: list[dict[str, Any]] = []
    elif len(labeled_rows) <= sample_size:
        sample = list(labeled_rows)
    else:
        sample = rng.sample(labeled_rows, sample_size)

    review_rows: list[dict[str, Any]] = []
    for row in sample:
        review_rows.append(
            {
                "tool_id": row.get("tool_id"),
                "name": row.get("name"),
                "source": row.get("source"),
                "labels": row.get("labels"),
                "review": {
                    "accepted": None,
                    "reviewer": "",
                    "notes": "",
                },
            }
        )
    _write_jsonl(output_path, review_rows)
    return len(review_rows)


def run(args: argparse.Namespace) -> int:
    base_dir = Path(args.base_dir)
    if not base_dir.exists():
        print(f"Base directory does not exist: {base_dir}", file=sys.stderr)
        return 1

    schema_path = Path(args.schema_path)
    guideline_path = Path(args.guideline_path)
    if not schema_path.exists():
        print(f"Schema not found: {schema_path}", file=sys.stderr)
        return 1
    if not guideline_path.exists():
        print(f"Guideline not found: {guideline_path}", file=sys.stderr)
        return 1

    label_schema = _read_json(schema_path)
    guideline_text = guideline_path.read_text(encoding="utf-8")
    schema_text = schema_path.read_text(encoding="utf-8")
    system_prompt = _build_system_prompt(schema_text=schema_text, guideline_text=guideline_text)

    sources = args.source if args.source else _discover_sources(base_dir, args.input_filename)
    if not sources:
        print("No sources found to process.", file=sys.stderr)
        return 1

    if args.dry_run:
        for source in sources:
            source_dir = base_dir / source
            in_path = source_dir / args.input_filename
            if not in_path.exists():
                print(f"[DRY-RUN] missing input: {in_path}", file=sys.stderr)
                return 1
            rows = _iter_jsonl(in_path)
            if args.limit > 0:
                rows = rows[: args.limit]
            print(f"[DRY-RUN] {source}: input rows={len(rows)}")
        print("[DRY-RUN] setup looks valid.")
        return 0

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        print(
            f"Environment variable {args.api_key_env} is required unless --dry-run is used.",
            file=sys.stderr,
        )
        return 1

    client = OpenAIChatClient(
        api_key=api_key,
        model=args.model,
        api_base_url=args.api_base_url,
        timeout_seconds=args.timeout_seconds,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    total_ok = 0
    total_fail = 0
    for source in sources:
        source_dir = base_dir / source
        in_path = source_dir / args.input_filename
        out_path = source_dir / args.output_filename
        sample_path = source_dir / args.review_sample_filename

        if not in_path.exists():
            print(f"[{source}] input not found: {in_path}", file=sys.stderr)
            total_fail += 1
            continue
        if out_path.exists() and not args.overwrite:
            print(f"[{source}] output exists (use --overwrite): {out_path}", file=sys.stderr)
            total_fail += 1
            continue
        if sample_path.exists() and not args.overwrite:
            print(
                f"[{source}] sample output exists (use --overwrite): {sample_path}",
                file=sys.stderr,
            )
            total_fail += 1
            continue

        tools = _iter_jsonl(in_path)
        if args.limit > 0:
            tools = tools[: args.limit]
        print(f"[{source}] labeling {len(tools)} tools ...")

        labeled_rows: list[dict[str, Any]] = []
        source_failures = 0
        for i, tool in enumerate(tools, start=1):
            try:
                labels, attempts_used = _label_tool_with_retries(
                    tool=tool,
                    client=client,
                    system_prompt=system_prompt,
                    label_schema=label_schema,
                    retries=args.retries,
                    retry_sleep_seconds=args.retry_sleep_seconds,
                )
                labeled = dict(tool)
                labeled["labels"] = labels
                labeled["labeling_meta"] = {
                    "model": args.model,
                    "labeled_at": _utc_now_iso(),
                    "attempts_used": attempts_used,
                    "api_base_url": args.api_base_url,
                    "prompt_policy": "llm_only_no_preprocessing",
                }
                labeled_rows.append(labeled)
                if i % 20 == 0 or i == len(tools):
                    print(f"[{source}] progress: {i}/{len(tools)}")
            except Exception as exc:
                source_failures += 1
                print(
                    f"[{source}] failed tool_id={tool.get('tool_id')}: {exc}",
                    file=sys.stderr,
                )

        _write_jsonl(out_path, labeled_rows)
        sample_n = _export_review_sample(
            labeled_rows=labeled_rows,
            output_path=sample_path,
            sample_size=args.review_sample_size,
            seed=args.review_sample_seed,
        )
        print(
            f"[{source}] done. labeled={len(labeled_rows)} failed={source_failures} "
            f"output={out_path} sample={sample_n}->{sample_path}"
        )
        total_ok += len(labeled_rows)
        total_fail += source_failures

    print(f"All done. total_labeled={total_ok}, total_failed={total_fail}")
    return 0 if total_fail == 0 else 2


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return run(args)
