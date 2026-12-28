"""Validate LLM tool schemas, tool-call arguments, and multi-turn traces."""

from __future__ import annotations

import json
import math
from typing import Any


class LintError(ValueError):
    """Raised when an input document cannot be parsed."""


def _issue(path: str, code: str, message: str) -> dict:
    return {"path": path, "code": code, "message": message}


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _type_ok(value: Any, expected: str) -> bool:
    actual = _json_type(value)
    if expected == "number":
        return actual in ("number", "integer")
    if expected == "integer":
        return actual == "integer" or (actual == "number" and float(value).is_integer())
    return actual == expected


def validate_schema_definition(schema: Any, path: str = "$") -> list[dict]:
    """Check that a JSON Schema fragment uses supported keywords consistently."""
    issues: list[dict] = []
    if not isinstance(schema, dict):
        return [_issue(path, "schema_type", "schema must be an object")]
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        allowed = {"object", "array", "string", "number", "integer", "boolean", "null"}
        for t in types:
            if t not in allowed:
                issues.append(_issue(path + ".type", "unknown_type", f"unsupported type {t!r}"))
    if "enum" in schema and not isinstance(schema["enum"], list):
        issues.append(_issue(path + ".enum", "enum_type", "enum must be an array"))
    for bound in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minLength", "maxLength", "minItems", "maxItems"):
        if bound in schema and (isinstance(schema[bound], bool) or not isinstance(schema[bound], (int, float))):
            issues.append(_issue(f"{path}.{bound}", "bound_type", f"{bound} must be a number"))
    if "required" in schema:
        req = schema["required"]
        if not isinstance(req, list) or any(not isinstance(x, str) for x in req):
            issues.append(_issue(path + ".required", "required_type", "required must be an array of strings"))
    if "properties" in schema:
        props = schema["properties"]
        if not isinstance(props, dict):
            issues.append(_issue(path + ".properties", "properties_type", "properties must be an object"))
        else:
            for name, sub in props.items():
                issues.extend(validate_schema_definition(sub, f"{path}.properties.{name}"))
            if isinstance(schema.get("required"), list):
                for name in schema["required"]:
                    if isinstance(name, str) and name not in props:
                        issues.append(_issue(path + ".required", "required_unknown", f"required property {name!r} is not declared"))
    if "items" in schema:
        items = schema["items"]
        if isinstance(items, dict):
            issues.extend(validate_schema_definition(items, path + ".items"))
        else:
            issues.append(_issue(path + ".items", "items_type", "items must be a schema object"))
    if "additionalProperties" in schema and not isinstance(schema["additionalProperties"], (bool, dict)):
        issues.append(_issue(path + ".additionalProperties", "additional_properties_type", "additionalProperties must be a boolean or schema"))
    return issues


def validate_instance(value: Any, schema: dict, path: str = "$") -> list[dict]:
    """Validate a JSON value against a supported subset of JSON Schema."""
    issues: list[dict] = []
    if not isinstance(schema, dict):
        return [_issue(path, "schema_type", "schema must be an object")]

    if "enum" in schema and isinstance(schema["enum"], list) and value not in schema["enum"]:
        issues.append(_issue(path, "enum", f"value {value!r} is not in enum"))

    if "type" in schema:
        expected = schema["type"]
        options = expected if isinstance(expected, list) else [expected]
        if not any(isinstance(t, str) and _type_ok(value, t) for t in options):
            issues.append(_issue(path, "type", f"expected {expected}, got {_json_type(value)}"))
            return issues

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            issues.append(_issue(path, "minLength", f"string shorter than {schema['minLength']}"))
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            issues.append(_issue(path, "maxLength", f"string longer than {schema['maxLength']}"))

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            issues.append(_issue(path, "minimum", f"value {value} is below minimum {schema['minimum']}"))
        if "maximum" in schema and value > schema["maximum"]:
            issues.append(_issue(path, "maximum", f"value {value} is above maximum {schema['maximum']}"))
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            issues.append(_issue(path, "exclusiveMinimum", f"value {value} must be > {schema['exclusiveMinimum']}"))
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            issues.append(_issue(path, "exclusiveMaximum", f"value {value} must be < {schema['exclusiveMaximum']}"))

    if isinstance(value, dict):
        props = schema.get("properties", {})
        if not isinstance(props, dict):
            props = {}
        required = schema.get("required", [])
        if isinstance(required, list):
            for name in required:
                if name not in value:
                    issues.append(_issue(f"{path}.{name}", "required", f"missing required property {name!r}"))
        additional = schema.get("additionalProperties", True)
        for name, child in value.items():
            child_path = f"{path}.{name}"
            if name in props:
                issues.extend(validate_instance(child, props[name], child_path))
            elif additional is False:
                issues.append(_issue(child_path, "additionalProperties", f"unexpected property {name!r}"))
            elif isinstance(additional, dict):
                issues.extend(validate_instance(child, additional, child_path))

    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            issues.append(_issue(path, "minItems", f"array shorter than {schema['minItems']}"))
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            issues.append(_issue(path, "maxItems", f"array longer than {schema['maxItems']}"))
        items = schema.get("items")
        if isinstance(items, dict):
            for i, child in enumerate(value):
                issues.extend(validate_instance(child, items, f"{path}[{i}]"))
    return issues


def normalize_tool(tool: Any, index: int = 0) -> tuple[str | None, dict | None, list[dict]]:
    issues: list[dict] = []
    path = f"tools[{index}]"
    if not isinstance(tool, dict):
        return None, None, [_issue(path, "tool_type", "tool definition must be an object")]
    body = tool
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        body = tool["function"]
        path = path + ".function"
    name = body.get("name")
    if not isinstance(name, str) or not name:
        issues.append(_issue(path + ".name", "tool_name", "tool name must be a non-empty string"))
        name = None
    params = body.get("parameters", {"type": "object", "properties": {}})
    if not isinstance(params, dict):
        issues.append(_issue(path + ".parameters", "parameters_type", "parameters must be a schema object"))
        params = None
    else:
        issues.extend(validate_schema_definition(params, path + ".parameters"))
    return name, params, issues


def index_tools(tools: list) -> tuple[dict[str, dict], list[dict]]:
    catalog: dict[str, dict] = {}
    issues: list[dict] = []
    if not isinstance(tools, list):
        return {}, [_issue("tools", "tools_type", "tools must be an array")]
    for i, tool in enumerate(tools):
        name, params, tool_issues = normalize_tool(tool, i)
        issues.extend(tool_issues)
        if name is None or params is None:
            continue
        if name in catalog:
            issues.append(_issue(f"tools[{i}]", "duplicate_tool", f"duplicate tool name {name!r}"))
        catalog[name] = params
    return catalog, issues


def _parse_arguments(arguments: Any, path: str) -> tuple[Any, list[dict]]:
    if isinstance(arguments, str):
        try:
            return json.loads(arguments), []
        except json.JSONDecodeError as exc:
            return None, [_issue(path, "arguments_json", f"arguments are not valid JSON ({exc.msg})")]
    if isinstance(arguments, dict):
        return arguments, []
    return None, [_issue(path, "arguments_type", "arguments must be a JSON object or a JSON object string")]


def validate_call(call: Any, catalog: dict[str, dict], path: str = "call") -> list[dict]:
    issues: list[dict] = []
    if not isinstance(call, dict):
        return [_issue(path, "call_type", "tool call must be an object")]
    body = call.get("function") if isinstance(call.get("function"), dict) else call
    name = body.get("name")
    if not isinstance(name, str) or not name:
        issues.append(_issue(path + ".name", "call_name", "tool call name must be a non-empty string"))
        return issues
    if name not in catalog:
        issues.append(_issue(path + ".name", "unknown_tool", f"unknown tool {name!r}"))
        return issues
    if "arguments" not in body:
        issues.append(_issue(path + ".arguments", "arguments_missing", "tool call is missing arguments"))
        return issues
    parsed, arg_issues = _parse_arguments(body["arguments"], path + ".arguments")
    issues.extend(arg_issues)
    if arg_issues:
        return issues
    if not isinstance(parsed, dict):
        issues.append(_issue(path + ".arguments", "arguments_type", "arguments must decode to an object"))
        return issues
    issues.extend(validate_instance(parsed, catalog[name], path + ".arguments"))
    return issues


def _call_id(call: dict) -> str | None:
    cid = call.get("id")
    return cid if isinstance(cid, str) and cid else None


def validate_trace(messages: list, catalog: dict[str, dict]) -> list[dict]:
    """Check tool-call / tool-result pairing across a multi-turn message list."""
    issues: list[dict] = []
    if not isinstance(messages, list):
        return [_issue("messages", "trace_type", "trace must be an array of messages")]
    pending: dict[str, int] = {}
    seen_calls: set[str] = set()
    answered: set[str] = set()

    for i, msg in enumerate(messages):
        path = f"messages[{i}]"
        if not isinstance(msg, dict):
            issues.append(_issue(path, "message_type", "message must be an object"))
            continue
        role = msg.get("role")
        calls = msg.get("tool_calls")
        if calls is not None:
            if role not in (None, "assistant"):
                issues.append(_issue(path, "tool_calls_role", "tool_calls should appear on an assistant message"))
            if not isinstance(calls, list):
                issues.append(_issue(path + ".tool_calls", "tool_calls_type", "tool_calls must be an array"))
            else:
                for j, call in enumerate(calls):
                    cpath = f"{path}.tool_calls[{j}]"
                    issues.extend(validate_call(call, catalog, cpath))
                    if not isinstance(call, dict):
                        continue
                    cid = _call_id(call)
                    if cid is None:
                        issues.append(_issue(cpath + ".id", "call_id_missing", "tool call is missing id"))
                        continue
                    if cid in seen_calls:
                        issues.append(_issue(cpath + ".id", "duplicate_call_id", f"duplicate tool call id {cid!r}"))
                    seen_calls.add(cid)
                    pending[cid] = i
        if role == "tool":
            cid = msg.get("tool_call_id")
            if not isinstance(cid, str) or not cid:
                issues.append(_issue(path + ".tool_call_id", "result_id_missing", "tool result is missing tool_call_id"))
                continue
            if cid not in seen_calls:
                issues.append(_issue(path + ".tool_call_id", "unmatched_result", f"tool result {cid!r} has no preceding call"))
                continue
            if cid in answered:
                issues.append(_issue(path + ".tool_call_id", "duplicate_result", f"duplicate tool result for {cid!r}"))
                continue
            answered.add(cid)
            pending.pop(cid, None)

    for cid, idx in pending.items():
        issues.append(_issue(f"messages[{idx}]", "missing_result", f"tool call {cid!r} has no result"))
    return issues


def load_json_or_jsonl(text: str) -> Any:
    stripped = text.strip()
    if not stripped:
        raise LintError("input is empty")
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    rows = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise LintError(f"line {lineno}: invalid JSON ({exc.msg})") from exc
    if not rows:
        raise LintError("input is empty")
    return rows


def lint_document(doc: Any) -> dict:
    """Lint a document with tools and optional calls or trace messages."""
    issues: list[dict] = []
    tools = []
    calls = []
    messages = None

    if isinstance(doc, list) and doc and all(isinstance(x, dict) and "role" in x for x in doc):
        messages = doc
    elif isinstance(doc, dict):
        tools = doc.get("tools", [])
        if "calls" in doc:
            calls = doc["calls"]
        if "messages" in doc:
            messages = doc["messages"]
        if "tool_calls" in doc and not calls:
            calls = doc["tool_calls"]
    elif isinstance(doc, list):
        # JSONL rows: tool definitions, calls, or messages.
        if all(isinstance(x, dict) and ("role" in x or "tool_call_id" in x) for x in doc):
            messages = doc
        else:
            for row in doc:
                if isinstance(row, dict) and ("parameters" in row or row.get("type") == "function" or "function" in row and "arguments" not in row.get("function", {})):
                    tools.append(row)
                else:
                    calls.append(row)
    else:
        raise LintError("document must be an object or array")

    catalog, tool_issues = index_tools(tools if isinstance(tools, list) else [])
    if tools and not isinstance(tools, list):
        tool_issues = [_issue("tools", "tools_type", "tools must be an array")]
    issues.extend(tool_issues)

    if calls:
        if not isinstance(calls, list):
            issues.append(_issue("calls", "calls_type", "calls must be an array"))
        else:
            for i, call in enumerate(calls):
                issues.extend(validate_call(call, catalog, f"calls[{i}]"))

    if messages is not None:
        issues.extend(validate_trace(messages, catalog))

    counts: dict[str, int] = {}
    for issue in issues:
        counts[issue["code"]] = counts.get(issue["code"], 0) + 1
    return {
        "ok": not issues,
        "error_count": len(issues),
        "tools": len(catalog),
        "issues": issues,
        "by_code": dict(sorted(counts.items())),
    }


def format_text(report: dict) -> str:
    lines = [
        "Tool-call lint",
        f"ok: {str(report['ok']).lower()}",
        f"tools: {report['tools']}",
        f"errors: {report['error_count']}",
    ]
    for issue in report["issues"]:
        lines.append(f"- {issue['path']}: {issue['code']}: {issue['message']}")
    return "\n".join(lines) + "\n"


def format_markdown(report: dict) -> str:
    lines = [
        f"**ok:** {str(report['ok']).lower()}  ",
        f"**errors:** {report['error_count']}",
        "",
        "| Path | Code | Message |",
        "| --- | --- | --- |",
    ]
    if not report["issues"]:
        lines.append("| — | — | no issues |")
    for issue in report["issues"]:
        msg = issue["message"].replace("|", "\\|")
        lines.append(f"| {issue['path']} | {issue['code']} | {msg} |")
    return "\n".join(lines) + "\n"


def format_json(report: dict) -> str:
    return json.dumps(report, indent=2, sort_keys=True) + "\n"
