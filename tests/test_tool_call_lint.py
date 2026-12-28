import json
from pathlib import Path

from tool_call_lint.cli import main
from tool_call_lint.core import lint_document, load_json_or_jsonl, validate_instance

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "minLength": 1},
                "units": {"type": "string", "enum": ["c", "f"]},
                "days": {"type": "integer", "minimum": 1, "maximum": 7},
                "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
                "geo": {
                    "type": "object",
                    "properties": {"lat": {"type": "number"}, "lon": {"type": "number"}},
                    "required": ["lat", "lon"],
                    "additionalProperties": False,
                },
            },
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}


def test_valid_instance():
    schema = WEATHER["function"]["parameters"]
    assert validate_instance({"city": "Berlin", "units": "c", "days": 2}, schema) == []


def test_missing_required():
    issues = validate_instance({}, WEATHER["function"]["parameters"])
    assert any(i["code"] == "required" for i in issues)


def test_enum_and_bounds():
    schema = WEATHER["function"]["parameters"]
    issues = validate_instance({"city": "Berlin", "units": "k", "days": 9}, schema)
    codes = {i["code"] for i in issues}
    assert "enum" in codes
    assert "maximum" in codes


def test_nested_object_and_extra_field():
    schema = WEATHER["function"]["parameters"]
    issues = validate_instance({"city": "Berlin", "geo": {"lat": 1}, "extra": 1}, schema)
    codes = {i["code"] for i in issues}
    assert "required" in codes
    assert "additionalProperties" in codes


def test_array_item_type():
    issues = validate_instance({"city": "Berlin", "tags": ["ok", 3]}, WEATHER["function"]["parameters"])
    assert any(i["code"] == "type" and i["path"].endswith("[1]") for i in issues)


def test_valid_call_with_string_arguments():
    doc = {
        "tools": [WEATHER],
        "calls": [{"id": "call_1", "function": {"name": "get_weather", "arguments": "{\"city\": \"Berlin\"}"}}],
    }
    report = lint_document(doc)
    assert report["ok"] is True
    assert report["tools"] == 1


def test_unknown_tool_and_bad_arguments_json():
    doc = {
        "tools": [WEATHER],
        "calls": [
            {"function": {"name": "nope", "arguments": "{}"}},
            {"function": {"name": "get_weather", "arguments": "{bad"}},
        ],
    }
    report = lint_document(doc)
    codes = {i["code"] for i in report["issues"]}
    assert "unknown_tool" in codes
    assert "arguments_json" in codes


def test_trace_pairing_ok():
    doc = {
        "tools": [WEATHER],
        "messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "tool_calls": [{"id": "call_1", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "cold"},
            {"role": "assistant", "content": "It is cold."},
        ],
    }
    assert lint_document(doc)["ok"] is True


def test_trace_missing_and_unmatched_results():
    doc = {
        "tools": [WEATHER],
        "messages": [
            {"role": "assistant", "tool_calls": [{"id": "call_1", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}]},
            {"role": "tool", "tool_call_id": "call_9", "content": "x"},
        ],
    }
    codes = {i["code"] for i in lint_document(doc)["issues"]}
    assert "missing_result" in codes
    assert "unmatched_result" in codes


def test_duplicate_result():
    doc = {
        "tools": [WEATHER],
        "messages": [
            {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": {"city": "A"}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "1"},
            {"role": "tool", "tool_call_id": "c1", "content": "2"},
        ],
    }
    assert any(i["code"] == "duplicate_result" for i in lint_document(doc)["issues"])


def test_schema_required_unknown_property():
    doc = {"tools": [{"name": "t", "parameters": {"type": "object", "properties": {}, "required": ["x"]}}]}
    assert any(i["code"] == "required_unknown" for i in lint_document(doc)["issues"])


def test_jsonl_messages():
    text = "\n".join([
        json.dumps({"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": "{}"}}]}),
        json.dumps({"role": "tool", "tool_call_id": "c1", "content": "ok"}),
    ])
    doc = load_json_or_jsonl(text)
    report = lint_document(doc)
    # No tool catalog was provided, so the call is an unknown tool, but pairing succeeds.
    codes = {i["code"] for i in report["issues"]}
    assert "unknown_tool" in codes
    assert "missing_result" not in codes


def _write(tmp_path: Path, doc) -> Path:
    path = tmp_path / "case.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_cli_text_and_strict(tmp_path, capsys):
    path = _write(tmp_path, {"tools": [WEATHER], "calls": [{"function": {"name": "get_weather", "arguments": {}}}]})
    assert main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "errors:" in out
    assert main([str(path), "--strict"]) == 1


def test_cli_json_markdown(tmp_path, capsys):
    path = _write(tmp_path, {"tools": [WEATHER], "calls": [{"function": {"name": "get_weather", "arguments": {"city": "Lima"}}}]})
    assert main([str(path), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert main([str(path), "--format", "markdown"]) == 0
    assert "| Path | Code | Message |" in capsys.readouterr().out


def test_cli_missing_file(tmp_path, capsys):
    assert main([str(tmp_path / "nope.json")]) == 2
    assert "file not found" in capsys.readouterr().err
