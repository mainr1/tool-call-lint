# tool-call-lint

Zero-dependency Python library and CLI for validating LLM tool-calling JSON schemas, argument types, and multi-turn agent tool traces.

## Install

```bash
python -m pip install .
```

## Checks

Tool definitions may be bare objects or OpenAI-style `{"type": "function", "function": {...}}` wrappers.

Argument validation covers:

- required properties
- JSON types, including nested objects and arrays
- enums
- numeric `minimum` / `maximum` and exclusive bounds
- string length and array length bounds
- extra fields when `additionalProperties` is `false`

Multi-turn traces are checked for:

- missing tool-call ids
- duplicate call ids
- results that do not match a preceding call
- duplicate results
- calls that never receive a result

## CLI

```bash
tool-call-lint examples/trace.json --format text
tool-call-lint examples/trace.json --format markdown
tool-call-lint examples/trace.json --format json --strict
```

`--strict` exits with status 1 when any issue is found. Parse errors exit with status 2.

## Example

Example input: `examples/trace.json`. It contains one valid call and one invalid call.

```bash
PYTHONPATH=src python -m tool_call_lint.cli examples/trace.json
```

```text
Tool-call lint
ok: false
tools: 1
errors: 3
- calls[1].arguments.city: required: missing required property 'city'
- calls[1].arguments.days: maximum: value 9 is above maximum 7
- calls[1].arguments.unit: additionalProperties: unexpected property 'unit'
```

## Tests

```bash
python -m pytest
```

## License

MIT
