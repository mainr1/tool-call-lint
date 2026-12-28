"""Command-line interface for tool-call-lint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import LintError, format_json, format_markdown, format_text, lint_document, load_json_or_jsonl


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tool-call-lint", description="Validate tool schemas, tool calls, and agent traces.")
    p.add_argument("input", help="JSON or JSONL file, or - for stdin")
    p.add_argument("--format", choices=("text", "markdown", "json"), default="text")
    p.add_argument("--strict", action="store_true", help="exit 1 when any issue is found")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        text = sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8")
        report = lint_document(load_json_or_jsonl(text))
    except FileNotFoundError:
        print(f"error: file not found: {args.input}", file=sys.stderr)
        return 2
    except LintError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write({"text": format_text, "markdown": format_markdown, "json": format_json}[args.format](report))
    if args.strict and not report["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
