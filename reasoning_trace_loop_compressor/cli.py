"""CLI entrypoint for reasoning-trace-loop-compressor."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import TraceCompressorError, compress_reasoning_trace


def _demo_trace() -> str:
    return (
        "Step 1: Compute 12 * 15 = 180.\n"
        "Wait, let me re-verify 12 * 15 = 180.\n"
        "Hold on, let me double-check 12 * 15 = 180 again.\n"
        "Actually, wait, let me check 12 * 15 = 180 one more time.\n"
        "Step 2: Add 20 -> 180 + 20 = 200.\n"
        "Therefore, final answer: 200."
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="reasoning-trace-loop-compressor",
        description="Compact repetitive self-doubt loops in reasoning traces while preserving milestones.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in reasoning trace loop compression demo")
    parser.add_argument("--input", type=str, help="Path to JSON payload with 'trace_text' or raw text file")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if args.demo:
        res = compress_reasoning_trace(_demo_trace()).to_dict()
        if args.json:
            print(json.dumps({"demo": True, **res}, indent=2))
        else:
            print(
                f"demo steps={res['original_steps']}->{res['retained_steps']} "
                f"loops={res['loops_collapsed']} ratio={res['compressed_ratio']}"
            )
        return 0

    if not args.input:
        parser.error("Provide --input <path> or --demo")

    try:
        raw = Path(args.input).read_text(encoding="utf-8")
        try:
            payload = json.loads(raw)
            if isinstance(payload, dict):
                res = compress_reasoning_trace(
                    payload.get("trace_text", ""),
                    shingle_size=int(payload.get("shingle_size", 3)),
                    similarity_threshold=float(payload.get("similarity_threshold", 0.52)),
                ).to_dict()
            else:
                res = compress_reasoning_trace(raw).to_dict()
        except json.JSONDecodeError:
            res = compress_reasoning_trace(raw).to_dict()
    except (OSError, TraceCompressorError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(res["compressed_text"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
