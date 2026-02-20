#!/usr/bin/env python3
"""
Frontier benchmark: evaluates a dataset on Claude Opus 4.6, GPT 5.3, and Gemini 3.1 Pro
with maximum reasoning enabled. Reports pass@1, pass@5, pass@10 with n=10 samples per problem.
"""

import json
import subprocess
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

# Frontier models with max reasoning effort
FRONTIER_MODELS = [
    # ("claude-opus-4-6", "high"),       # Claude Opus 4.6, adaptive thinking
    ("gpt-5.2", "xhigh"),              # GPT 5.2 with extended thinking
    ("gemini-3.1-pro-preview", "high"),        # Gemini 3.1 Pro
]

PASS_AT_KS = [1, 5, 10]
NUM_SAMPLES = 10


def run_benchmark(dataset: str, model: str, reasoning: str, output_path: Path) -> dict | None:
    """Run benchmark for one model, return parsed JSON result or None on failure."""
    cmd = [
        sys.executable,
        str(Path(__file__).parent / "benchmark.py"),
        dataset,
        "-m", model,
        "-n", str(NUM_SAMPLES),
        "-k", ",".join(map(str, PASS_AT_KS)),
        "-r", reasoning,
        "-o", str(output_path),
    ]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        return None
    with open(output_path) as f:
        return json.load(f)


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Run frontier benchmark: Claude Opus 4.6, GPT 5.3, Gemini 3.1 Pro with max reasoning."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        default="examples/folder_eval",
        help="Path to dataset (JSONL, CSV, or folder). Default: examples/folder_eval",
    )
    parser.add_argument(
        "-o", "--output-dir",
        default="frontier_results",
        help="Directory for per-model JSON outputs. Default: frontier_results",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Skip saving per-model JSON files.",
    )
    args = parser.parse_args()

    dataset = args.dataset
    out_dir = Path(args.output_dir)
    if not args.no_save:
        out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Frontier Benchmark")
    print(f"Dataset: {dataset}")
    print(f"n = {NUM_SAMPLES} samples, pass@1, pass@5, pass@10")
    print("=" * 60)

    results: list[tuple[str, dict]] = []
    for model, reasoning in FRONTIER_MODELS:
        if args.no_save:
            import tempfile
            fd, tmp = tempfile.mkstemp(suffix=".json")
            output_path = Path(tmp)
        else:
            output_path = out_dir / f"{model.replace('/', '_')}.json"
        try:
            result = run_benchmark(dataset, model, reasoning, output_path)
        finally:
            if args.no_save:
                output_path.unlink(missing_ok=True)
                try:
                    import os
                    os.close(fd)
                except Exception:
                    pass

        if result is None:
            print(f"[FAIL] {model}")
            continue
        results.append((model, result))
        print(f"[OK]   {model}")

    # Summary table
    print()
    print("=" * 60)
    print("Pass@k Summary")
    print("=" * 60)
    print(f"{'Model':<25} {'pass@1':>10} {'pass@5':>10} {'pass@10':>10}")
    print("-" * 60)
    for model, data in results:
        agg = data.get("aggregate_pass_at_k", {})
        p1 = agg.get("1", agg.get(1))
        p5 = agg.get("5", agg.get(5))
        p10 = agg.get("10", agg.get(10))
        if p1 == "undefined":
            p1 = "—"
        elif isinstance(p1, (int, float)):
            p1 = f"{float(p1):.3f}"
        if p5 == "undefined":
            p5 = "—"
        elif isinstance(p5, (int, float)):
            p5 = f"{float(p5):.3f}"
        if p10 == "undefined":
            p10 = "—"
        elif isinstance(p10, (int, float)):
            p10 = f"{float(p10):.3f}"
        print(f"{model:<25} {str(p1):>10} {str(p5):>10} {str(p10):>10}")

    if not results:
        sys.exit(1)


if __name__ == "__main__":
    main()
