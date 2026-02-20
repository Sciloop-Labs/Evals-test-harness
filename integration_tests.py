"""
Integration tests for the benchmark harness.

Partitions:
- Eval types: csv, jsonl, folder (only folder supports images)
- Model partitions: by provider (openai, anthropic, google), image support, reasoning support

These tests verify the full pipeline works (load, sample, score, output) without
checking solution correctness. Requires API keys (OPENAI_API_KEY, ANTHROPIC_API_KEY,
GEMINI_API_KEY); tests are skipped when the corresponding key is not set.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from typer.testing import CliRunner
except ImportError:
    CliRunner = None

from src.__main__ import app

# Paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent
FIXTURES = PROJECT_ROOT / "tests" / "fixtures"
EXAMPLES = PROJECT_ROOT / "examples"


# ---------------------------------------------------------------------------
# Eval type fixtures
# ---------------------------------------------------------------------------

EVAL_FIXTURES = {
    "csv": str(FIXTURES / "csv_eval.csv"),
    "jsonl": str(EXAMPLES / "jsonl_eval.jsonl"),
    "folder": str(EXAMPLES / "folder_eval"),
}

# Models partitioned by: provider, image support, reasoning support
MODEL_PARTITIONS = [
    # provider=openai, no image (csv/jsonl), no reasoning
    {"model": "gpt-3.5-turbo", "provider": "openai", "eval_types": ["csv", "jsonl"]},
    # provider=anthropic, no reasoning
    {"model": "claude-3-5-haiku-20241022", "provider": "anthropic", "eval_types": ["csv", "jsonl"]},
    # provider=google
    {"model": "gemini-2.5-flash", "provider": "google", "eval_types": ["csv", "jsonl"]},
    # provider=openai, with reasoning (folder supports image; we use vision-capable model)
    {"model": "gpt-4o", "provider": "openai", "reasoning": "low", "eval_types": ["folder"]},
    # provider=anthropic, with reasoning (folder supports image; we use vision-capable model)
    {"model": "claude-sonnet-4-5-20250929", "provider": "anthropic", "reasoning": "low", "eval_types": ["folder"]},
    #provider=openai, api: responses, reasoning: medium
    {"model": "gpt-5.2", "provider": "openai", "reasoning": "medium", "eval_types": ["csv", "jsonl"]},
]


@unittest.skipIf(CliRunner is None, "typer CliRunner not available")
class TestBenchmarkIntegration(unittest.TestCase):
    """Run full benchmark pipeline with live API calls."""

    def setUp(self):
        self.runner = CliRunner()

    def _run_benchmark(
        self,
        dataset: str,
        model: str,
        output_path: str,
        provider: Optional[str] = None,
        reasoning: str = "none",
        extractor_model: str = "none",
        num_samples: int = 1,
        max_tokens: Optional[int] = None,
    ) -> tuple[int, str]:
        """Invoke benchmark CLI; returns (exit_code, output)."""
        cmd = [
            dataset,
            "-m",
            model,
            "-o",
            output_path,
            "-n",
            str(num_samples),
            "-r",
            reasoning,
            "--extractor-model",
            extractor_model,
        ]
        if provider:
            cmd.extend(["-p", provider])
        if max_tokens is not None:
            cmd.extend(["--max-tokens", str(max_tokens)])
        result = self.runner.invoke(app, cmd)
        return result.exit_code, result.output or ""

    def _assert_output_valid(self, output_path: str, dataset_size: int):
        """Assert output JSON exists and has expected structure."""
        self.assertTrue(
            os.path.exists(output_path),
            f"Output file should exist: {output_path}",
        )
        with open(output_path) as f:
            data = json.load(f)
        self.assertIn("config", data)
        self.assertIn("model", data["config"])
        self.assertIn("problems", data)
        self.assertIn("dataset_size", data)
        self.assertEqual(data["dataset_size"], dataset_size)
        self.assertIn("aggregate_pass_at_k", data)
        for pr in data["problems"]:
            self.assertIn("id", pr)
            self.assertIn("samples", pr)
            self.assertIn("num_correct", pr)

    # --- CSV eval ---

    def test_csv_openai(self):
        """CSV eval with OpenAI model (no image, no reasoning)."""
        if not os.getenv("OPENAI_API_KEY"):
            self.skipTest("OPENAI_API_KEY not set")
        if not os.path.exists(EVAL_FIXTURES["csv"]):
            self.skipTest("fixtures/csv_eval.csv not found")
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            out = f.name
        try:
            code, _ = self._run_benchmark(
                EVAL_FIXTURES["csv"],
                "gpt-3.5-turbo",
                out,
                provider="openai",
                max_tokens=4096,  # gpt-3.5-turbo limit
            )
            self.assertEqual(code, 0, "benchmark should exit 0")
            self._assert_output_valid(out, 3)
        finally:
            if os.path.exists(out):
                os.unlink(out)

    def test_csv_anthropic(self):
        """CSV eval with Anthropic model."""
        if not os.getenv("ANTHROPIC_API_KEY"):
            self.skipTest("ANTHROPIC_API_KEY not set")
        if not os.path.exists(EVAL_FIXTURES["csv"]):
            self.skipTest("fixtures/csv_eval.csv not found")
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            out = f.name
        try:
            code, _ = self._run_benchmark(
                EVAL_FIXTURES["csv"],
                "claude-3-5-haiku-20241022",
                out,
                provider="anthropic",
            )
            self.assertEqual(code, 0)
            self._assert_output_valid(out, 3)
        finally:
            if os.path.exists(out):
                os.unlink(out)

    def test_csv_google(self):
        """CSV eval with Google model."""
        if not os.getenv("GEMINI_API_KEY"):
            self.skipTest("GEMINI_API_KEY not set")
        if not os.path.exists(EVAL_FIXTURES["csv"]):
            self.skipTest("fixtures/csv_eval.csv not found")
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            out = f.name
        try:
            code, _ = self._run_benchmark(
                EVAL_FIXTURES["csv"],
                "gemini-2.5-flash",
                out,
                provider="google",
            )
            self.assertEqual(code, 0)
            self._assert_output_valid(out, 3)
        finally:
            if os.path.exists(out):
                os.unlink(out)

    # --- JSONL eval ---

    def test_jsonl_openai(self):
        """JSONL eval with OpenAI model."""
        if not os.getenv("OPENAI_API_KEY"):
            self.skipTest("OPENAI_API_KEY not set")
        if not os.path.exists(EVAL_FIXTURES["jsonl"]):
            self.skipTest("examples/jsonl_eval.jsonl not found")
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            out = f.name
        try:
            code, _ = self._run_benchmark(
                EVAL_FIXTURES["jsonl"],
                "gpt-3.5-turbo",
                out,
                provider="openai",
                max_tokens=4096,
            )
            self.assertEqual(code, 0)
            self._assert_output_valid(out, 3)
        finally:
            if os.path.exists(out):
                os.unlink(out)

    def test_jsonl_anthropic(self):
        """JSONL eval with Anthropic model."""
        if not os.getenv("ANTHROPIC_API_KEY"):
            self.skipTest("ANTHROPIC_API_KEY not set")
        if not os.path.exists(EVAL_FIXTURES["jsonl"]):
            self.skipTest("examples/jsonl_eval.jsonl not found")
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            out = f.name
        try:
            code, _ = self._run_benchmark(
                EVAL_FIXTURES["jsonl"],
                "claude-3-5-haiku-20241022",
                out,
                provider="anthropic",
            )
            self.assertEqual(code, 0)
            self._assert_output_valid(out, 3)
        finally:
            if os.path.exists(out):
                os.unlink(out)

    def test_jsonl_google(self):
        """JSONL eval with Google model."""
        if not os.getenv("GEMINI_API_KEY"):
            self.skipTest("GEMINI_API_KEY not set")
        if not os.path.exists(EVAL_FIXTURES["jsonl"]):
            self.skipTest("examples/jsonl_eval.jsonl not found")
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            out = f.name
        try:
            code, _ = self._run_benchmark(
                EVAL_FIXTURES["jsonl"],
                "gemini-2.5-flash",
                out,
                provider="google",
            )
            self.assertEqual(code, 0)
            self._assert_output_valid(out, 3)
        finally:
            if os.path.exists(out):
                os.unlink(out)

    # --- Folder eval (supports images) ---

    def test_folder_openai_with_image(self):
        """Folder eval with vision-capable OpenAI model (exercises image path)."""
        if not os.getenv("OPENAI_API_KEY"):
            self.skipTest("OPENAI_API_KEY not set")
        if not os.path.isdir(EVAL_FIXTURES["folder"]):
            self.skipTest("examples/folder_eval not found")
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            out = f.name
        try:
            code, _ = self._run_benchmark(
                EVAL_FIXTURES["folder"],
                "gpt-4o",
                out,
                provider="openai",
                reasoning="none",
            )
            self.assertEqual(code, 0)
            self._assert_output_valid(out, 3)  # 3 subfolders
        finally:
            if os.path.exists(out):
                os.unlink(out)

    def test_folder_anthropic(self):
        """Folder eval with Anthropic model (vision support)."""
        if not os.getenv("ANTHROPIC_API_KEY"):
            self.skipTest("ANTHROPIC_API_KEY not set")
        if not os.path.isdir(EVAL_FIXTURES["folder"]):
            self.skipTest("examples/folder_eval not found")
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            out = f.name
        try:
            code, _ = self._run_benchmark(
                EVAL_FIXTURES["folder"],
                "claude-3-5-sonnet-20241022",
                out,
                provider="anthropic",
            )
            self.assertEqual(code, 0)
            self._assert_output_valid(out, 3)
        finally:
            if os.path.exists(out):
                os.unlink(out)

    def test_folder_google(self):
        """Folder eval with Google model (vision support)."""
        if not os.getenv("GEMINI_API_KEY"):
            self.skipTest("GEMINI_API_KEY not set")
        if not os.path.isdir(EVAL_FIXTURES["folder"]):
            self.skipTest("examples/folder_eval not found")
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            out = f.name
        try:
            code, _ = self._run_benchmark(
                EVAL_FIXTURES["folder"],
                "gemini-2.5-flash",
                out,
                provider="google",
            )
            self.assertEqual(code, 0)
            self._assert_output_valid(out, 3)
        finally:
            if os.path.exists(out):
                os.unlink(out)

    # --- Reasoning support ---

    def test_reasoning_openai(self):
        """CSV eval with reasoning effort (OpenAI o-series)."""
        if not os.getenv("OPENAI_API_KEY"):
            self.skipTest("OPENAI_API_KEY not set")
        if not os.path.exists(EVAL_FIXTURES["csv"]):
            self.skipTest("fixtures/csv_eval.csv not found")
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            out = f.name
        try:
            code, _ = self._run_benchmark(
                EVAL_FIXTURES["csv"],
                "o3-mini",
                out,
                provider="openai",
                reasoning="low",
            )
            self.assertEqual(code, 0)
            self._assert_output_valid(out, 3)
        finally:
            if os.path.exists(out):
                os.unlink(out)


class TestBenchmarkSubprocess(unittest.TestCase):
    """Run benchmark via subprocess (python benchmark.py ...) when possible."""

    def test_subprocess_csv(self):
        """Subprocess: python benchmark.py <csv> -m gpt-3.5-turbo -o output.json -n 1."""
        import subprocess
        import sys

        if not os.path.exists(EVAL_FIXTURES["csv"]):
            self.skipTest("fixtures/csv_eval.csv not found")
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            out = f.name
        try:
            # Without mocking, this would hit real API. Skip if no key.
            if not os.getenv("OPENAI_API_KEY"):
                self.skipTest("OPENAI_API_KEY not set (subprocess test requires live API)")
            cmd = [
                sys.executable,
                str(PROJECT_ROOT / "benchmark.py"),
                EVAL_FIXTURES["csv"],
                "-m",
                "gpt-3.5-turbo",
                "-o",
                out,
                "-n",
                "1",
                "--max-tokens",
                "4096",  # gpt-3.5-turbo limit
            ]
            result = subprocess.run(
                cmd,
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(
                result.returncode,
                0,
                f"stderr: {result.stderr}\nstdout: {result.stdout}",
            )
            self.assertTrue(os.path.exists(out))
            with open(out) as fp:
                data = json.load(fp)
            self.assertIn("config", data)
            self.assertIn("problems", data)
        finally:
            if os.path.exists(out):
                os.unlink(out)


if __name__ == "__main__":
    unittest.main()
