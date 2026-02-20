import os
import tempfile
import unittest
from pathlib import Path

# Load .env if available, so tests can pick up API keys from .env files in dev.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from src.types import (
    BenchmarkConfig,
    Problem,
    ProblemResult,
    ReasoningConfig,
    Sample,
)
from src.dataset import load_dataset
from src.scorer import extract_answer, check_equivalence
from src.metrics import MetricsComputer
from src.utils import ConfigParser
from src.models import (
    get_model,
    OpenAIProvider,
    AnthropicProvider,
    GoogleProvider,
    LiteLLMProvider,
    BaseProvider,
    _is_openai_reasoning_model,
    _is_openai_gpt5,
    _is_gemini_3,
)


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------


class TestDatasetLoaders(unittest.TestCase):
    """Test dataset loaders."""

    def test_jsonl_loader(self):
        """Test JSONL loading."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"id": "1", "problem_latex": "test", "reference_latex": "answer"}\n')
            f.write('{"id": "2", "problem_latex": "test2", "reference_latex": "answer2"}\n')
            f.flush()

            problems = load_dataset(f.name)

            self.assertEqual(len(problems), 2)
            self.assertEqual(problems[0].id, "1")
            self.assertEqual(problems[1].id, "2")

            Path(f.name).unlink()

    def test_csv_loader(self):
        """Test CSV loading."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("id,problem_latex,reference_latex\n")
            f.write('1,"test problem","answer"\n')
            f.write('2,"test2 problem","answer2"\n')
            f.flush()

            problems = load_dataset(f.name)

            self.assertEqual(len(problems), 2)
            self.assertEqual(problems[0].problem_latex, "test problem")

            Path(f.name).unlink()


# ---------------------------------------------------------------------------
# Folder loader + extractor integration (examples/problems)
# ---------------------------------------------------------------------------


class TestFolderLoaderIntegration(unittest.TestCase):
    """Integration tests for folder loader and extractor using examples/problems."""

    EXAMPLES_PROBLEMS = os.path.join(
        os.path.dirname(__file__) or ".", "examples", "problems"
    )

    def test_load_examples_problems_without_extractor(self):
        """Load examples/problems without LLM extractor; check structure and image_paths."""
        if not os.path.isdir(self.EXAMPLES_PROBLEMS):
            self.skipTest("examples/problems not found")
        problems = load_dataset(self.EXAMPLES_PROBLEMS, extractor_model=None)
        self.assertGreater(len(problems), 0, "expected at least one problem")
        for p in problems:
            self.assertIsInstance(p.id, str)
            self.assertIsInstance(p.problem_latex, str)
            self.assertIsInstance(p.reference_answers, list)
            # Problems with \\includegraphics in problem.tex should have image_paths
            if "includegraphics" in p.problem_latex.lower():
                self.assertIsNotNone(p.image_paths)
                self.assertGreater(len(p.image_paths), 0)
        # At least one problem should have a reference (from boxed/last-line fallback)
        with_ref = [p for p in problems if p.reference_answers]
        self.assertGreater(len(with_ref), 0, "expected at least one problem with reference_answers")

    def test_load_examples_problems_with_extractor(self):
        """Load examples/problems with LLM extractor; check reference_answers populated.
        Retries up to 3 times to handle transient API rate limits when run with the full suite.
        """
        if not os.path.isdir(self.EXAMPLES_PROBLEMS):
            self.skipTest("examples/problems not found")
        if not os.getenv("GEMINI_API_KEY") and not os.getenv("OPENAI_API_KEY"):
            self.skipTest("GEMINI_API_KEY or OPENAI_API_KEY required for extractor")

        import time

        last_exc = None
        for attempt in range(3):
            if attempt > 0:
                time.sleep(2 ** attempt)  # back off: 2s, 4s
            try:
                problems = load_dataset(
                    self.EXAMPLES_PROBLEMS,
                    extractor_model="gemini/gemini-2.5-flash",
                )
                self.assertGreater(len(problems), 0)
                with_ref = [p for p in problems if p.reference_answers]
                self.assertGreater(
                    len(with_ref), 0,
                    "extractor should populate reference_answers for at least one problem",
                )
                return  # success
            except Exception as exc:
                last_exc = exc

        self.fail(
            f"test_load_examples_problems_with_extractor failed after 3 attempts: {last_exc}"
        )


# ---------------------------------------------------------------------------
# Extractor unit test (multi-part Atwood: tension + acceleration)
# ---------------------------------------------------------------------------


class TestExtractor(unittest.TestCase):
    """Unit and integration tests for the answer extractor."""

    ATWOOD_PROBLEM = r"""
    An Atwood machine: two masses $m_1$ and $m_2$ ($m_2 > m_1$) are connected by a light
    inextensible string over a massless frictionless pulley. Find (a) the tension $T$ in the
    string and (b) the magnitude of the acceleration $a$ of the masses.
    """

    ATWOOD_SOLUTION = r"""
    For $m_2$: $m_2 g - T = m_2 a$. For $m_1$: $T - m_1 g = m_1 a$.
    Adding: $(m_2 - m_1)g = (m_1 + m_2)a$ so $a = \frac{(m_2 - m_1)g}{m_1 + m_2}$.
    Then $T = m_1(g + a) = m_1 g + m_1 \frac{(m_2 - m_1)g}{m_1 + m_2}
    = \frac{2 m_1 m_2 g}{m_1 + m_2}$.

    Final answers:
    \boxed{a = \frac{(m_2 - m_1)g}{m_1 + m_2}}
    \boxed{T = \frac{2 m_1 m_2 g}{m_1 + m_2}}
    """

    def test_extractor_multipart_atwood_mock(self):
        """With mocked LLM, extractor returns expected list of two answers."""
        try:
            from unittest.mock import patch, MagicMock
        except ImportError:
            self.skipTest("unittest.mock not available")
        from src.extractor import extract_final_answers_batch

        # Mock response: one pair -> one inner array with two answer strings
        mock_json = (
            '[["T = \\\\frac{2 m_1 m_2 g}{m_1 + m_2}", '
            '"a = \\\\frac{(m_2 - m_1)g}{m_1 + m_2}"]]'
        )
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content=mock_json))]
        with patch("litellm.completion", return_value=mock_response):
            result = extract_final_answers_batch(
                [(self.ATWOOD_PROBLEM, self.ATWOOD_SOLUTION)],
                model="gemini/gemini-2.5-flash",
            )
        self.assertEqual(len(result), 1, "one pair -> one list")
        self.assertEqual(len(result[0]), 2, "Atwood has two final answers (T and a)")
        self.assertIn("2", result[0][0])  # tension formula
        self.assertIn("m", result[0][1])  # acceleration formula

    def test_extractor_multipart_atwood_live(self):
        """Live call: feed Atwood problem + solution with 2 answers; extractor returns 2."""
        if not os.getenv("GEMINI_API_KEY") and not os.getenv("OPENAI_API_KEY"):
            self.skipTest("GEMINI_API_KEY or OPENAI_API_KEY required")
        from src.extractor import extract_final_answers_batch

        pairs = [(self.ATWOOD_PROBLEM.strip(), self.ATWOOD_SOLUTION.strip())]
        result = extract_final_answers_batch(pairs, model="gemini/gemini-2.5-flash")
        self.assertEqual(len(result), 1)
        self.assertGreaterEqual(
            len(result[0]), 2,
            "extractor should return at least 2 answers (tension and acceleration)",
        )


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------


class TestScorer(unittest.TestCase):
    """Test scoring functionality."""

    def test_boxed_extraction(self):
        """Test extraction of boxed answers."""
        text = "Step 1...\nFinal answer: \\boxed{x^2}"
        answer = extract_answer(text)
        self.assertEqual(answer, "x^2")

    def test_simple_numeric_comparison(self):
        """Test symbolic equivalence checking."""
        self.assertTrue(check_equivalence("5", "5"))
        self.assertTrue(check_equivalence("0.5", "1/2"))

    def test_verbal_artifacts_stripped(self):
        """Direction/orientation asides in model output should not break equivalence."""
        ref = r"\omega = \frac{\pi \sigma a^3 B_0}{I}"
        with_artifact = (
            r"\omega = \frac{\pi a^3 \sigma B_0}{I} \text{ (in the } +\hat{\mathbf{z}} "
            r"\text{ direction, or counter-clockwise when viewed from above)}"
        )
        self.assertTrue(
            check_equivalence(with_artifact, ref),
            "Equivalence should hold when only difference is verbal aside",
        )
        self.assertTrue(
            check_equivalence(ref, with_artifact),
            "Symmetric: reference vs answer with artifact",
        )

    def test_verbal_artifacts_general_plain_language(self):
        """Any plain-language aside (space + no LaTeX) in \\text{} or () is stripped."""
        ref = r"v = 3\sqrt{gR}"
        # Prose that never appeared in the keyword list
        with_text = r"v = 3\sqrt{gR} \text{ in SI units }"
        with_paren = r"v = 3\sqrt{gR} (assuming no air resistance)"
        self.assertTrue(check_equivalence(with_text, ref), "\\text{ in SI units } stripped")
        self.assertTrue(check_equivalence(with_paren, ref), "plain ( ... ) stripped")
        # Math-like \text{} and () are kept
        self.assertTrue(check_equivalence(r"k_{\text{eff}} = \frac{k}{2}", r"k_{eff} = \frac{k}{2}"))
        # \dfrac, \tfrac, \cfrac are equivalent to \frac
        self.assertTrue(check_equivalence(r"k_{\mathrm{eff}} = \dfrac{k}{2}", r"k_{\text{eff}} = \frac{k}{2}"))
        self.assertTrue(check_equivalence(r"\omega = \sqrt{\dfrac{3g}{L}}", r"\omega = \sqrt{\frac{3g}{L}}"))

    def test_extraction_fallback(self):
        """Test fallback extraction when no box present."""
        text = "Step 1: Calculate\nStep 2: Simplify\nFinal answer is 42"
        answer = extract_answer(text)
        self.assertIsNotNone(answer)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


class TestMetrics(unittest.TestCase):
    """Test metrics computation."""

    def test_pass_at_k(self):
        """Test pass@k computation."""
        self.assertEqual(MetricsComputer.compute_pass_at_k(5, 5, 1), 1.0)
        self.assertEqual(MetricsComputer.compute_pass_at_k(0, 5, 1), 0.0)

        calc = MetricsComputer.compute_pass_at_k(2, 5, 1)
        self.assertGreater(calc, 0.0)
        self.assertLess(calc, 1.0)

        # 2 correct out of 5, pass@5 → must be 1.0
        self.assertEqual(MetricsComputer.compute_pass_at_k(2, 5, 5), 1.0)

    def test_aggregate_metrics(self):
        """Test aggregate metrics."""
        problems = []
        for i in range(3):
            problem = Problem(id=str(i), problem_latex="test", reference_answers=["answer"])
            samples = [
                Sample(problem_id=str(i), output="", correct=j < i)
                for j in range(5)
            ]
            pr = ProblemResult(problem_id=str(i), problem=problem, samples=samples, num_correct=i)
            problems.append(pr)

        metrics = MetricsComputer.compute_aggregate_metrics(problems, [1, 5])

        self.assertIn(1, metrics)
        self.assertIn(5, metrics)
        self.assertGreater(metrics[5], metrics[1])


# ---------------------------------------------------------------------------
# Config parser
# ---------------------------------------------------------------------------


class TestConfigParser(unittest.TestCase):
    """Test configuration parsing."""

    def test_parse_pass_at_ks(self):
        result = ConfigParser.parse_pass_at_ks("1,5,10")
        self.assertEqual(result, [1, 5, 10])

        result = ConfigParser.parse_pass_at_ks("1, 2, 3")
        self.assertEqual(result, [1, 2, 3])

    def test_invalid_pass_at_ks(self):
        with self.assertRaises(ValueError):
            ConfigParser.parse_pass_at_ks("a,b,c")


# ---------------------------------------------------------------------------
# Reasoning config
# ---------------------------------------------------------------------------


class TestReasoningConfig(unittest.TestCase):
    """Test ReasoningConfig dataclass."""

    def test_defaults(self):
        rc = ReasoningConfig()
        self.assertEqual(rc.effort, "none")
        self.assertFalse(rc.enabled)

    def test_enabled(self):
        rc = ReasoningConfig(effort="high")
        self.assertTrue(rc.enabled)
        self.assertEqual(rc.get_budget_tokens(), 16_000)

    def test_custom_budget(self):
        rc = ReasoningConfig(effort="medium", budget_tokens=8_192)
        self.assertEqual(rc.get_budget_tokens(), 8_192)

    def test_invalid_effort(self):
        with self.assertRaises(ValueError):
            ReasoningConfig(effort="turbo")


# ---------------------------------------------------------------------------
# Model factory & provider selection
# ---------------------------------------------------------------------------


class TestModelFactory(unittest.TestCase):
    """Test get_model factory and provider inference."""

    def test_openai_inferred(self):
        model = get_model("gpt-4")
        self.assertIsInstance(model, OpenAIProvider)

    def test_openai_reasoning_inferred(self):
        for name in ("o1", "o1-mini", "o3-mini", "o3"):
            model = get_model(name)
            self.assertIsInstance(model, OpenAIProvider, msg=name)

    def test_anthropic_inferred(self):
        model = get_model("claude-3-7-sonnet-20250219")
        self.assertIsInstance(model, AnthropicProvider)

    def test_google_inferred(self):
        model = get_model("gemini-2.5-pro")
        self.assertIsInstance(model, GoogleProvider)

    def test_explicit_provider_hint(self):
        model = get_model("my-custom-model", provider="anthropic")
        self.assertIsInstance(model, AnthropicProvider)

    def test_litellm_fallback(self):
        model = get_model("some-unknown-model")
        self.assertIsInstance(model, LiteLLMProvider)

    def test_reasoning_config_passed(self):
        rc = ReasoningConfig(effort="high")
        model = get_model("o3-mini", reasoning=rc)
        self.assertIsInstance(model, OpenAIProvider)
        self.assertTrue(model.reasoning.enabled)
        self.assertEqual(model.reasoning.effort, "high")

    def test_is_openai_reasoning_model(self):
        self.assertTrue(_is_openai_reasoning_model("o1"))
        self.assertTrue(_is_openai_reasoning_model("o3-mini"))
        self.assertTrue(_is_openai_reasoning_model("o1-preview"))
        self.assertTrue(_is_openai_reasoning_model("o4-mini"))
        self.assertFalse(_is_openai_reasoning_model("gpt-4"))
        self.assertFalse(_is_openai_reasoning_model("gpt-5"))
        self.assertFalse(_is_openai_reasoning_model("claude-3"))

    def test_is_gemini_3(self):
        self.assertTrue(_is_gemini_3("gemini-3-flash-preview"))
        self.assertTrue(_is_gemini_3("gemini-3-pro"))
        self.assertFalse(_is_gemini_3("gemini-2.5-pro"))
        self.assertFalse(_is_gemini_3("gemini-2.5-flash"))
        self.assertFalse(_is_gemini_3("gemini-pro"))

    def test_is_openai_gpt5(self):
        """GPT-5 family detection (gpt-5, gpt-5-mini, gpt-5.2, gpt-5.3, etc)."""
        self.assertTrue(_is_openai_gpt5("gpt-5"))
        self.assertTrue(_is_openai_gpt5("gpt-5-mini"))
        self.assertTrue(_is_openai_gpt5("gpt-5-nano"))
        self.assertTrue(_is_openai_gpt5("gpt-5.2"))
        self.assertTrue(_is_openai_gpt5("gpt-5.3"))
        self.assertTrue(_is_openai_gpt5("gpt5-mini"))
        self.assertFalse(_is_openai_gpt5("gpt-4"))
        self.assertFalse(_is_openai_gpt5("gpt-4o"))
        self.assertFalse(_is_openai_gpt5("o3-mini"))
        self.assertFalse(_is_openai_gpt5("claude-3"))

    def test_gpt5_routes_to_openai(self):
        """gpt-5 family should route to OpenAI, not o-series."""
        for name in ("gpt-5", "gpt-5-mini", "gpt-5-nano", "gpt-5.2", "gpt-5.3"):
            model = get_model(name)
            self.assertIsInstance(model, OpenAIProvider, msg=name)

    def test_xhigh_reasoning_effort(self):
        """xhigh reasoning effort should be accepted."""
        rc = ReasoningConfig(effort="xhigh")
        model = get_model("gpt-5.2", reasoning=rc)
        self.assertIsInstance(model, OpenAIProvider)
        self.assertTrue(model.reasoning.enabled)
        self.assertEqual(model.reasoning.effort, "xhigh")

    def test_anthropic_adaptive_model_detection(self):
        """Opus 4.6 should be detected as adaptive thinking model."""
        provider = AnthropicProvider(
            "claude-opus-4-6", reasoning=ReasoningConfig(effort="high")
        )
        self.assertTrue(provider._is_adaptive_model("claude-opus-4-6"))
        self.assertFalse(provider._is_adaptive_model("claude-sonnet-4-5-20250929"))
        self.assertFalse(provider._is_adaptive_model("claude-3-7-sonnet-20250219"))

    def test_google_thinking_level_resolution_flash(self):
        """Gemini 3 Flash supports all levels — no fallback needed."""
        for effort in ("low", "medium", "high"):
            provider = GoogleProvider(
                "gemini-3-flash-preview", reasoning=ReasoningConfig(effort=effort)
            )
            self.assertEqual(provider._resolve_thinking_level(), effort)

    def test_google_thinking_level_resolution_pro_fallback(self):
        """Gemini 3 Pro only supports low/high — medium falls back to high."""
        provider = GoogleProvider(
            "gemini-3-pro", reasoning=ReasoningConfig(effort="medium")
        )
        self.assertEqual(provider._resolve_thinking_level(), "high")

    def test_google_thinking_level_resolution_pro_exact(self):
        """Gemini 3 Pro — low and high pass through directly."""
        for effort in ("low", "high"):
            provider = GoogleProvider(
                "gemini-3-pro", reasoning=ReasoningConfig(effort=effort)
            )
            self.assertEqual(provider._resolve_thinking_level(), effort)


# ---------------------------------------------------------------------------
# Benchmark config
# ---------------------------------------------------------------------------


class TestBenchmarkConfig(unittest.TestCase):
    """Test BenchmarkConfig with reasoning."""

    def test_default_reasoning(self):
        cfg = BenchmarkConfig(model="gpt-4")
        self.assertFalse(cfg.reasoning.enabled)

    def test_reasoning_in_config(self):
        cfg = BenchmarkConfig(
            model="o3-mini",
            reasoning=ReasoningConfig(effort="high"),
        )
        self.assertTrue(cfg.reasoning.enabled)
        self.assertEqual(cfg.reasoning.effort, "high")


# ---------------------------------------------------------------------------
# Provider integration tests (require API keys)
# ---------------------------------------------------------------------------


class TestProviders(unittest.TestCase):
    """Integration tests for provider SDKs.

    These tests call live APIs and are skipped when the corresponding
    API-key environment variable is not set.
    """

    SAMPLE_PROBLEM = (
        r"A mass m=1\,\mathrm{kg} experiences gravity g=9.8\,\mathrm{m/s^2}. "
        r"What is its acceleration?"
    )

    def _run_and_check(self, model: BaseProvider):
        try:
            resp = model.generate(self.SAMPLE_PROBLEM)
        except Exception as exc:
            self.fail(f"Provider call failed: {exc}")

        boxed = extract_answer(resp)
        self.assertIsNotNone(boxed, msg=f"No boxed answer found in response: {resp}")
        self.assertGreater(
            len(resp),
            len(boxed) + 50,
            msg="Response too short; likely no step-by-step reasoning",
        )

    # --- Standard completions ---

    def test_openai_integration(self):
        if not os.getenv("OPENAI_API_KEY"):
            self.skipTest("OPENAI_API_KEY not set")
        model = get_model("gpt-4", provider="openai", max_tokens=4096)
        self._run_and_check(model)

    def test_anthropic_integration(self):
        if not os.getenv("ANTHROPIC_API_KEY"):
            self.skipTest("ANTHROPIC_API_KEY not set")
        model = get_model("claude-sonnet-4-5-20250929", provider="anthropic", max_tokens=4096)
        self._run_and_check(model)

    def test_google_integration(self):
        if not os.getenv("GEMINI_API_KEY"):
            self.skipTest("GEMINI_API_KEY not set")
        model = get_model("gemini-2.5-flash", provider="google", max_tokens=4096)
        self._run_and_check(model)

    def test_litellm_integration(self):
        if not os.getenv("OPENAI_API_KEY"):
            self.skipTest("OPENAI_API_KEY not set (needed for litellm test)")
        model = get_model("gpt-4", provider="litellm", max_tokens=4096)
        self._run_and_check(model)

    # --- Reasoning / extended thinking ---

    def test_openai_reasoning(self):
        if not os.getenv("OPENAI_API_KEY"):
            self.skipTest("OPENAI_API_KEY not set")
        model = get_model(
            "o3-mini",
            provider="openai",
            max_tokens=4096,
            reasoning=ReasoningConfig(effort="low"),
        )
        self._run_and_check(model)

    def test_openai_gpt5_responses_api(self):
        """Test GPT-5 via Responses API with reasoning."""
        if not os.getenv("OPENAI_API_KEY"):
            self.skipTest("OPENAI_API_KEY not set")
        model = get_model(
            "gpt-5",
            provider="openai",
            max_tokens=4096,
            reasoning=ReasoningConfig(effort="medium"),
        )
        self._run_and_check(model)

    def test_openai_gpt5_xhigh_reasoning(self):
        """Test GPT-5.2 with xhigh reasoning effort."""
        if not os.getenv("OPENAI_API_KEY"):
            self.skipTest("OPENAI_API_KEY not set")
        model = get_model(
            "gpt-5.2",
            provider="openai",
            max_tokens=4096,
            reasoning=ReasoningConfig(effort="xhigh"),
        )
        self._run_and_check(model)

    def test_anthropic_thinking(self):
        if not os.getenv("ANTHROPIC_API_KEY"):
            self.skipTest("ANTHROPIC_API_KEY not set")
        model = get_model(
            "claude-sonnet-4-5-20250929",
            provider="anthropic",
            max_tokens=4096,
            reasoning=ReasoningConfig(effort="medium"),
        )
        self._run_and_check(model)

    def test_anthropic_adaptive_thinking(self):
        """Test adaptive thinking for Opus 4.6."""
        if not os.getenv("ANTHROPIC_API_KEY"):
            self.skipTest("ANTHROPIC_API_KEY not set")
        model = get_model(
            "claude-opus-4-6",
            provider="anthropic",
            max_tokens=4096,
            reasoning=ReasoningConfig(effort="high"),
        )
        self._run_and_check(model)

    def test_google_thinking_gemini_25(self):
        """Test thinkingBudget for Gemini 2.5."""
        if not os.getenv("GEMINI_API_KEY"):
            self.skipTest("GEMINI_API_KEY not set")
        model = get_model(
            "gemini-2.5-pro",
            provider="google",
            max_tokens=4096,
            reasoning=ReasoningConfig(effort="high"),
        )
        self._run_and_check(model)

    def test_google_thinking_gemini_3(self):
        """Test thinkingLevel for Gemini 3."""
        if not os.getenv("GEMINI_API_KEY"):
            self.skipTest("GEMINI_API_KEY not set")
        model = get_model(
            "gemini-3-flash-preview",
            provider="google",
            max_tokens=4096,
            reasoning=ReasoningConfig(effort="high"),
        )
        self._run_and_check(model)


if __name__ == "__main__":
    unittest.main()
