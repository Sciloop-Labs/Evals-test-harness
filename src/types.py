"""Base types and structures for the benchmark runner."""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


REASONING_EFFORTS = ("none", "low", "medium", "high", "xhigh")

# Default thinking-budget tokens per effort level (used by Anthropic & Google).
# OpenAI reasoning models accept the effort string directly.
THINKING_BUDGET_TOKENS: Dict[str, int] = {
    "low": 1_024,
    "medium": 4_096,
    "high": 16_000,
    "xhigh": 32_000,
}


@dataclass
class ReasoningConfig:
    """Configuration for model reasoning / extended thinking.

    Attributes:
        effort: Reasoning effort level. ``"none"`` disables thinking;
            ``"low"`` / ``"medium"`` / ``"high"`` enable provider-specific
            reasoning (OpenAI ``reasoning_effort``, Anthropic extended
            thinking, Google ``thinking_config``).
        budget_tokens: Explicit thinking-budget override (in tokens).
            When *None* the budget is derived from ``effort`` via
            :data:`THINKING_BUDGET_TOKENS`.
    """

    effort: str = "none"
    budget_tokens: Optional[int] = None

    def __post_init__(self):
        if self.effort not in REASONING_EFFORTS:
            raise ValueError(
                f"Invalid reasoning effort {self.effort!r}; "
                f"choose from {REASONING_EFFORTS}"
            )

    @property
    def enabled(self) -> bool:
        return self.effort != "none"

    def get_budget_tokens(self) -> int:
        """Return the effective thinking-budget in tokens."""
        if self.budget_tokens is not None:
            return self.budget_tokens
        return THINKING_BUDGET_TOKENS.get(self.effort, 4_096)


@dataclass
class Problem:
    """Represents a physics problem."""
    id: str
    problem_latex: str
    reference_answers: List[str]  # Final answer(s); one for single-part, multiple for multi-part.
    image_paths: Optional[List[str]] = None  # Paths from \\includegraphics in problem LaTeX.


@dataclass
class Sample:
    """Represents a model sample for a problem."""
    problem_id: str
    output: str
    correct: bool
    extracted_answers: List[str] = field(default_factory=list)  # Extracted final answer(s).


@dataclass
class ProblemResult:
    """Results for a single problem."""
    problem_id: str
    problem: Problem
    samples: List[Sample]
    num_correct: int

    def pass_at_k(self, k: int) -> float:
        """Compute pass@k for this problem."""
        if k > len(self.samples):
            k = len(self.samples)

        # pass@k = 1 - C(n-c, k) / C(n, k)
        from math import comb

        n = len(self.samples)
        c = self.num_correct

        if c == n:
            return 1.0

        numerator = comb(n - c, k)
        denominator = comb(n, k)

        if denominator == 0:
            return 0.0

        return 1.0 - numerator / denominator


@dataclass
class BenchmarkConfig:
    """Configuration for the benchmark runner."""
    model: str
    num_samples: int = 5
    pass_at_ks: List[int] = None
    temperature: float = 1.0
    max_tokens: int = 2048
    timeout: int = 30
    provider: Optional[str] = None
    reasoning: ReasoningConfig = field(default_factory=ReasoningConfig)

    def __post_init__(self):
        if self.pass_at_ks is None:
            self.pass_at_ks = [1, 5, 10]


@dataclass
class BenchmarkResult:
    """Complete benchmark results."""
    config: BenchmarkConfig
    problem_results: List[ProblemResult]
    dataset_size: int

    def aggregate_pass_at_k(self, k: int) -> float:
        """Compute aggregate pass@k across all problems."""
        if not self.problem_results:
            return 0.0

        return sum(pr.pass_at_k(k) for pr in self.problem_results) / len(self.problem_results)

    @staticmethod
    def _truncate_output(text: str, head: int = 1000, tail: int = 1000) -> str:
        """Keep first *head* and last *tail* characters; elide the middle."""
        if len(text) <= head + tail + 20:
            return text
        return (
            text[:head]
            + f"\n\n... [{len(text) - head - tail} characters truncated] ...\n\n"
            + text[-tail:]
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "config": {
                "model": self.config.model,
                "provider": self.config.provider,
                "num_samples": self.config.num_samples,
                "pass_at_ks": self.config.pass_at_ks,
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
                "reasoning_effort": self.config.reasoning.effort,
                "reasoning_budget_tokens": self.config.reasoning.get_budget_tokens()
                if self.config.reasoning.enabled
                else None,
            },
            "dataset_size": self.dataset_size,
            "aggregate_pass_at_k": {
                k: ("undefined" if k > self.config.num_samples else self.aggregate_pass_at_k(k))
                for k in self.config.pass_at_ks
            },
            "problems": [
                {
                    "id": pr.problem_id,
                    "problem": pr.problem.problem_latex,
                    "reference_answers": pr.problem.reference_answers,
                    "num_correct": pr.num_correct,
                    "total_samples": len(pr.samples),
                    "pass_at_k": {
                        k: ("undefined" if k > len(pr.samples) else pr.pass_at_k(k))
                        for k in self.config.pass_at_ks
                    },
                    "samples": [
                        {
                            "output": self._truncate_output(s.output),
                            "extracted_answers": s.extracted_answers,
                            "correct": s.correct,
                        }
                        for s in pr.samples
                    ],
                }
                for pr in self.problem_results
            ],
        }
