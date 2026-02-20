"""Parallel sampler for generating multiple model outputs."""

import warnings
from typing import List, Optional

from joblib import Parallel, delayed

from src.models import get_model, BaseProvider
from src.types import Problem, ReasoningConfig


def _supports_vision_via_api(provider: BaseProvider) -> bool:
    """Check via LiteLLM API whether the model supports vision. Returns True when unsure."""
    try:
        import litellm
    except ImportError:
        return True
    model = provider.model
    provider_type = type(provider)
    type_name = provider_type.__name__
    if "OpenAI" in type_name:
        litellm_model = f"openai/{model}"
    elif "Anthropic" in type_name:
        litellm_model = f"anthropic/{model}"
    elif "Google" in type_name:
        litellm_model = f"gemini/{model}"
    else:
        litellm_model = model
    try:
        return litellm.supports_vision(model=litellm_model)
    except Exception:
        return True


class Sampler:
    """Generates *n* independent samples per problem.

    If the provider implements :meth:`generate_n`, uses it (one request per problem).
    Otherwise uses joblib to run *n* :meth:`generate` calls per problem.
    Runs all problems in parallel (one task per problem).
    """

    def __init__(
        self,
        model_name: str,
        num_samples: int = 5,
        temperature: float = 1.0,
        max_tokens: int = 2048,
        n_jobs: int = -1,
        provider: Optional[str] = None,
        reasoning: Optional[ReasoningConfig] = None,
    ):
        self.provider: BaseProvider = get_model(
            model_name,
            provider=provider,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning=reasoning,
        )
        self.num_samples = num_samples
        self.n_jobs = n_jobs

    def _samples_for_problem(self, problem: Problem) -> List[str]:
        """Return num_samples outputs for one problem (generate_n if available, else joblib)."""
        try:
            return self._samples_for_problem_impl(problem)
        except Exception as e:
            # Re-raise as RuntimeError so joblib can pickle it across worker processes.
            # SDK exceptions (e.g. openai.APIStatusError) often fail to pickle.
            raise RuntimeError(f"Problem '{problem.id}': {e}") from e

    def _samples_for_problem_impl(self, problem: Problem) -> List[str]:
        image_paths = problem.image_paths if problem.image_paths else None
        if image_paths:
            n = len(image_paths)
            print(f"[debug] Sending {n} image(s) with problem '{problem.id}' to model {self.provider.model}")
            if not _supports_vision_via_api(self.provider):
                warnings.warn(
                    f"Model '{self.provider.model}' does not support images (per API); "
                    "request may fail or images may be ignored.",
                    UserWarning,
                    stacklevel=2,
                )
        if hasattr(self.provider, "generate_n"):
            out = self.provider.generate_n(
                problem.problem_latex,
                image_paths=image_paths,
                n=self.num_samples,
            )
            return out if isinstance(out, list) else [out]
        def _one() -> str:
            try:
                return self.provider.generate(
                    problem.problem_latex,
                    image_paths=image_paths,
                )
            except Exception as e:
                print(f"Error sampling for {problem.id}: {e}")
                return ""
        return list(
            Parallel(n_jobs=self.n_jobs)(
                delayed(_one)() for _ in range(self.num_samples)
            )
        )

    def sample_all(self, problems: List[Problem]) -> List[List[str]]:
        """Generate samples for all problems in parallel (one task per problem)."""
        return list(
            Parallel(n_jobs=self.n_jobs)(
                delayed(self._samples_for_problem)(p) for p in problems
            )
        )

    def sample(self, problem: Problem) -> list[str]:
        """Generate independent samples for *problem* (for single-problem use)."""
        return self._samples_for_problem(problem)
