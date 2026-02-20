"""Unified LLM interface with reasoning / extended-thinking support.

Providers
---------
* **OpenAIProvider** – native ``openai`` SDK.
  **GPT-5 family** (``gpt-5``, ``gpt-5-mini``, ``gpt-5-nano``,
  ``gpt-5.2``, ``gpt-5.3``, …) uses the **Responses API**
  (``client.responses.create``) with ``reasoning={"effort": "..."}``
  and ``max_output_tokens``; reasoning effort supports
  ``none``/``low``/``medium``/``high``/``xhigh``.
  **o-series** (``o1``, ``o3-mini``, ``o4-mini``, …) and **standard
  chat models** (``gpt-4o``, ``gpt-4.1``, …) use Chat Completions.
* **AnthropicProvider** – native ``anthropic`` SDK (Messages API);
  supports Claude extended thinking via ``thinking`` blocks.
  Uses **adaptive thinking** (``type: "adaptive"``) for Claude Opus 4.6+
  and **manual thinking** (``type: "enabled"``, ``budget_tokens``) for
  earlier models (Sonnet 4.5, Sonnet 4, Sonnet 3.7, Haiku 4.5, …).
  See `Anthropic extended thinking docs
  <https://platform.claude.com/docs/en/build-with-claude/extended-thinking>`_.
* **GoogleProvider** – prefers the new ``google-genai`` SDK; falls back
  to the legacy ``google-generativeai`` SDK.  For **Gemini 3** models
  uses ``thinkingLevel`` (``"low"``/``"medium"``/``"high"``); for
  **Gemini 2.5** models uses ``thinkingBudget`` (token count).
  See `Gemini thinking docs
  <https://ai.google.dev/gemini-api/docs/thinking>`_.
* **LiteLLMProvider** – uses ``litellm`` as a pass-through backend,
  forwarding provider-specific reasoning parameters.

Use :func:`get_model` to create provider instances.
"""

from __future__ import annotations

import base64
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, List, Optional

from dotenv import load_dotenv

from src.types import ReasoningConfig

load_dotenv()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# o-series models have a *different* API shape: no temperature param,
# max_completion_tokens instead of max_tokens, developer role instead of
# system role.  GPT-5 family (gpt-5, gpt-5-mini, gpt-5-nano) are
# reasoning-capable but use the *standard* chat-completions shape.
_OPENAI_O_SERIES_PREFIXES = ("o1", "o3", "o4")


def _is_openai_o_series(model: str) -> bool:
    """Return *True* if *model* is an OpenAI o-series reasoning model.

    o-series models require special parameter handling (no temperature,
    ``max_completion_tokens``, ``developer`` role).
    """
    m = model.lower().split("/")[-1]  # strip optional "openai/" prefix
    return any(m.startswith(p) for p in _OPENAI_O_SERIES_PREFIXES)


def _is_openai_reasoning_model(model: str) -> bool:
    """Return *True* if *model* is an OpenAI o-series reasoning model.

    Convenience alias kept for backward compatibility / tests.
    """
    return _is_openai_o_series(model)


_OPENAI_GPT5_PREFIXES = ("gpt-5", "gpt5")


def _is_openai_gpt5(model: str) -> bool:
    """Return *True* if *model* is a GPT-5 family model (gpt-5, gpt-5-mini, gpt-5-nano, gpt-5.2, gpt-5.3, …).

    GPT-5 models work best with the Responses API and use ``reasoning``
    dict (``{"effort": "..."}``), ``max_output_tokens``, and ``input``
    instead of the Chat Completions parameters.
    """
    m = model.lower().split("/")[-1]
    return any(m.startswith(p) for p in _OPENAI_GPT5_PREFIXES)


def _is_gemini_3(model: str) -> bool:
    """Return *True* if *model* looks like a Gemini 3 series model."""
    return "gemini-3" in model.lower()


def _format_problem_prompt(problem_latex: str) -> str:
    return (
        "Solve the following physics problem and provide the final answer "
        "in LaTeX format.\n\n"
        f"Problem:\n{problem_latex}\n\n"
        "Requirements:\n"
        "1. Show your work step by step.\n"
        "2. Return ONLY your final answer in a \\boxed{...} environment "
        "at the very end.\n"
        "3. Use proper LaTeX formatting for all mathematical expressions.\n\n"
        "Answer:"
    )


SYSTEM_MESSAGE = "You are an expert physics problem solver."


def _read_image_as_base64(path: str) -> tuple[str, str]:
    """Return (base64_data, mime_type) for the image file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    raw = p.read_bytes()
    b64 = base64.standard_b64encode(raw).decode("ascii")
    suffix = p.suffix.lower()
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }.get(suffix, "image/png")
    return b64, mime


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class BaseProvider(ABC):
    """Common interface shared by every provider.

    ``max_tokens`` represents the desired *visible* output tokens.  Each
    provider's ``generate()`` method is responsible for expanding the
    underlying API limit when thinking / reasoning is enabled so that
    internal reasoning tokens do **not** eat into visible output.
    """

    def __init__(
        self,
        model: str,
        temperature: float = 1.0,
        max_tokens: int = 16_384,
        reasoning: Optional[ReasoningConfig] = None,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning = reasoning or ReasoningConfig()

    @abstractmethod
    def generate(
        self,
        problem_latex: str,
        image_paths: Optional[List[str]] = None,
    ) -> str:  # pragma: no cover
        ...


# ---------------------------------------------------------------------------
# OpenAI  (reasoning_effort works on o-series AND standard chat models)
# ---------------------------------------------------------------------------


class OpenAIProvider(BaseProvider):
    """OpenAI provider with Responses API (GPT-5.x) and Chat Completions (older).

    **GPT-5 family** (``gpt-5``, ``gpt-5-mini``, ``gpt-5-nano``,
    ``gpt-5.2``, ``gpt-5.3``, …):

    * Uses the **Responses API** (``client.responses.create``).
    * ``reasoning={"effort": "..."}`` controls thinking depth
      (``none`` / ``low`` / ``medium`` / ``high`` / ``xhigh``).
    * ``max_output_tokens`` caps reasoning + visible output (128K max).
    * System message sent via ``instructions``.

    **o-series** (``o1``, ``o3-mini``, ``o4-mini``, …):

    * Uses Chat Completions with ``max_completion_tokens`` and ``developer`` role.

    **Standard chat models** (``gpt-4o``, ``gpt-4.1``, …):

    * Uses Chat Completions with ``max_tokens`` and ``system`` role.

    References:
    * https://developers.openai.com/api/docs/guides/reasoning
    * https://developers.openai.com/api/docs/guides/latest-model
    """

    # --- internal helpers ---------------------------------------------------

    def _get_client(self):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "openai package is required for OpenAIProvider. "
                "pip install openai"
            ) from exc
        return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def _build_user_content(self, prompt: str, image_paths: Optional[List[str]] = None) -> Any:
        if not image_paths:
            return prompt
        parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for p in image_paths:
            b64, mime = _read_image_as_base64(p)
            parts.append(
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
            )
        return parts

    def _build_responses_api_content(
        self, prompt: str, image_paths: Optional[List[str]] = None
    ) -> List[dict[str, Any]]:
        """Build content for Responses API (GPT-5.x).

        Uses input_text/input_image types instead of text/image_url.
        """
        parts: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
        for p in (image_paths or []):
            b64, mime = _read_image_as_base64(p)
            parts.append(
                {"type": "input_image", "image_url": f"data:{mime};base64,{b64}"}
            )
        return parts

    # --- Responses API (GPT-5.x) ------------------------------------------

    def _generate_responses_api(
        self, prompt: str, image_paths: Optional[List[str]] = None,
    ) -> str:
        client = self._get_client()
        user_content = self._build_responses_api_content(prompt, image_paths)

        kwargs: dict[str, Any] = {
            "model": self.model,
            "instructions": SYSTEM_MESSAGE,
            "input": [{"role": "user", "content": user_content}],
            # GPT-5.2: max_output_tokens covers reasoning + visible.
            # 128K is the model max; use it so reasoning is never starved.
            "max_output_tokens": max(self.max_tokens, 128_000),
        }

        # Reasoning: effort string (none/low/medium/high/xhigh)
        effort = self.reasoning.effort if self.reasoning.enabled else "medium"
        kwargs["reasoning"] = {"effort": effort}

        if not self.reasoning.enabled:
            kwargs["temperature"] = self.temperature

        response = client.responses.create(**kwargs)
        return response.output_text or ""

    # --- Chat Completions API (o-series & older) ---------------------------

    def _generate_chat_completions(
        self, prompt: str, image_paths: Optional[List[str]] = None,
    ) -> str:
        client = self._get_client()
        user_content = self._build_user_content(prompt, image_paths)
        o_series = _is_openai_o_series(self.model)

        kwargs: dict[str, Any] = {"model": self.model}

        if o_series:
            kwargs["messages"] = [
                {"role": "developer", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": user_content},
            ]
            kwargs["max_completion_tokens"] = max(self.max_tokens, 100_000)
        else:
            kwargs["messages"] = [
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": user_content},
            ]
            kwargs["temperature"] = self.temperature
            kwargs["max_tokens"] = self.max_tokens

        if self.reasoning.enabled:
            kwargs["reasoning_effort"] = self.reasoning.effort

        response = client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""

    # --- public interface ---------------------------------------------------

    def generate(
        self,
        problem_latex: str,
        image_paths: Optional[List[str]] = None,
    ) -> str:
        prompt = _format_problem_prompt(problem_latex)
        if _is_openai_gpt5(self.model):
            return self._generate_responses_api(prompt, image_paths)
        return self._generate_chat_completions(prompt, image_paths)

    def generate_n(
        self,
        problem_latex: str,
        image_paths: Optional[List[str]] = None,
        n: int = 1,
    ) -> List[str]:
        """Generate n completions.

        GPT-5.x and o-series: call generate() n times (Responses API
        and o-series do not support ``n``).
        Standard chat models: use Chat Completions ``n`` parameter.
        """
        if n <= 0:
            return []
        if _is_openai_gpt5(self.model) or _is_openai_o_series(self.model):
            return [self.generate(problem_latex, image_paths) for _ in range(n)]

        client = self._get_client()
        prompt = _format_problem_prompt(problem_latex)
        user_content = self._build_user_content(prompt, image_paths)

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": user_content},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "n": n,
        }
        if self.reasoning.enabled:
            kwargs["reasoning_effort"] = self.reasoning.effort

        response = client.chat.completions.create(**kwargs)
        return [c.message.content or "" for c in response.choices]


# ---------------------------------------------------------------------------
# Anthropic  (extended thinking via ``thinking`` parameter)
# ---------------------------------------------------------------------------


class AnthropicProvider(BaseProvider):
    """Anthropic Messages API with extended-thinking support.

    **Claude Opus 4.6+**: uses *adaptive thinking*
    (``thinking: {"type": "adaptive"}``).  The model dynamically
    allocates thinking budget; no explicit ``budget_tokens`` needed.

    **Earlier models** (Sonnet 4.5, Sonnet 4, Sonnet 3.7, Haiku 4.5,
    Opus 4.5, Opus 4.1, Opus 4): uses *manual thinking*
    (``thinking: {"type": "enabled", "budget_tokens": N}``).

    In both modes:

    * ``temperature`` **must** be 1 when thinking is active.
    * ``budget_tokens`` must be less than ``max_tokens``.
    * The response may contain ``thinking`` / ``redacted_thinking``
      blocks which are skipped — only ``text`` blocks are returned.

    Reference:
    https://platform.claude.com/docs/en/build-with-claude/extended-thinking
    """

    @staticmethod
    def _is_adaptive_model(model: str) -> bool:
        """Return True if the model should use adaptive thinking."""
        m = model.lower()
        # Claude Opus 4.6 and later
        return "opus-4-6" in m or "opus-4.6" in m

    def generate(
        self,
        problem_latex: str,
        image_paths: Optional[List[str]] = None,
    ) -> str:
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise ImportError(
                "anthropic package is required for AnthropicProvider. "
                "pip install anthropic"
            ) from exc

        client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        prompt = _format_problem_prompt(problem_latex)

        user_content: Any = prompt
        if image_paths:
            user_content = [{"type": "text", "text": prompt}]
            for p in image_paths:
                b64, mime = _read_image_as_base64(p)
                user_content.append(
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": mime, "data": b64},
                    }
                )

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": SYSTEM_MESSAGE,
            "messages": [{"role": "user", "content": user_content}],
        }

        if self.reasoning.enabled:
            # Temperature must be 1 when thinking is active
            kwargs["temperature"] = 1.0

            if self._is_adaptive_model(self.model):
                # Opus 4.6+: adaptive thinking (recommended by Anthropic).
                # The model dynamically allocates thinking budget; we just
                # need max_tokens large enough for thinking + visible output.
                kwargs["thinking"] = {"type": "adaptive"}
                kwargs["max_tokens"] = max(self.max_tokens, 128_000)
            else:
                # Earlier models: manual thinking with explicit budget
                budget = self.reasoning.get_budget_tokens()
                kwargs["thinking"] = {
                    "type": "enabled",
                    "budget_tokens": budget,
                }
                # max_tokens covers thinking + visible; ensure the visible
                # portion is not squeezed by the thinking budget.
                kwargs["max_tokens"] = max(self.max_tokens, budget + self.max_tokens)
        else:
            kwargs["temperature"] = self.temperature

        # Use streaming when max_tokens is high (SDK requires it for
        # operations estimated to take > 10 minutes).
        _STREAM_THRESHOLD = 20_000
        if kwargs.get("max_tokens", 0) > _STREAM_THRESHOLD:
            text_parts: list[str] = []
            with client.messages.stream(**kwargs) as stream:
                for event in stream:
                    if hasattr(event, "type") and event.type == "content_block_delta":
                        delta = getattr(event, "delta", None)
                        if delta and getattr(delta, "type", None) == "text_delta":
                            text_parts.append(delta.text)
            return "".join(text_parts) if text_parts else ""

        message = client.messages.create(**kwargs)

        # Extract only text blocks (skip thinking / redacted_thinking)
        text_parts: list[str] = []
        for block in message.content:
            if getattr(block, "type", None) == "text":
                text_parts.append(block.text)

        return "\n".join(text_parts) if text_parts else str(message.content)


# ---------------------------------------------------------------------------
# Google  (Gemini 3: thinkingLevel, Gemini 2.5: thinkingBudget)
# ---------------------------------------------------------------------------


class GoogleProvider(BaseProvider):
    """Google Generative AI with thinking support.

    Prefers the new ``google-genai`` SDK; falls back to the legacy
    ``google-generativeai`` SDK.

    **Gemini 3** models use ``thinkingLevel``.  Not every Gemini 3 model
    supports every level:

    * Gemini 3 Flash: ``"minimal"`` / ``"low"`` / ``"medium"`` / ``"high"``
    * Gemini 3 Pro: ``"low"`` / ``"high"`` only

    When the requested effort is not supported by the specific model, the
    provider automatically falls back to the **highest available** level.

    **Gemini 2.5** models use ``thinkingBudget`` (an integer token count)
    which supports all effort levels via the budget mapping.

    Reference: https://ai.google.dev/gemini-api/docs/thinking
    """

    # Supported thinkingLevel values per Gemini 3 sub-family
    _GEMINI_3_PRO_LEVELS = ("low", "high")
    _GEMINI_3_FLASH_LEVELS = ("minimal", "low", "medium", "high")

    def _resolve_thinking_level(self) -> str:
        """Map the user's effort to a supported Gemini 3 thinkingLevel.

        If the exact level is supported, use it.  Otherwise fall back to
        the highest supported level for the model.
        """
        effort = self.reasoning.effort
        m = self.model.lower()

        if "pro" in m:
            supported = self._GEMINI_3_PRO_LEVELS
        else:
            # Flash and other Gemini 3 variants
            supported = self._GEMINI_3_FLASH_LEVELS

        if effort in supported:
            return effort
        # Fall back to highest available
        return supported[-1]

    def generate(
        self,
        problem_latex: str,
        image_paths: Optional[List[str]] = None,
    ) -> str:
        prompt = _format_problem_prompt(problem_latex)

        try:
            return self._generate_new_sdk(prompt, image_paths)
        except ImportError:
            pass

        try:
            return self._generate_legacy_sdk(prompt, image_paths)
        except ImportError as exc:
            raise ImportError(
                "A Google AI SDK is required for GoogleProvider. Install "
                "the recommended SDK:  pip install google-genai  "
                "(or legacy:  pip install google-generativeai)"
            ) from exc

    # -- new google-genai SDK (recommended) ---------------------------------

    def _generate_new_sdk(
        self,
        prompt: str,
        image_paths: Optional[List[str]] = None,
    ) -> str:
        from google import genai  # type: ignore[import-untyped]
        from google.genai import types  # type: ignore[import-untyped]

        api_key = os.getenv("GEMINI_API_KEY")
        client = genai.Client(api_key=api_key)

        thinking_cfg = None
        # Gemini: max_output_tokens covers thinking + visible output.
        # When thinking is active, expand to 65536 (Gemini 2.5/3 max)
        # so reasoning tokens don't squeeze visible output.
        effective_max = self.max_tokens
        if self.reasoning.enabled:
            if _is_gemini_3(self.model):
                level = self._resolve_thinking_level()
                thinking_cfg = types.ThinkingConfig(thinking_level=level)
            else:
                budget = self.reasoning.get_budget_tokens()
                thinking_cfg = types.ThinkingConfig(
                    thinking_budget=budget,
                )
            effective_max = max(self.max_tokens, 65_536)

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_MESSAGE,
            temperature=self.temperature,
            max_output_tokens=effective_max,
            thinking_config=thinking_cfg,
        )

        contents: Any = prompt
        if image_paths:
            parts: List[Any] = [types.Part.from_text(text=prompt)]
            for p in image_paths:
                b64, mime = _read_image_as_base64(p)
                parts.append(
                    types.Part.from_bytes(data=base64.standard_b64decode(b64), mime_type=mime)
                )
            contents = parts

        response = client.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )
        return response.text

    # -- legacy google-generativeai SDK (fallback) --------------------------

    def _generate_legacy_sdk(
        self,
        prompt: str,
        image_paths: Optional[List[str]] = None,
    ) -> str:
        import google.generativeai as genai  # type: ignore[import-untyped]

        api_key = os.getenv("GEMINI_API_KEY")
        if api_key:
            genai.configure(api_key=api_key)

        effective_max = self.max_tokens
        if self.reasoning.enabled:
            budget = self.reasoning.get_budget_tokens()
            effective_max = max(self.max_tokens, 65_536)
        gen_config: dict[str, Any] = {
            "temperature": self.temperature,
            "max_output_tokens": effective_max,
        }

        if self.reasoning.enabled:
            gen_config["thinking_config"] = {"thinking_budget": budget}

        model = genai.GenerativeModel(
            self.model,
            system_instruction=SYSTEM_MESSAGE,
        )
        contents: Any = prompt
        if image_paths:
            parts: List[Any] = [{"text": prompt}]
            for p in image_paths:
                b64, mime = _read_image_as_base64(p)
                parts.append(
                    {
                        "inline_data": {
                            "mime_type": mime,
                            "data": base64.standard_b64decode(b64),
                        }
                    }
                )
            contents = [{"parts": parts}]
        response = model.generate_content(contents, generation_config=gen_config)
        return response.text


# ---------------------------------------------------------------------------
# LiteLLM  (pass-through with reasoning parameter forwarding)
# ---------------------------------------------------------------------------


class LiteLLMProvider(BaseProvider):
    """Unified back-end via ``litellm`` with reasoning pass-through.

    Automatically forwards provider-specific reasoning parameters:

    * OpenAI models → ``reasoning_effort``
    * Anthropic thinking → ``thinking`` dict
    * Other providers → best-effort forwarding
    """

    def generate(
        self,
        problem_latex: str,
        image_paths: Optional[List[str]] = None,
    ) -> str:
        try:
            import litellm
        except ImportError as exc:
            raise ImportError(
                "litellm package is required for LiteLLMProvider. "
                "pip install litellm"
            ) from exc

        prompt = _format_problem_prompt(problem_latex)
        o_series = _is_openai_o_series(self.model)
        gpt5 = _is_openai_gpt5(self.model)
        is_openai = o_series or gpt5 or self.model.lower().startswith("gpt")
        is_claude = "claude" in self.model.lower()

        # GPT-5.x: delegate to the native OpenAI provider (Responses API)
        # since litellm may not support the Responses API yet.
        if gpt5:
            provider = OpenAIProvider(self.model, self.temperature, self.max_tokens, self.reasoning)
            return provider.generate(problem_latex, image_paths)

        user_content: Any = prompt
        if image_paths:
            user_content = [{"type": "text", "text": prompt}]
            for p in image_paths:
                b64, mime = _read_image_as_base64(p)
                user_content.append(
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
                )

        kwargs: dict[str, Any] = {
            "model": self.model,
            "timeout": 60,
        }

        if o_series:
            kwargs["messages"] = [{"role": "user", "content": user_content}]
            kwargs["max_completion_tokens"] = max(self.max_tokens, 100_000)
        elif self.reasoning.enabled and is_claude:
            budget = self.reasoning.get_budget_tokens()
            kwargs["messages"] = [{"role": "user", "content": user_content}]
            kwargs["thinking"] = {"type": "enabled", "budget_tokens": budget}
            kwargs["temperature"] = 1.0
            kwargs["max_tokens"] = max(self.max_tokens, budget + self.max_tokens)
        else:
            kwargs["messages"] = [
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": user_content},
            ]
            kwargs["temperature"] = self.temperature
            kwargs["max_tokens"] = self.max_tokens

        if self.reasoning.enabled and (is_openai or o_series):
            kwargs["reasoning_effort"] = self.reasoning.effort

        response = litellm.completion(**kwargs)

        try:
            return response.choices[0].message.content
        except Exception:
            return str(response)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_PROVIDER_MAP = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "google": GoogleProvider,
    "gemini": GoogleProvider,
    "litellm": LiteLLMProvider,
}


def get_model(
    model_name: str,
    provider: Optional[str] = None,
    temperature: float = 1.0,
    max_tokens: int = 16_384,
    reasoning: Optional[ReasoningConfig] = None,
) -> BaseProvider:
    """Create a provider instance for *model_name*.

    Parameters
    ----------
    model_name:
        Model identifier, e.g. ``"gpt-4"``, ``"o3-mini"``, ``"gpt-5"``,
        ``"claude-sonnet-4-5"``, ``"gemini-3-flash-preview"``.
    provider:
        Explicit provider hint (``"openai"``, ``"anthropic"``,
        ``"google"`` / ``"gemini"``, ``"litellm"``).  When *None* the
        provider is inferred from the model name.
    temperature:
        Sampling temperature (ignored for o-series reasoning models).
    max_tokens:
        Maximum response tokens.
    reasoning:
        Optional :class:`ReasoningConfig` for thinking / reasoning.
    """
    hint = (provider or "").lower()
    name_lower = model_name.lower()

    # Explicit provider hint
    if hint and hint in _PROVIDER_MAP:
        return _PROVIDER_MAP[hint](model_name, temperature, max_tokens, reasoning)

    # Infer from model name
    if name_lower.startswith("gpt") or _is_openai_o_series(model_name):
        return OpenAIProvider(model_name, temperature, max_tokens, reasoning)

    if "claude" in name_lower:
        return AnthropicProvider(model_name, temperature, max_tokens, reasoning)

    if any(k in name_lower for k in ("gemini", "palm")):
        return GoogleProvider(model_name, temperature, max_tokens, reasoning)

    # Default: litellm (supports 100+ providers)
    return LiteLLMProvider(model_name, temperature, max_tokens, reasoning)
