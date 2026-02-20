"""Light LLM-based extraction of final answers from (problem, solution) pairs.

Uses a cheap model in batch: one call with all pairs returns a nested array
of final answers (one list per problem; multiple items for multi-part).
"""

from __future__ import annotations

import json
import os
from typing import List, Tuple

# Default cheap model for extraction (litellm: gemini/ prefix = Google AI Studio / GEMINI_API_KEY)
DEFAULT_EXTRACTOR_MODEL = "gemini/gemini-2.5-flash"


def _build_batch_prompt(pairs: List[Tuple[str, str]]) -> str:
    """Build a single prompt containing all (problem, solution) pairs."""
    lines = [
        "You are an answer extractor. For each (problem, solution) pair below, output the final answer(s) that the solution gives.",
        "",
        "Rules:",
        "- The \"solution\" may be long (reasoning, scratch work, step-by-step). Extract only the final answer(s) the solution concludes with.",
        "- Prefer content inside \\boxed{...} when present; there may be several (e.g. one per part). Use them in order as the final answers. If there is a single \\boxed{...} at the end, that is the one final answer.",
        "- Match the number of answers to what the problem asks: one part → one string; multiple parts (e.g. (a)(b)(c)) → one string per part, in order.",
        "- Preserve LaTeX exactly (including \\frac, \\sqrt, \\theta, etc.). Do not simplify or rewrite.",
        "- If no clear final answer can be found, return an empty array [] for that pair.",
        "",
        "Output format: a single JSON array of arrays. Outer array has one inner array per pair, in the same order as the pairs. Each inner array is a list of final-answer strings (LaTeX or plain). No explanation, no markdown—only the JSON.",
        "",
        "Example: for 3 pairs where pair 1 has one answer, pair 2 has two answers, pair 3 has none:",
        '[[ "\\\\theta = \\\\arctan(\\\\mu_s)" ], [ "\\\\omega = \\\\sqrt{\\\\frac{3g}{L}}", "\\\\alpha = \\\\frac{3g}{2L}" ], []]',
        "",
    ]
    for i, (problem, solution) in enumerate(pairs, 1):
        lines.append(f"--- Pair {i} ---")
        lines.append("Problem:")
        lines.append(problem)
        lines.append("Solution (extract final answer(s) only):")
        # Truncate very long solutions so we don't blow context and lose the end
        max_solution_chars = 24_000
        if len(solution) > max_solution_chars:
            solution = (
                solution[: max_solution_chars // 2]
                + "\n\n... [middle truncated] ...\n\n"
                + solution[-max_solution_chars // 2 :]
            )
        lines.append(solution)
        lines.append("")
    lines.append("JSON array of arrays (one inner array per pair, same order):")
    return "\n".join(lines)


def extract_final_answers_batch(
    pairs: List[Tuple[str, str]],
    model: str = DEFAULT_EXTRACTOR_MODEL,
    max_tokens: int = 4096,
) -> List[List[str]]:
    """Call a cheap LLM with all (problem, solution) pairs; return nested list of final answers.

    Args:
        pairs: List of (problem_latex, solution_text) for each item.
        model: Model to use (e.g. gemini-2.5-flash). Must accept a single user message.
        max_tokens: Max response tokens.

    Returns:
        List of lists: result[i] is the list of final answer strings for pairs[i].
        On parse failure or empty, result[i] is [].
    """
    if not pairs:
        return []

    try:
        import litellm
    except ImportError as exc:
        raise ImportError(
            "litellm is required for LLM-based answer extraction. pip install litellm"
        ) from exc

    prompt = _build_batch_prompt(pairs)
    response = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        timeout=120,
    )
    text = response.choices[0].message.content or ""

    # Parse JSON: expect top-level array of arrays
    text = text.strip()
    # Allow markdown code block
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        end = next((i for i, L in enumerate(lines) if L.strip() == "```"), len(lines))
        text = "\n".join(lines[:end])
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # Fallback: treat as single list per pair (one big list) if lengths match
        return [[] for _ in pairs]

    if not isinstance(parsed, list):
        return [[] for _ in pairs]

    out: List[List[str]] = []
    for i, item in enumerate(parsed):
        if i >= len(pairs):
            break
        if isinstance(item, list):
            out.append([str(x).strip() for x in item if x is not None and str(x).strip()])
        elif item is not None and str(item).strip():
            out.append([str(item).strip()])
        else:
            out.append([])
    # Pad if we got fewer than len(pairs)
    while len(out) < len(pairs):
        out.append([])
    return out[: len(pairs)]
