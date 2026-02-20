"""Main CLI entrypoint for the benchmark runner."""

import json
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from src.dataset import load_dataset
from src.dataset.loader import _extract_all_boxed
from src.sampler import Sampler
from src.scorer import check_equivalence, check_equivalence_list
from src.extractor import extract_final_answers_batch
from src.types import (
    BenchmarkConfig,
    BenchmarkResult,
    ProblemResult,
    ReasoningConfig,
    Sample,
)
from src.metrics import MetricsComputer

console = Console()
app = typer.Typer(
    help="Local benchmark runner for physics problems with pass@k metrics.",
)


def format_results_table(result: BenchmarkResult) -> Table:
    """Create a rich table of per-problem results."""
    table = Table(title="Benchmark Results")
    table.add_column("Problem ID", style="cyan")
    table.add_column("Correct", style="green")
    table.add_column("Total", style="magenta")
    table.add_column("Pass Rate", style="yellow")

    for pr in result.problem_results:
        pass_rate = (
            f"{pr.num_correct / len(pr.samples):.1%}"
            if pr.samples
            else "N/A"
        )
        table.add_row(
            pr.problem_id,
            str(pr.num_correct),
            str(len(pr.samples)),
            pass_rate,
        )

    # Summary row
    total_correct = sum(p.num_correct for p in result.problem_results)
    total_samples = sum(len(p.samples) for p in result.problem_results)
    summary_rate = (
        f"{total_correct / total_samples:.1%}" if total_samples > 0 else "N/A"
    )

    table.add_row(
        "[bold]TOTAL[/bold]",
        f"[bold]{total_correct}[/bold]",
        f"[bold]{total_samples}[/bold]",
        f"[bold]{summary_rate}[/bold]",
    )

    return table


@app.command()
def benchmark(
    dataset: str = typer.Argument(
        ..., help="Path to dataset (JSONL, CSV, or folder)"
    ),
    model: str = typer.Option(
        ..., "--model", "-m", help="Model name (e.g. gpt-4, o3-mini, claude-3-7-sonnet-20250219)"
    ),
    provider: Optional[str] = typer.Option(
        None,
        "--provider",
        "-p",
        help="Provider hint: openai, anthropic, google, litellm (auto-detected if omitted)",
    ),
    num_samples: int = typer.Option(
        5, "--num-samples", "-n", help="Samples per problem"
    ),
    pass_at_ks: str = typer.Option(
        "1,5,10", "--pass-at-ks", "-k", help="Comma-separated pass@k values"
    ),
    temperature: float = typer.Option(
        1.0, "--temperature", "-t", help="Sampling temperature"
    ),
    max_tokens: int = typer.Option(
        16384, "--max-tokens", help="Desired visible output tokens (auto-expanded when reasoning is active)"
    ),
    reasoning_effort: str = typer.Option(
        "none",
        "--reasoning-effort",
        "-r",
        help="Reasoning effort: none, low, medium, high, xhigh. "
        "Enables extended thinking for supported models "
        "(OpenAI GPT-5.x/o-series, Anthropic Claude, Google Gemini).",
    ),
    reasoning_budget: Optional[int] = typer.Option(
        None,
        "--reasoning-budget",
        help="Explicit thinking-budget in tokens (overrides --reasoning-effort default).",
    ),
    output_json: Optional[str] = typer.Option(
        None, "--output-json", "-o", help="Save JSON results"
    ),
    extractor_model: Optional[str] = typer.Option(
        "gemini/gemini-2.5-flash",
        "--extractor-model",
        help="Cheap model for extracting final answers (e.g. gemini/gemini-2.5-flash for Google AI Studio). Use 'none' to disable.",
    ),
):
    """Run benchmark on a dataset with optional reasoning / thinking."""

    # --- Parse pass@k values ---
    try:
        pass_at_ks_list = [int(k.strip()) for k in pass_at_ks.split(",")]
    except ValueError:
        console.print("[red]Error: pass-at-ks must be comma-separated integers[/red]")
        raise typer.Exit(1)

    # --- Build reasoning config ---
    try:
        reasoning = ReasoningConfig(
            effort=reasoning_effort,
            budget_tokens=reasoning_budget,
        )
    except ValueError as exc:
        console.print(f"[red]Error: {exc}[/red]")
        raise typer.Exit(1)

    # --- Load dataset ---
    use_extractor = extractor_model is not None and extractor_model.lower() != "none"
    extractor_for_load = extractor_model if use_extractor else None
    console.print(f"[cyan]Loading dataset from {dataset}...[/cyan]")
    try:
        problems = load_dataset(dataset, extractor_model=extractor_for_load)
    except Exception as e:
        console.print(f"[red]Error loading dataset: {e}[/red]")
        raise typer.Exit(1)

    console.print(f"[green]Loaded {len(problems)} problems[/green]")

    # --- Report config ---
    console.print(f"[cyan]Model: {model}[/cyan]")
    if provider:
        console.print(f"[cyan]Provider: {provider}[/cyan]")
    if reasoning.enabled:
        console.print(
            f"[cyan]Reasoning: effort={reasoning.effort}, "
            f"budget={reasoning.get_budget_tokens()} tokens[/cyan]"
        )

    # --- Initialize sampler ---
    sampler = Sampler(
        model_name=model,
        num_samples=num_samples,
        temperature=temperature,
        max_tokens=max_tokens,
        provider=provider,
        reasoning=reasoning,
    )

    # --- Build config record ---
    config = BenchmarkConfig(
        model=model,
        num_samples=num_samples,
        pass_at_ks=pass_at_ks_list,
        temperature=temperature,
        max_tokens=max_tokens,
        provider=provider,
        reasoning=reasoning,
    )

    # --- Run benchmark (all problems in parallel) ---
    console.print("[cyan]Running benchmark (all problems in parallel)...[/cyan]")
    all_outputs: list[list[str]] = sampler.sample_all(problems)

    problem_results: list[ProblemResult] = []
    for problem, outputs in zip(problems, all_outputs):
        samples = [
            Sample(
                problem_id=problem.id,
                output=out,
                correct=False,
            )
            for out in outputs
        ]
        problem_results.append(
            ProblemResult(
                problem_id=problem.id,
                problem=problem,
                samples=samples,
                num_correct=0,
            )
        )

    # --- Extract answers and score (batch LLM when using extractor) ---
    if use_extractor:
        pairs = [
            (pr.problem.problem_latex, s.output)
            for pr in problem_results
            for s in pr.samples
        ]
        console.print("[cyan]Extracting final answers (cheap model)...[/cyan]")
        all_extracted = extract_final_answers_batch(pairs, model=extractor_model)
        idx = 0
        for pr in problem_results:
            n_ref = len(pr.problem.reference_answers)
            for s in pr.samples:
                s.extracted_answers = all_extracted[idx] if idx < len(all_extracted) else []
                # Fallback: extractor often fails on long/noisy model output; use \boxed{} parsing
                if not s.extracted_answers:
                    boxed = _extract_all_boxed(s.output)
                    if boxed:
                        if n_ref == 1:
                            s.extracted_answers = [boxed[-1]]
                        elif len(boxed) <= n_ref:
                            s.extracted_answers = boxed
                        else:
                            s.extracted_answers = boxed[-n_ref:]
                s.correct = check_equivalence_list(s.extracted_answers, pr.problem.reference_answers)
                idx += 1
            pr.num_correct = sum(1 for s in pr.samples if s.correct)
    else:
        for pr in problem_results:
            for s in pr.samples:
                from src.scorer import extract_answer

                single = extract_answer(s.output)
                s.extracted_answers = [single] if single else []
                s.correct = check_equivalence_list(s.extracted_answers, pr.problem.reference_answers)
            pr.num_correct = sum(1 for s in pr.samples if s.correct)

    # --- Assemble results ---
    result = BenchmarkResult(
        config=config,
        problem_results=problem_results,
        dataset_size=len(problems),
    )

    # --- Display table ---
    console.print()
    console.print(format_results_table(result))

    # --- Pass@k metrics ---
    console.print("\n[bold]Pass@k Metrics:[/bold]")
    total_correct = sum(pr.num_correct for pr in problem_results)
    total_samples = sum(len(pr.samples) for pr in problem_results)
    for k in pass_at_ks_list:
        if k > num_samples:
            console.print(f"  pass@{k}: undefined")
        else:
            aggregate = MetricsComputer.compute_aggregate_metrics(problem_results, [k])
            console.print(f"  pass@{k}: {aggregate[k]:.3f}")

    # --- Save JSON ---
    if output_json:
        console.print(f"\n[cyan]Saving results to {output_json}...[/cyan]")
        try:
            with open(output_json, "w") as f:
                json.dump(result.to_dict(), f, indent=2)
            console.print(f"[green]Results saved to {output_json}[/green]")
        except Exception as e:
            console.print(f"[red]Error saving JSON: {e}[/red]")
            raise typer.Exit(1)


def main():
    """Entry point for the CLI application."""
    app()


if __name__ == "__main__":
    app()
