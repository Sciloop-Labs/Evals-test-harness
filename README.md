# Physics Problem Benchmark Runner

Evaluate frontier LLMs on physics problems using pass@k metrics. Supports OpenAI (including GPT-5.x via the Responses API), Anthropic, and Google models with configurable reasoning effort.

## Quick Start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="your-key"       # and/or ANTHROPIC_API_KEY, GEMINI_API_KEY or add in the env file in the project directory

python benchmark.py examples/sample_physics.jsonl -m gpt-5.2 -n 5 -r high -o results.json
```

## Frontier Benchmark

Compare the three leading frontier models (Claude Opus 4.6, GPT 5.3, Gemini 3.1 Pro) with maximum reasoning in a single run. The `frontier_benchmark.py` script uses n=10 samples per problem and reports pass@1, pass@5, and pass@10 for each model.

**Models and reasoning:**
- **Claude Opus 4.6** — `high` (adaptive thinking)
- **GPT 5.3** — `xhigh` (extended thinking)
- **Gemini 3.1 Pro** — `high`

```bash
# Default dataset (examples/folder_eval)
python frontier_benchmark.py

# Custom dataset
python frontier_benchmark.py path/to/your/dataset

# Custom output directory for per-model JSON files
python frontier_benchmark.py -o my_results

# Skip saving per-model JSON (results only in terminal)
python frontier_benchmark.py --no-save
```

Requires `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and `GEMINI_API_KEY`. Per-model results are saved under `frontier_results/` by default.

## Model Providers

| Provider | SDK | Example Models | API | Reasoning |
|---|---|---|---|---|
| **OpenAI (GPT-5.x)** | `openai` | `gpt-5`, `gpt-5-mini`, `gpt-5-nano`, `gpt-5.2`, `gpt-5.3` | **Responses API** | `reasoning={"effort": "..."}` (supports `xhigh`) |
| **OpenAI (o-series)** | `openai` | `o1`, `o3-mini`, `o4-mini` | Chat Completions | `reasoning_effort` |
| **OpenAI (standard)** | `openai` | `gpt-4o`, `gpt-4.1` | Chat Completions | `reasoning_effort` |
| **Anthropic** | `anthropic` | `claude-sonnet-4-5`, `claude-opus-4-6`, `claude-haiku-4-5` | Messages | `thinking` blocks (budget or adaptive) |
| **Google** | `google-genai` | `gemini-3-flash`, `gemini-3-pro`, `gemini-2.5-pro` | Generate Content | `thinkingLevel` / `thinkingBudget` |
| **LiteLLM** | `litellm` | Any litellm-supported model | Pass-through | Pass-through (GPT-5.x delegates to native Responses API) |

The provider is auto-detected from the model name, or set explicitly with `--provider` / `-p`.

## Reasoning & Extended Thinking

Enable reasoning with `--reasoning-effort` (`-r`): `low`, `medium`, `high`, or `xhigh`.

```bash
python benchmark.py data.jsonl -m gpt-5.2 -r xhigh             # GPT-5.2 via Responses API (max reasoning)
python benchmark.py data.jsonl -m gpt-5-mini -r medium          # GPT-5-mini via Responses API
python benchmark.py data.jsonl -m o3-mini -r high               # o-series via Chat Completions
python benchmark.py data.jsonl -m gpt-4.1 -r medium             # Standard GPT via Chat Completions
python benchmark.py data.jsonl -m claude-sonnet-4-5 -r high     # Anthropic extended thinking
python benchmark.py data.jsonl -m claude-opus-4-6 -r high       # Opus 4.6 uses adaptive thinking
python benchmark.py data.jsonl -m gemini-3-flash-preview -r medium  # Gemini thinkingLevel
python benchmark.py data.jsonl -m gemini-2.5-pro -r high --reasoning-budget 32000  # Custom budget
```

### How effort maps per provider

| `-r` | OpenAI GPT-5.x | OpenAI o-series / standard | Anthropic (manual) | Anthropic (Opus 4.6+) | Gemini 3 Flash | Gemini 3 Pro | Gemini 2.5 |
|---|---|---|---|---|---|---|---|
| `low` | `"low"` | `"low"` | 1024 tokens | adaptive | `"low"` | `"low"` | 1024 tokens |
| `medium` | `"medium"` | `"medium"` | 4096 tokens | adaptive | `"medium"` | `"high"` (fallback) | 4096 tokens |
| `high` | `"high"` | `"high"` | 16000 tokens | adaptive | `"high"` | `"high"` | 16000 tokens |
| `xhigh` | `"xhigh"` | `"xhigh"` | 32000 tokens | adaptive | `"high"` (fallback) | `"high"` (fallback) | 32000 tokens |

If the requested level isn't supported by a model, the harness falls back to the highest available level. Override the default token budget with `--reasoning-budget N`.

**Provider-specific notes:**

- **OpenAI GPT-5.x** (`gpt-5`, `gpt-5-mini`, `gpt-5-nano`, `gpt-5.2`, `gpt-5.3`): uses the **Responses API** (`client.responses.create`) with `reasoning={"effort": "..."}` and `max_output_tokens`. Token envelope auto-expands to 128K (model max) so reasoning never starves visible output. Supports `xhigh` effort for maximum reasoning depth.
- **OpenAI o-series** (`o1`, `o3-mini`, `o4-mini`): uses Chat Completions with `max_completion_tokens` (auto-expanded to 100K), `developer` role, no temperature.
- **OpenAI standard** (`gpt-4o`, `gpt-4.1`): uses Chat Completions with `reasoning_effort` and standard parameters.
- **Anthropic**: temperature is forced to `1` when thinking is active (API requirement). Opus 4.6+ uses adaptive thinking where the model controls depth. Streaming is used automatically for large token envelopes.
- **Google Gemini 3 Pro**: only supports `low` and `high` thinking levels; `medium`/`xhigh` fall back to `high`.
 
  
## Dataset Formats

The harness auto-detects format by path: `.jsonl` → JSONL, `.csv` → CSV, directory → folder. Reference answers are stored as a list (one string for single-part, multiple for multi-part).

### JSONL

One JSON object per line; fields `id`, `problem_latex`, and `reference_latex`.

```json
{"id": "1", "problem_latex": "problem text", "reference_latex": "answer"}
{"id": "2", "problem_latex": "problem text", "reference_latex": "answer"}
```

**Example:**

```bash
python benchmark.py examples/sample_physics.jsonl -m gpt-5.2 -n 3 -r high -o results.json
```

### CSV

Columns: `id`, `problem_latex`, `reference_latex` (CLI uses these names; the API supports custom columns).

```csv
id,problem_latex,reference_latex
1,"problem text","answer"
```

**Example:**

```bash
python benchmark.py path/to/problems.csv -m gpt-5-mini -n 3 -r medium -o results.csv.json
```

*(If your CSV uses different column names, call `load_dataset(path, problem_col="...", answer_col="...")` in code.)*

### Folder

Two layouts are supported:

**Flat:** `problem_*.txt` and `problem_*_solution.txt` in one directory. The first `\boxed{...}` or last non-empty line in the solution file is used as the reference answer.

**Subfolders (recommended):** Each subfolder contains `problem.tex` and `solution.tex` (or `Solution.tex`). When loading a folder in this layout:

- **Final answers:** With the extractor (default), a cheap LLM is called once with all (problem, solution) pairs and returns a nested array of final answers (one list per problem; multiple items for multi-part). Use `--extractor-model gemini/gemini-2.5-flash` (default; uses Google AI Studio with `GEMINI_API_KEY`) or `none` to disable; when disabled, the first `\boxed{...}` or last non-empty line per solution is used instead.
- **Images:** Only filenames from `\includegraphics{...}` in the *problem* LaTeX are used. Paths are resolved relative to each problem’s folder. If a referenced image file is missing, loading raises an error.

**Example (subfolders with extractor; needs `GEMINI_API_KEY`):**

```bash
python benchmark.py examples/problems -m gpt-5.2 -n 2 -r high -o results.json
```

**Example (subfolders without extractor; reference from first `\boxed{...}` per solution):**

```bash
python benchmark.py examples/problems -m gpt-5-mini -n 2 -r medium --extractor-model none -o results.json
```

## CLI Reference

```
python benchmark.py DATASET [OPTIONS]
```

| Flag | Short | Default | Description |
|---|---|---|---|
| `--model` | `-m` | *required* | Model name (e.g. `gpt-5.2`, `gpt-5-mini`, `o3-mini`, `claude-sonnet-4-5`) |
| `--provider` | `-p` | auto | Provider hint: `openai`, `anthropic`, `google`, `litellm` |
| `--num-samples` | `-n` | 5 | Samples per problem |
| `--pass-at-ks` | `-k` | `1,5,10` | Comma-separated pass@k values |
| `--temperature` | `-t` | 1.0 | Sampling temperature |
| `--max-tokens` | | 16384 | Desired visible output tokens (auto-expanded when reasoning is active) |
| `--reasoning-effort` | `-r` | `none` | `none`, `low`, `medium`, `high`, `xhigh` |
| `--reasoning-budget` | | | Explicit thinking-budget in tokens (overrides `-r` default) |
| `--output-json` | `-o` | | Save results to JSON file |
| `--extractor-model` | | `gemini/gemini-2.5-flash` | Cheap model for extraction (use `gemini/` prefix for Google AI Studio API key); use `none` to disable |

## Scoring

When using the extractor model (folder layout with solutions), final answers are extracted from both reference solutions and model outputs via a cheap LLM in batch; multi-part problems yield a list of answers per problem. When the extractor is disabled, a single answer is taken from `\boxed{...}` or the last non-empty line. In both cases, answers are compared to the reference using:

1. **LaTeX normalization** -- strips `\text{}`, `\mathrm{}`, `\left`/`\right`, `$` delimiters, spacing commands, and display-math wrappers
2. **Symbolic equivalence** -- `sympy.parsing.latex.parse_latex` followed by `simplify(a - b) == 0`; falls back to manual LaTeX-to-SymPy conversion (`\frac`, `\sqrt`, Greek letters)
3. **String fallback** -- whitespace-normalized string comparison when symbolic parsing fails
4. **Equation handling** -- if a reference is an equation (e.g. `k_{\text{eff}} = \frac{k}{2}`), both the full form and the RHS are compared against the model answer

## Pass@k Metric

pass@k = 1 - C(n-c, k) / C(n, k), where n = total samples, c = correct samples.

Represents the probability that at least one of k randomly selected samples is correct.

## Output

Terminal output shows a Rich table with per-problem results and aggregate pass@k. Use `--output-json` to save full results including every sample and extracted answer. Long model outputs (common with high reasoning effort) are truncated in the JSON to the first and last 1000 characters for readability; scoring uses the full untruncated output.

<details>
<summary>Example JSON output</summary>

```json
{
  "config": {
    "model": "gpt-5.2",
    "provider": null,
    "num_samples": 5,
    "pass_at_ks": [1, 5, 10],
    "temperature": 1.0,
    "max_tokens": 16384,
    "reasoning_effort": "xhigh",
    "reasoning_budget_tokens": 32000
  },
  "dataset_size": 10,
  "aggregate_pass_at_k": { "1": 0.6, "5": 0.84, "10": 0.92 },
  "problems": [
    {
      "id": "1",
      "problem": "problem LaTeX...",
      "reference_answers": ["..."],
      "num_correct": 2,
      "total_samples": 5,
      "pass_at_k": { "1": 0.4, "5": 0.96, "10": 1.0 },
      "samples": [{ "output": "first 1000 chars... [truncated] ...last 1000 chars", "extracted_answers": ["..."], "correct": true }]
    }
  ]
}
```

</details>

## Project Structure

```
benchmark.py         Entry point (run: python benchmark.py DATASET ...)
frontier_benchmark.py  Run Claude Opus 4.6, GPT 5.3, Gemini 3.1 Pro with max reasoning
src/
  __main__.py        CLI entrypoint
  types.py           Core data types (Problem, Sample, ReasoningConfig, ...)
  models/            Provider wrappers (OpenAI, Anthropic, Google, LiteLLM)
  dataset/           Loaders (JSONL, CSV, folder)
  sampler/           Parallel multi-sample generation (joblib)
  scorer/            Answer extraction and symbolic equivalence
  metrics/           Pass@k computation
  utils/             Output formatting
examples/            Sample datasets
```

## Extending

Add a provider by subclassing `BaseProvider`:

```python
class MyProvider(BaseProvider):
    def generate(self, problem_latex: str) -> str:
        # self.model, self.temperature, self.max_tokens, self.reasoning
        ...
```

Register in `_PROVIDER_MAP` and add detection logic in `get_model()`.

## License

MIT
