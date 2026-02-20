"""Dataset loading for JSONL, CSV, and folder formats."""

import polars as pl
from pathlib import Path
from typing import List, Optional

from src.dataset.loader import FolderLoader
from src.types import Problem


def load_dataset(
    path: str,
    problem_col: str = "problem_latex",
    answer_col: str = "reference_latex",
    extractor_model: Optional[str] = "gemini/gemini-2.5-flash",
) -> List[Problem]:
    """Load dataset from JSONL, CSV, or folder format.

    Args:
        path: Path to dataset (*.jsonl, *.csv, or folder)
        problem_col: Column name for problems (CSV only)
        answer_col: Column name for answers (CSV only)
        extractor_model: For folder with solution.tex, cheap model to extract
            reference answers (e.g. gemini-2.5-flash). None to skip LLM extraction.

    Returns:
        List of Problem objects
    """
    path_obj = Path(path)

    if str(path_obj).endswith(".jsonl"):
        df = pl.read_ndjson(str(path_obj))
        return [
            Problem(
                id=str(row["id"]),
                problem_latex=str(row.get("problem_latex", "")),
                reference_answers=[str(row["reference_latex"])] if row.get("reference_latex") else [],
            )
            for row in df.iter_rows(named=True)
        ]

    if str(path_obj).endswith(".csv"):
        df = pl.read_csv(str(path_obj))
        return [
            Problem(
                id=str(row.get("id", f"problem_{idx}")),
                problem_latex=str(row[problem_col]),
                reference_answers=[str(row[answer_col])] if row.get(answer_col) and str(row[answer_col]).strip() else [],
            )
            for idx, row in enumerate(df.iter_rows(named=True))
        ]

    if path_obj.is_dir():
        return FolderLoader(
            str(path_obj),
            extractor_model=extractor_model,
        ).load()

    raise ValueError(f"Unsupported format: {path_obj}")
