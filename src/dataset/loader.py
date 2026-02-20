# Dataset loaders module
"""Dataset loaders for different input formats."""

import json
import os
import re
from pathlib import Path
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

from src.types import Problem


def _extract_all_boxed(content: str) -> List[str]:
    """Extract all \\boxed{...} contents from LaTeX, supporting nested braces.
    Returns list of inner strings in order of appearance.
    """
    out: List[str] = []
    start = 0
    prefix = r"\boxed{"
    while True:
        i = content.find(prefix, start)
        if i < 0:
            break
        begin = i + len(prefix)
        depth = 1
        j = begin
        while j < len(content) and depth > 0:
            if content[j] == "{":
                depth += 1
            elif content[j] == "}":
                depth -= 1
            j += 1
        if depth == 0:
            out.append(content[begin : j - 1].strip())
        start = j
    return out


def parse_includegraphics(latex: str) -> List[str]:
    """Extract image filenames from \\includegraphics in LaTeX.

    Matches \\includegraphics[optional]{filename} and \\includegraphics{filename}.
    Returns list of filenames (no path), in order of appearance.
    """
    pattern = re.compile(
        r"\\includegraphics\s*(?:\[[^\]]*\])?\s*\{([^{}]+)\}",
        re.IGNORECASE,
    )
    return list(dict.fromkeys(m.strip() for m in pattern.findall(latex)))


def resolve_image_paths(problem_dir: Path, filenames: List[str]) -> List[str]:
    """Resolve image filenames under problem_dir to absolute paths. Raises if any missing."""
    resolved: List[str] = []
    for name in filenames:
        p = problem_dir / name
        if not p.exists():
            if not (
                name.endswith(".png")
                or name.endswith(".jpg")
                or name.endswith(".jpeg")
                or name.endswith(".gif")
                or name.endswith(".webp")
            ):
                for ext in (".png", ".jpg", ".jpeg", ".gif", ".webp"):
                    q = problem_dir / (name + ext)
                    if q.exists():
                        p = q
                        break
        if not p.exists():
            raise FileNotFoundError(
                f"Image referenced in problem LaTeX not found: {p} (from \\includegraphics{{{name}}})"
            )
        resolved.append(str(p.resolve()))
    return resolved


class DatasetLoader(ABC):
    """Abstract base class for dataset loaders."""

    @abstractmethod
    def load(self) -> List[Problem]:
        """Load and return a list of problems."""
        pass


class JSONLLoader(DatasetLoader):
    """Load problems from JSONL format."""

    def __init__(self, file_path: str):
        self.file_path = file_path

    def load(self) -> List[Problem]:
        """Load problems from JSONL file."""
        problems = []
        
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"JSONL file not found: {self.file_path}")
        
        with open(self.file_path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                try:
                    data = json.loads(line)
                    ref = data.get("reference_latex", "")
                    problem = Problem(
                        id=str(data.get("id", f"problem_{line_num}")),
                        problem_latex=data.get("problem_latex", ""),
                        reference_answers=[ref] if ref else [],
                    )
                    problems.append(problem)
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON at line {line_num}: {e}")
        
        return problems


class CSVLoader(DatasetLoader):
    """Load problems from CSV format with configurable columns."""

    def __init__(
        self,
        file_path: str,
        problem_col: str = "problem_latex",
        answer_col: str = "reference_latex",
        id_col: Optional[str] = None,
    ):
        self.file_path = file_path
        self.problem_col = problem_col
        self.answer_col = answer_col
        self.id_col = id_col

    def load(self) -> List[Problem]:
        """Load problems from CSV file."""
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("pandas is required for CSV loading. Install with: pip install pandas")
        
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"CSV file not found: {self.file_path}")
        
        df = pd.read_csv(self.file_path)
        
        # Validate columns exist
        if self.problem_col not in df.columns:
            raise ValueError(f"Problem column '{self.problem_col}' not found in CSV. Available: {list(df.columns)}")
        if self.answer_col not in df.columns:
            raise ValueError(f"Answer column '{self.answer_col}' not found in CSV. Available: {list(df.columns)}")
        
        problems = []
        for idx, row in df.iterrows():
            problem_id = str(row[self.id_col]) if self.id_col and self.id_col in df.columns else f"problem_{idx}"
            ref = str(row[self.answer_col]) if row.get(self.answer_col) else ""
            problem = Problem(
                id=problem_id,
                problem_latex=str(row[self.problem_col]),
                reference_answers=[ref] if ref else [],
            )
            problems.append(problem)
        
        return problems


class FolderLoader(DatasetLoader):
    """Load problems from a folder with problem/solution file pairs.

    Supports two layouts:
    - Subfolders: each subdir has problem.tex and solution.tex (or Solution.tex).
      Parses \\includegraphics in problem LaTeX for images; raises if any missing.
      Optional LLM extractor for reference answers (extractor_model).
    - Flat: problem_*.txt and problem_*_solution.txt in one directory.
    """

    def __init__(
        self,
        folder_path: str,
        problem_pattern: str = "problem_*.txt",
        solution_pattern: str = "problem_*_solution.txt",
        extractor_model: Optional[str] = None,
    ):
        self.folder_path = folder_path
        self.problem_pattern = problem_pattern
        self.solution_pattern = solution_pattern
        self.extractor_model = extractor_model

    def load(self) -> List[Problem]:
        """Load problems from folder (subfolder or flat layout)."""
        if not os.path.isdir(self.folder_path):
            raise FileNotFoundError(f"Folder not found: {self.folder_path}")

        path = Path(self.folder_path)
        subdirs_have_tex = any(
            (d / "problem.tex").exists() or (d / "Problem.tex").exists()
            for d in path.iterdir()
            if d.is_dir()
        )
        if subdirs_have_tex:
            return self._load_subfolders(path)
        return self._load_flat(path)

    def _load_subfolders(self, path: Path) -> List[Problem]:
        """Load from folder where each subdir has problem.tex and solution.tex."""
        subdirs = [d for d in path.iterdir() if d.is_dir()]
        problem_dirs: List[Tuple[str, Path, str, str]] = []  # id, dir, problem_latex, solution_latex
        for d in sorted(subdirs):
            problem_tex = d / "problem.tex"
            if not problem_tex.exists():
                problem_tex = d / "Problem.tex"
            solution_tex = d / "solution.tex"
            if not solution_tex.exists():
                solution_tex = d / "Solution.tex"
            if not problem_tex.exists():
                continue
            problem_latex = problem_tex.read_text()
            solution_latex = solution_tex.read_text() if solution_tex.exists() else ""
            problem_dirs.append((d.name, d, problem_latex, solution_latex))

        if not problem_dirs:
            return []

        problems_raw: List[Problem] = []
        for problem_id, problem_dir, problem_latex, solution_latex in problem_dirs:
            filenames = parse_includegraphics(problem_latex)
            image_paths = resolve_image_paths(problem_dir, filenames) if filenames else None
            problems_raw.append(
                Problem(
                    id=problem_id,
                    problem_latex=problem_latex,
                    reference_answers=[],
                    image_paths=image_paths,
                )
            )

        if self.extractor_model is not None:
            from src.extractor import extract_final_answers_batch

            pairs = [(pl, sl) for _, _, pl, sl in problem_dirs]
            refs_list = extract_final_answers_batch(pairs, model=self.extractor_model)
            for i, prob in enumerate(problems_raw):
                prob.reference_answers = refs_list[i] if i < len(refs_list) and refs_list[i] else []
        else:
            for i, (_, _, _, solution_latex) in enumerate(problem_dirs):
                boxed_list = _extract_all_boxed(solution_latex)
                if boxed_list:
                    problems_raw[i].reference_answers = boxed_list
                else:
                    last = solution_latex.strip().split("\n")[-1].strip() if solution_latex else ""
                    problems_raw[i].reference_answers = [last] if last else []

        return problems_raw

    def _load_flat(self, path: Path) -> List[Problem]:
        """Load from flat folder: problem_*.txt and problem_*_solution.txt."""
        problems = []
        for problem_file in sorted(path.glob(self.problem_pattern)):
            problem_id = problem_file.stem.replace("problem_", "")
            problem_latex = problem_file.read_text()
            solution_file = path / f"{problem_file.stem}_solution.txt"
            if not solution_file.exists():
                solution_file = path / problem_file.name.replace(
                    problem_file.stem, f"{problem_file.stem}_solution"
                )
            if solution_file.exists():
                solution_text = solution_file.read_text()
                ref = self._extract_answer(solution_text)
                reference_answers = [ref] if ref else []
            else:
                reference_answers = []
            problems.append(
                Problem(
                    id=problem_id,
                    problem_latex=problem_latex,
                    reference_answers=reference_answers,
                )
            )
        return problems

    def _extract_answer(self, content: str) -> str:
        """Extract final answer from solution file (boxed or last line)."""
        boxed_match = re.search(r"\\boxed\{([^}]+)\}", content)
        if boxed_match:
            return boxed_match.group(1)
        lines = content.strip().split("\n")
        for line in reversed(lines):
            line = line.strip()
            if line and not line.startswith("%"):
                return line
        return content.strip()


def auto_detect_loader(
    path: str,
    csv_problem_col: str = "problem_latex",
    csv_answer_col: str = "reference_latex",
    folder_problem_pattern: str = "problem_*.txt",
    folder_solution_pattern: str = "problem_*_solution.txt",
    folder_extractor_model: Optional[str] = None,
) -> DatasetLoader:
    """Auto-detect the appropriate loader based on path."""
    path_str = str(path).lower()
    if path_str.endswith(".jsonl"):
        return JSONLLoader(path)
    if path_str.endswith(".csv"):
        return CSVLoader(path, csv_problem_col, csv_answer_col)
    if os.path.isdir(path):
        return FolderLoader(
            path,
            folder_problem_pattern,
            folder_solution_pattern,
            extractor_model=folder_extractor_model,
        )
    raise ValueError(f"Cannot auto-detect format for: {path}")
