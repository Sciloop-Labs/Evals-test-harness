# Metrics module

"""Metrics computation for benchmark results."""

from typing import List, Dict
from math import comb
from src.types import ProblemResult, BenchmarkResult


class MetricsComputer:
    """Computes various metrics for benchmark results."""

    @staticmethod
    def compute_pass_at_k(num_correct: int, total_samples: int, k: int) -> float:
        """
        Compute pass@k for a given number of correct samples.
        
        pass@k = 1 - C(n-c, k) / C(n, k)
        
        where:
        - n = total_samples
        - c = num_correct
        - k = number of samples to consider
        """
        if k > total_samples:
            k = total_samples
        
        n = total_samples
        c = num_correct
        
        # If all correct, pass@k = 1
        if c == n:
            return 1.0
        
        # If none correct, pass@k = 0
        if c == 0:
            return 0.0
        
        try:
            numerator = comb(n - c, k)
            denominator = comb(n, k)
            
            if denominator == 0:
                return 0.0
            
            return 1.0 - numerator / denominator
        except Exception:
            return 0.0

    @staticmethod
    def compute_aggregate_metrics(problem_results: List[ProblemResult], pass_at_ks: List[int]) -> Dict[int, float]:
        """
        Compute aggregate pass@k across all problems.
        
        Returns dict mapping k -> aggregate pass@k value
        """
        if not problem_results:
            return {k: 0.0 for k in pass_at_ks}
        
        metrics = {}
        for k in pass_at_ks:
            pass_at_k_values = [pr.pass_at_k(k) for pr in problem_results]
            metrics[k] = sum(pass_at_k_values) / len(pass_at_k_values)
        
        return metrics

    @staticmethod
    def compute_detailed_statistics(problem_results: List[ProblemResult]) -> Dict:
        """Compute detailed statistics for analysis."""
        if not problem_results:
            return {}
        
        correct_counts = [pr.num_correct for pr in problem_results]
        total_samples = [len(pr.samples) for pr in problem_results]
        
        return {
            "total_problems": len(problem_results),
            "correct_problems_100pct": sum(1 for pr in problem_results if pr.num_correct == len(pr.samples)),
            "completely_wrong_problems": sum(1 for pr in problem_results if pr.num_correct == 0),
            "avg_correct_samples": sum(correct_counts) / len(correct_counts) if correct_counts else 0,
            "correct_samples_total": sum(correct_counts),
            "total_samples_generated": sum(total_samples),
        }
