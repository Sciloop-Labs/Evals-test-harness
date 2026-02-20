"""Utilities for the benchmark runner."""

import json
from typing import List, Dict, Any
from datetime import datetime
from pathlib import Path
from src.types import BenchmarkResult


class OutputFormatter:
    """Formats benchmark results for display and export."""

    @staticmethod
    def format_table_summary(result: BenchmarkResult) -> str:
        """Format a terminal-friendly summary table."""
        lines = []
        lines.append("\n" + "="*80)
        lines.append(f"BENCHMARK REPORT: {result.config.model}")
        lines.append("="*80)
        
        lines.append(f"\nDataset Size: {result.dataset_size}")
        lines.append(f"Samples per Problem: {result.config.num_samples}")
        lines.append(f"Temperature: {result.config.temperature}")
        lines.append(f"Max Tokens: {result.config.max_tokens}")
        
        # Aggregate pass@k
        lines.append(f"\n{'AGGREGATE PASS@K':^80}")
        lines.append("-" * 80)
        
        pass_at_k_header = "| " + " | ".join(f"pass@{k}" for k in result.config.pass_at_ks) + " |"
        lines.append(pass_at_k_header)
        lines.append("-" * 80)
        
        pass_at_k_values = "| " + " | ".join(
            f"{result.aggregate_pass_at_k(k):.4f}".rjust(7) 
            for k in result.config.pass_at_ks
        ) + " |"
        lines.append(pass_at_k_values)
        lines.append("-" * 80)
        
        # Problem details
        lines.append(f"\n{'PROBLEM DETAILS':^80}")
        lines.append("-" * 80)
        lines.append(f"{'ID':<15} {'Correct':<12} {'Total':<12} {'Rate':<10}")
        lines.append("-" * 80)
        
        for pr in result.problem_results[:10]:  # Show first 10
            correct_rate = pr.num_correct / len(pr.samples) if pr.samples else 0
            lines.append(
                f"{pr.problem_id:<15} {pr.num_correct:<12} {len(pr.samples):<12} {correct_rate:<10.2%}"
            )
        
        if len(result.problem_results) > 10:
            lines.append(f"... and {len(result.problem_results) - 10} more problems")
        
        lines.append("=" * 80 + "\n")
        return "\n".join(lines)

    @staticmethod
    def save_json_report(result: BenchmarkResult, output_path: str) -> None:
        """Save complete benchmark result as JSON."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        data = result.to_dict()
        data["timestamp"] = datetime.now().isoformat()
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)


class ConfigParser:
    """Parse and validate configuration."""

    @staticmethod
    def parse_pass_at_ks(pass_at_k_str: str) -> List[int]:
        """Parse pass@k values from comma-separated string."""
        try:
            return [int(k.strip()) for k in pass_at_k_str.split(',') if k.strip()]
        except ValueError:
            raise ValueError(f"Invalid pass@k values: {pass_at_k_str}. Expected comma-separated integers.")

    @staticmethod
    def validate_config(config_dict: Dict) -> Dict:
        """Validate configuration dictionary."""
        required = ['model']
        for req in required:
            if req not in config_dict or not config_dict[req]:
                raise ValueError(f"Missing required config: {req}")
        
        # Validate numeric values
        if 'num_samples' in config_dict:
            if not isinstance(config_dict['num_samples'], int) or config_dict['num_samples'] < 1:
                raise ValueError("num_samples must be a positive integer")
        
        if 'temperature' in config_dict:
            if not isinstance(config_dict['temperature'], (int, float)) or not (0 <= config_dict['temperature'] <= 2):
                raise ValueError("temperature must be between 0 and 2")
        
        if 'max_tokens' in config_dict:
            if not isinstance(config_dict['max_tokens'], int) or config_dict['max_tokens'] < 1:
                raise ValueError("max_tokens must be a positive integer")
        
        return config_dict
