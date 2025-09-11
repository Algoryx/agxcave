"""
Utility functions for AGX Cave benchmarking and evaluation.

This module provides helper functions for:
1. Saving and loading evaluation results
2. Generating reports and visualizations
3. Integration with existing AGX Cave workflows
4. Data format conversions
"""

import json
import numpy as np
from pathlib import Path
from typing import Union, Any
from datetime import datetime


def save_results(results: dict, filepath: str, include_timestamp: bool = True):
    """
    Save evaluation results to JSON file with metadata.
    
    Args:
        results: Results dictionary from evaluation
        filepath: Path to save file
        include_timestamp: Whether to add timestamp to filename
    """
    filepath = Path(filepath)
    
    # Add timestamp to filename if requested
    if include_timestamp:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = filepath.stem
        suffix = filepath.suffix
        filepath = filepath.parent / f"{stem}_{timestamp}{suffix}"
    
    # Ensure directory exists
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    # Add metadata
    save_data = {
        'results': results,
        'metadata': {
            'saved_at': datetime.now().isoformat(),
            'agxcave_version': get_agxcave_version(),
            'numpy_version': np.__version__
        }
    }
    
    # Save with proper formatting
    with open(filepath, 'w') as f:
        json.dump(save_data, f, indent=2, default=convert_numpy_types)
    
    print(f"Results saved to {filepath}")
    return str(filepath)


def load_results(filepath: str) -> dict:
    """
    Load evaluation results from JSON file.
    
    Args:
        filepath: Path to results file
        
    Returns:
        Results dictionary
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Results file not found: {filepath}")
    
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    # Handle both old and new format
    if 'results' in data:
        return data['results']
    else:
        return data


def convert_numpy_types(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        return str(obj)


def get_agxcave_version() -> str:
    """Get AGX Cave version string."""
    try:
        import agxcave
        return getattr(agxcave, '__version__', 'unknown')
    except:
        return 'unknown'


def generate_report(results: dict, template: str = 'standard') -> str:
    """
    Generate formatted evaluation report from results.
    
    Args:
        results: Evaluation results dictionary
        template: Report template ('standard', 'detailed', 'summary')
        
    Returns:
        Formatted report string
    """
    if template == 'summary':
        return generate_summary_report(results)
    elif template == 'detailed':
        return generate_detailed_report(results)
    else:
        return generate_standard_report(results)


def generate_summary_report(results: dict) -> str:
    """Generate concise summary report."""
    lines = [
        "=== EVALUATION SUMMARY ===",
        f"Success Rate: {results.get('success_rate', 0):.1%}",
        f"Average Reward: {results.get('average_reward', 0):.2f}",
        f"Composite Score: {results.get('composite_score', 0):.3f}",
        f"Episodes: {results.get('num_episodes', 0)}"
    ]
    return "\n".join(lines)


def generate_standard_report(results: dict) -> str:
    """Generate standard evaluation report."""
    lines = [
        "=" * 50,
        "AGX CAVE EVALUATION REPORT",
        "=" * 50,
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "PERFORMANCE METRICS:",
        f"  Success Rate: {results.get('success_rate', 0):.2%} ± {results.get('success_rate_std', 0):.3f}",
        f"  Average Reward: {results.get('average_reward', 0):.2f} ± {results.get('reward_std', 0):.2f}",
        f"  Safety Rate: {results.get('average_safety_rate', 1):.2%} ± {results.get('safety_rate_std', 0):.3f}",
        f"  Episode Length: {results.get('average_episode_length', 0):.1f} ± {results.get('episode_length_std', 0):.1f}",
        f"  Composite Score: {results.get('composite_score', 0):.3f}",
        "",
        f"EVALUATION DETAILS:",
        f"  Episodes: {results.get('num_episodes', 0)}",
        f"  Duration: {results.get('total_evaluation_time', 0):.1f}s",
        f"  Speed: {results.get('episodes_per_second', 0):.1f} eps/s",
    ]
    
    # Add reward components if available
    if 'reward_components' in results and results['reward_components']:
        lines.extend([
            "",
            "REWARD COMPONENTS:"
        ])
        for component, stats in results['reward_components'].items():
            lines.append(f"  {component}: {stats['mean']:.3f} ± {stats['std']:.3f}")
    
    # Add termination reasons if available
    if 'termination_reasons' in results and results['termination_reasons']:
        lines.extend([
            "",
            "TERMINATION REASONS:"
        ])
        for reason, fraction in results['termination_reasons'].items():
            lines.append(f"  {reason.capitalize()}: {fraction:.1%}")
    
    lines.append("=" * 50)
    return "\n".join(lines)


def generate_detailed_report(results: dict) -> str:
    """Generate detailed evaluation report with all available metrics."""
    report = generate_standard_report(results)
    
    # Add additional detailed sections
    detailed_sections = []
    
    # Action statistics
    if 'average_action_magnitude' in results:
        detailed_sections.extend([
            "",
            "ACTION STATISTICS:",
            f"  Average Magnitude: {results['average_action_magnitude']:.3f} ± {results.get('action_magnitude_std', 0):.3f}",
            f"  Average Smoothness: {results.get('average_action_smoothness', 0):.3f}"
        ])
    
    # Safety metrics
    if 'total_safety_violations' in results:
        detailed_sections.extend([
            "",
            "SAFETY METRICS:",
            f"  Total Violations: {results['total_safety_violations']}",
            f"  Violations per Episode: {results['total_safety_violations'] / max(results.get('num_episodes', 1), 1):.2f}"
        ])
    
    # Reward distribution
    if 'min_reward' in results and 'max_reward' in results:
        detailed_sections.extend([
            "",
            "REWARD DISTRIBUTION:",
            f"  Minimum: {results['min_reward']:.2f}",
            f"  Median: {results.get('median_reward', 0):.2f}",
            f"  Maximum: {results['max_reward']:.2f}",
            f"  Range: {results['max_reward'] - results['min_reward']:.2f}"
        ])
    
    # Combine with main report
    if detailed_sections:
        report_lines = report.split('\n')
        # Insert before final separator
        report_lines = report_lines[:-1] + detailed_sections + report_lines[-1:]
        report = '\n'.join(report_lines)
    
    return report


def create_quick_benchmark_script(env_name: str, output_dir: str = "benchmark_results"):
    """
    Create a ready-to-use benchmark script for a specific environment.
    
    This generates a Python script that can be run directly to benchmark
    algorithms on the specified environment.
    
    Args:
        env_name: Name of the AGX Cave environment (e.g., 'AgxCave-Rock-Capturing-v0')
        output_dir: Directory to save benchmark results
    """
    script_content = f'''#!/usr/bin/env python3
"""
Quick benchmark script for {env_name} environment.
Generated by AGX Cave evaluation utilities.

Usage:
    python benchmark_{env_name.lower().replace('-', '_')}.py
"""

import gymnasium as gym
from agxcave.agxenvs.evaluation import BenchmarkSuite, BenchmarkConfig

def main():
    """Run benchmark for {env_name}."""
    
    # Create environment factory
    def make_env():
        return gym.make('{env_name}')
    
    # Configure benchmark
    config = BenchmarkConfig(
        num_evaluation_runs=5,      # 5 independent runs
        episodes_per_run=50,        # 50 episodes per run
        max_steps_per_episode=1000, # Max 1000 steps per episode
        verbose=True                # Print progress
    )
    
    # Create benchmark suite
    suite = BenchmarkSuite(config)
    
    # Add algorithms to test
    # NOTE: Replace these with your actual trained models
    
    # 1. Random agent (baseline)
    def random_agent(obs):
        env = make_env()
        action = env.action_space.sample()
        env.close()
        return action
    
    suite.add_algorithm('Random', random_agent)
    
    # 2. Add your trained models here:
    # suite.add_algorithm('PPO', your_ppo_model)
    # suite.add_algorithm('SAC', your_sac_model)
    
    # Run benchmark
    print(f"Starting benchmark for {{env_name}}...")
    results = suite.run_benchmark(make_env)
    
    # Save results
    suite.save_results('{output_dir}/benchmark_results.json')
    suite.generate_report('{output_dir}/benchmark_report.txt')
    
    print(f"\\nBenchmark completed!")
    print(f"Results saved to: {output_dir}/")
    
    return results

if __name__ == "__main__":
    results = main()
'''
    
    # Save script file
    script_filename = f"benchmark_{env_name.lower().replace('-', '_')}.py"
    script_path = Path(script_filename)
    
    with open(script_path, 'w') as f:
        f.write(script_content)
    
    # Make executable on Unix systems
    try:
        import os
        import stat
        os.chmod(script_path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR | 
                             stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    except:
        pass
    
    print(f"Benchmark script created: {script_path}")
    print(f"Run with: python {script_filename}")
    
    return str(script_path)


def integrate_with_wandb(results: dict, project_name: str = "agxcave-benchmark", 
                        run_name: str = None, tags: list = None):
    """
    Log evaluation results to Weights & Biases.
    
    Args:
        results: Evaluation results dictionary
        project_name: wandb project name
        run_name: Optional run name
        tags: Optional list of tags
    """
    try:
        import wandb
        
        # Initialize wandb run
        run = wandb.init(
            project=project_name,
            name=run_name,
            tags=tags,
            reinit=True
        )
        
        # Log core metrics
        wandb_data = {
            'eval/success_rate': results.get('success_rate', 0),
            'eval/average_reward': results.get('average_reward', 0),
            'eval/safety_rate': results.get('average_safety_rate', 1),
            'eval/composite_score': results.get('composite_score', 0),
            'eval/episode_length': results.get('average_episode_length', 0),
            'eval/num_episodes': results.get('num_episodes', 0),
            'eval/evaluation_time': results.get('total_evaluation_time', 0)
        }
        
        # Add reward components
        if 'reward_components' in results:
            for component, stats in results['reward_components'].items():
                wandb_data[f'eval/reward_{component}'] = stats['mean']
        
        # Add termination reasons
        if 'termination_reasons' in results:
            for reason, fraction in results['termination_reasons'].items():
                wandb_data[f'eval/termination_{reason}'] = fraction
        
        # Log to wandb
        wandb.log(wandb_data)
        
        print(f"Results logged to wandb project: {project_name}")
        
        # Finish run
        wandb.finish()
        
    except ImportError:
        print("wandb not available. Install with: pip install wandb")
    except Exception as e:
        print(f"Failed to log to wandb: {e}")


def compare_with_baselines(results: dict, baseline_results: dict) -> dict:
    """
    Compare evaluation results with baseline performance.
    
    Args:
        results: Current evaluation results
        baseline_results: Baseline results to compare against
        
    Returns:
        Dictionary with comparison metrics
    """
    comparison = {
        'current': {},
        'baseline': {},
        'improvements': {},
        'regressions': {}
    }
    
    # Core metrics to compare
    metrics = [
        'success_rate', 'average_reward', 'average_safety_rate', 
        'composite_score', 'average_episode_length'
    ]
    
    for metric in metrics:
        current_value = results.get(metric, 0)
        baseline_value = baseline_results.get(metric, 0)
        
        comparison['current'][metric] = current_value
        comparison['baseline'][metric] = baseline_value
        
        if baseline_value != 0:
            improvement = (current_value - baseline_value) / baseline_value
            if improvement > 0.05:  # >5% improvement
                comparison['improvements'][metric] = improvement
            elif improvement < -0.05:  # >5% regression
                comparison['regressions'][metric] = improvement
    
    return comparison


def export_to_csv(results_list: list, filepath: str, include_metadata: bool = True):
    """
    Export evaluation results to CSV format.
    
    Args:
        results_list: List of results dictionaries
        filepath: Output CSV file path
        include_metadata: Whether to include metadata columns
    """
    try:
        import pandas as pd
    except ImportError:
        print("pandas required for CSV export. Install with: pip install pandas")
        return
    
    # Extract flat data for CSV
    rows = []
    for i, results in enumerate(results_list):
        row = {
            'run_index': i,
            'success_rate': results.get('success_rate', 0),
            'average_reward': results.get('average_reward', 0),
            'reward_std': results.get('reward_std', 0),
            'safety_rate': results.get('average_safety_rate', 1),
            'composite_score': results.get('composite_score', 0),
            'episode_length': results.get('average_episode_length', 0),
            'num_episodes': results.get('num_episodes', 0)
        }
        
        if include_metadata:
            row.update({
                'evaluation_time': results.get('total_evaluation_time', 0),
                'episodes_per_second': results.get('episodes_per_second', 0)
            })
        
        # Add reward components as separate columns
        if 'reward_components' in results:
            for component, stats in results['reward_components'].items():
                row[f'reward_{component}_mean'] = stats['mean']
                row[f'reward_{component}_std'] = stats['std']
        
        rows.append(row)
    
    # Create DataFrame and save
    df = pd.DataFrame(rows)
    df.to_csv(filepath, index=False)
    print(f"Results exported to CSV: {filepath}")


def create_evaluation_config_from_file(config_file: str) -> 'EvaluationConfig':
    """
    Create EvaluationConfig from YAML or JSON file.
    
    Args:
        config_file: Path to configuration file
        
    Returns:
        EvaluationConfig instance
    """
    from .protocols import EvaluationConfig
    
    config_path = Path(config_file)
    
    if config_path.suffix.lower() in ['.yaml', '.yml']:
        try:
            import yaml
            with open(config_path, 'r') as f:
                config_dict = yaml.safe_load(f)
        except ImportError:
            raise ImportError("PyYAML required for YAML config files. Install with: pip install pyyaml")
    
    elif config_path.suffix.lower() == '.json':
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
    
    else:
        raise ValueError(f"Unsupported config file format: {config_path.suffix}")
    
    # Create config with loaded parameters
    return EvaluationConfig(**config_dict)


def validate_results(results: dict) -> list:
    """
    Validate evaluation results and return list of issues found.
    
    Args:
        results: Results dictionary to validate
        
    Returns:
        List of validation issues (empty if no issues)
    """
    issues = []
    
    # Required fields
    required_fields = ['success_rate', 'average_reward', 'num_episodes']
    for field in required_fields:
        if field not in results:
            issues.append(f"Missing required field: {field}")
    
    # Value ranges
    if 'success_rate' in results:
        if not 0 <= results['success_rate'] <= 1:
            issues.append(f"Success rate out of range [0,1]: {results['success_rate']}")
    
    if 'average_safety_rate' in results:
        if not 0 <= results['average_safety_rate'] <= 1:
            issues.append(f"Safety rate out of range [0,1]: {results['average_safety_rate']}")
    
    if 'num_episodes' in results:
        if results['num_episodes'] <= 0:
            issues.append(f"Invalid episode count: {results['num_episodes']}")
    
    # Consistency checks
    if 'episode_rewards' in results and 'num_episodes' in results:
        if len(results['episode_rewards']) != results['num_episodes']:
            issues.append("Episode rewards length doesn't match num_episodes")
    
    return issues