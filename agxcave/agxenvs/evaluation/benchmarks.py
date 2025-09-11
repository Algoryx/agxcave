"""
Automated benchmarking suite for AGX Cave algorithms.

This module provides comprehensive benchmarking capabilities including:
1. BenchmarkSuite: Automated testing of multiple algorithms
2. AlgorithmComparison: Statistical comparison between algorithms  
3. Integration with existing training pipelines
4. Automated report generation

Key Features:
- Standardized evaluation protocols across all tasks
- Statistical significance testing
- Performance regression detection
- Integration with wandb for experiment tracking
- Automated model comparison and ranking
"""

import time
import numpy as np
import gymnasium as gym
from pathlib import Path
from typing import Callable, Any
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed

from .protocols import StandardEvaluationProtocol, EvaluationConfig
from .metrics import PerformanceMetrics, MetricsCollector


@dataclass
class BenchmarkConfig:
    """
    Configuration for benchmark runs.
    
    This extends EvaluationConfig with benchmark-specific settings:
    - Multiple evaluation runs for statistical confidence
    - Parallel execution settings
    - Comparison criteria and thresholds
    """
    
    # Evaluation settings
    num_evaluation_runs: int = 5        # How many independent evaluation runs
    episodes_per_run: int = 50          # Episodes per evaluation run
    max_steps_per_episode: int = 1000   # Max steps per episode
    
    # Parallel execution
    max_parallel_jobs: int = 4          # Max algorithms to evaluate in parallel
    
    # Statistical analysis
    confidence_level: float = 0.95      # Confidence level for statistical tests
    min_effect_size: float = 0.1        # Minimum meaningful difference
    
    # Output settings  
    save_detailed_results: bool = True  # Save individual run results
    generate_plots: bool = False        # Generate performance plots (requires matplotlib)
    verbose: bool = True                # Print progress updates


class BenchmarkSuite:
    """
    Automated benchmarking suite for evaluating multiple algorithms.
    
    This class provides a standardized way to evaluate and compare different
    algorithms across AGX Cave tasks. It handles:
    
    1. Running multiple evaluation rounds for statistical confidence
    2. Parallel execution for efficiency
    3. Statistical analysis of results
    4. Automated report generation
    5. Integration with wandb experiment tracking
    
    Usage:
        suite = BenchmarkSuite(config=BenchmarkConfig())
        
        # Add algorithms to benchmark
        suite.add_algorithm('PPO', ppo_model)
        suite.add_algorithm('SAC', sac_model)
        suite.add_algorithm('Random', lambda obs: env.action_space.sample())
        
        # Run benchmark
        results = suite.run_benchmark(env_factory=lambda: gym.make('AgxCave-Rock-Capturing-v0'))
        
        # Generate reports
        suite.generate_report()
        suite.save_results('benchmark_results.json')
    """
    
    def __init__(self, config: BenchmarkConfig = None):
        self.config = config or BenchmarkConfig()
        self.algorithms = {}  # {name: agent}
        self.results = {}     # {algorithm_name: [run_results]}
        self.performance_metrics = PerformanceMetrics()
        self.benchmark_start_time = None
        self.benchmark_end_time = None
        
    def add_algorithm(self, name: str, agent: Any):
        """
        Add an algorithm to the benchmark suite.
        
        Args:
            name: Display name for the algorithm
            agent: Agent object (SB3 model, custom agent, or callable function)
        """
        self.algorithms[name] = agent
        if self.config.verbose:
            print(f"Added algorithm: {name}")
    
    def run_benchmark(self, env_factory: Callable) -> dict:
        """
        Run the complete benchmark suite on all registered algorithms.
        
        This method:
        1. Runs each algorithm multiple times for statistical confidence
        2. Executes algorithms in parallel for efficiency  
        3. Computes statistical summaries and comparisons
        4. Returns comprehensive benchmark results
        
        Args:
            env_factory: Function that creates environment instances
                        (e.g., lambda: gym.make('AgxCave-Rock-Capturing-v0'))
            
        Returns:
            Dictionary with complete benchmark results including statistical analysis
        """
        if not self.algorithms:
            raise ValueError("No algorithms added to benchmark suite")
        
        if self.config.verbose:
            print(f"Starting benchmark with {len(self.algorithms)} algorithms")
            print(f"Configuration: {self.config.num_evaluation_runs} runs × "
                  f"{self.config.episodes_per_run} episodes each")
        
        self.benchmark_start_time = time.time()
        self.results = {}
        
        # Run benchmarks for each algorithm
        if self.config.max_parallel_jobs > 1:
            self._run_parallel_benchmark(env_factory)
        else:
            self._run_sequential_benchmark(env_factory)
        
        self.benchmark_end_time = time.time()
        
        # Compute statistical summaries and comparisons
        benchmark_summary = self._compute_benchmark_summary()
        
        if self.config.verbose:
            print(f"\nBenchmark completed in {self.benchmark_end_time - self.benchmark_start_time:.1f}s")
            self._print_benchmark_summary(benchmark_summary)
        
        return benchmark_summary
    
    def _run_parallel_benchmark(self, env_factory: Callable):
        """Run benchmarks in parallel using ThreadPoolExecutor."""
        with ThreadPoolExecutor(max_workers=self.config.max_parallel_jobs) as executor:
            # Submit all algorithm evaluations
            future_to_algorithm = {
                executor.submit(self._evaluate_algorithm, name, agent, env_factory): name
                for name, agent in self.algorithms.items()
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_algorithm):
                algorithm_name = future_to_algorithm[future]
                try:
                    algorithm_results = future.result()
                    self.results[algorithm_name] = algorithm_results
                    
                    if self.config.verbose:
                        avg_score = np.mean([r['composite_score'] for r in algorithm_results])
                        print(f"Completed {algorithm_name}: avg score = {avg_score:.3f}")
                        
                except Exception as e:
                    print(f"Error evaluating {algorithm_name}: {e}")
                    self.results[algorithm_name] = []
    
    def _run_sequential_benchmark(self, env_factory: Callable):
        """Run benchmarks sequentially (single-threaded)."""
        for name, agent in self.algorithms.items():
            if self.config.verbose:
                print(f"Evaluating {name}...")
            
            try:
                algorithm_results = self._evaluate_algorithm(name, agent, env_factory)
                self.results[name] = algorithm_results
                
                if self.config.verbose:
                    avg_score = np.mean([r['composite_score'] for r in algorithm_results])
                    print(f"  Completed: avg score = {avg_score:.3f}")
                    
            except Exception as e:
                print(f"Error evaluating {name}: {e}")
                self.results[name] = []
    
    def _evaluate_algorithm(self, name: str, agent: Any, env_factory: Callable) -> list:
        """
        Evaluate a single algorithm with multiple runs.
        
        This runs the algorithm multiple times to get statistical confidence
        in the performance measurements.
        
        Args:
            name: Algorithm name
            agent: Agent to evaluate
            env_factory: Function to create environment instances
            
        Returns:
            List of evaluation results from each run
        """
        algorithm_results = []
        
        for run in range(self.config.num_evaluation_runs):
            # Create fresh environment for each run
            env = env_factory()
            
            # Configure evaluation
            eval_config = EvaluationConfig(
                num_episodes=self.config.episodes_per_run,
                max_steps_per_episode=self.config.max_steps_per_episode,
                seed=run * 1000,  # Different seed for each run
                verbose=False     # Suppress individual run output
            )
            
            # Run evaluation
            protocol = StandardEvaluationProtocol(eval_config)
            run_results = protocol.evaluate_agent(agent, env)
            
            # Add metadata
            run_results['algorithm_name'] = name
            run_results['run_index'] = run
            run_results['evaluation_seed'] = run * 1000
            
            algorithm_results.append(run_results)
            
            # Clean up
            env.close()
        
        return algorithm_results
    
    def _compute_benchmark_summary(self) -> dict:
        """
        Compute comprehensive benchmark summary with statistical analysis.
        
        This computes:
        1. Per-algorithm statistics across multiple runs
        2. Statistical comparisons between algorithms
        3. Performance rankings and confidence intervals
        4. Effect sizes and significance tests
        
        Returns:
            Dictionary with complete benchmark analysis
        """
        summary = {
            'benchmark_config': {
                'num_algorithms': len(self.algorithms),
                'num_evaluation_runs': self.config.num_evaluation_runs,
                'episodes_per_run': self.config.episodes_per_run,
                'total_episodes': self.config.num_evaluation_runs * self.config.episodes_per_run,
                'benchmark_duration': self.benchmark_end_time - self.benchmark_start_time if self.benchmark_end_time else None
            },
            'algorithm_statistics': {},
            'rankings': {},
            'statistical_comparisons': {}
        }
        
        # Compute per-algorithm statistics
        for name, run_results in self.results.items():
            if not run_results:
                continue
                
            # Extract key metrics across runs
            metrics = {
                'success_rate': [r['success_rate'] for r in run_results],
                'average_reward': [r['average_reward'] for r in run_results],
                'average_safety_rate': [r['average_safety_rate'] for r in run_results],
                'composite_score': [r['composite_score'] for r in run_results],
                'average_episode_length': [r['average_episode_length'] for r in run_results]
            }
            
            # Compute statistics for each metric
            algorithm_stats = {}
            for metric_name, values in metrics.items():
                if values:
                    algorithm_stats[metric_name] = {
                        'mean': float(np.mean(values)),
                        'std': float(np.std(values)),
                        'min': float(np.min(values)),
                        'max': float(np.max(values)),
                        'median': float(np.median(values)),
                        'confidence_interval': self._compute_confidence_interval(values)
                    }
                else:
                    algorithm_stats[metric_name] = {
                        'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0, 'median': 0.0,
                        'confidence_interval': (0.0, 0.0)
                    }
            
            summary['algorithm_statistics'][name] = algorithm_stats
            
            # Add to performance metrics for comparison
            avg_results = {
                metric: stats['mean'] 
                for metric, stats in algorithm_stats.items()
            }
            self.performance_metrics.add_algorithm_results(name, avg_results)
        
        # Compute rankings for each metric
        for metric in ['success_rate', 'average_reward', 'composite_score']:
            ranking = sorted(
                [(name, stats[metric]['mean']) for name, stats in summary['algorithm_statistics'].items()],
                key=lambda x: x[1],
                reverse=True
            )
            summary['rankings'][metric] = ranking
        
        # Statistical comparisons (pairwise t-tests)
        summary['statistical_comparisons'] = self._compute_statistical_comparisons()
        
        return summary
    
    def _compute_confidence_interval(self, values: list, confidence: float = None) -> tuple:
        """Compute confidence interval for a list of values."""
        if not values or len(values) < 2:
            return (0.0, 0.0)
        
        confidence = confidence or self.config.confidence_level
        alpha = 1 - confidence
        
        mean = np.mean(values)
        std_err = np.std(values) / np.sqrt(len(values))
        
        # Use t-distribution for small samples
        from scipy.stats import t
        t_value = t.ppf(1 - alpha/2, len(values) - 1)
        margin = t_value * std_err
        
        return (float(mean - margin), float(mean + margin))
    
    def _compute_statistical_comparisons(self) -> dict:
        """
        Perform pairwise statistical comparisons between algorithms.
        
        This uses t-tests to determine if performance differences between
        algorithms are statistically significant.
        """
        try:
            from scipy.stats import ttest_ind
        except ImportError:
            return {"error": "scipy not available for statistical tests"}
        
        comparisons = {}
        algorithm_names = list(self.results.keys())
        
        for i, name1 in enumerate(algorithm_names):
            for name2 in algorithm_names[i+1:]:
                if not self.results[name1] or not self.results[name2]:
                    continue
                
                # Extract composite scores for comparison
                scores1 = [r['composite_score'] for r in self.results[name1]]
                scores2 = [r['composite_score'] for r in self.results[name2]]
                
                # Perform t-test
                t_stat, p_value = ttest_ind(scores1, scores2)
                
                # Effect size (Cohen's d)
                pooled_std = np.sqrt((np.var(scores1) + np.var(scores2)) / 2)
                effect_size = (np.mean(scores1) - np.mean(scores2)) / pooled_std if pooled_std > 0 else 0.0
                
                comparison_key = f"{name1}_vs_{name2}"
                comparisons[comparison_key] = {
                    'algorithm_1': name1,
                    'algorithm_2': name2,
                    'mean_difference': float(np.mean(scores1) - np.mean(scores2)),
                    't_statistic': float(t_stat),
                    'p_value': float(p_value),
                    'effect_size': float(effect_size),
                    'significant': p_value < (1 - self.config.confidence_level),
                    'meaningful': abs(effect_size) > self.config.min_effect_size
                }
        
        return comparisons
    
    def _print_benchmark_summary(self, summary: dict):
        """Print formatted benchmark summary."""
        print("\n" + "="*70)
        print("BENCHMARK SUMMARY")
        print("="*70)
        
        # Configuration summary
        config = summary['benchmark_config']
        print(f"Algorithms: {config['num_algorithms']}")
        print(f"Evaluation runs per algorithm: {config['num_evaluation_runs']}")
        print(f"Total episodes: {config['total_episodes']}")
        if config['benchmark_duration']:
            print(f"Benchmark duration: {config['benchmark_duration']:.1f}s")
        
        # Rankings
        print(f"\nRANKINGS (by Composite Score):")
        print("-" * 40)
        for i, (name, score) in enumerate(summary['rankings']['composite_score']):
            stats = summary['algorithm_statistics'][name]['composite_score']
            ci_low, ci_high = stats['confidence_interval']
            print(f"{i+1:2d}. {name:<15} {score:.3f} (95% CI: {ci_low:.3f}-{ci_high:.3f})")
        
        # Detailed performance table
        print(f"\nDETAILED PERFORMANCE:")
        print("-" * 70)
        print(f"{'Algorithm':<12} {'Success':<8} {'Reward':<8} {'Safety':<8} {'Score':<8}")
        print("-" * 70)
        
        for name, score in summary['rankings']['composite_score']:
            stats = summary['algorithm_statistics'][name]
            success = stats['success_rate']['mean']
            reward = stats['average_reward']['mean']  
            safety = stats['average_safety_rate']['mean']
            composite = stats['composite_score']['mean']
            
            print(f"{name:<12} {success:<8.1%} {reward:<8.2f} {safety:<8.1%} {composite:<8.3f}")
        
        # Statistical significance
        print(f"\nSTATISTICAL COMPARISONS:")
        print("-" * 50)
        significant_comparisons = [
            comp for comp in summary['statistical_comparisons'].values()
            if comp['significant'] and comp['meaningful']
        ]
        
        if significant_comparisons:
            for comp in significant_comparisons:
                diff = comp['mean_difference']
                effect = comp['effect_size']
                p_val = comp['p_value']
                winner = comp['algorithm_1'] if diff > 0 else comp['algorithm_2']
                loser = comp['algorithm_2'] if diff > 0 else comp['algorithm_1']
                print(f"{winner} significantly outperforms {loser} "
                      f"(p={p_val:.3f}, effect={abs(effect):.2f})")
        else:
            print("No statistically significant differences found")
        
        print("="*70)
    
    def generate_report(self, filepath: str = None) -> str:
        """
        Generate comprehensive benchmark report.
        
        Args:
            filepath: Optional path to save report to file
            
        Returns:
            Report text string
        """
        if not self.results:
            return "No benchmark results available"
        
        # Use performance metrics to generate comparison report
        report_parts = []
        
        # Header
        report_parts.append("AGX CAVE ALGORITHM BENCHMARK REPORT")
        report_parts.append("=" * 50)
        report_parts.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        report_parts.append("")
        
        # Configuration
        report_parts.append("BENCHMARK CONFIGURATION:")
        report_parts.append(f"  Algorithms tested: {len(self.algorithms)}")
        report_parts.append(f"  Evaluation runs per algorithm: {self.config.num_evaluation_runs}")
        report_parts.append(f"  Episodes per run: {self.config.episodes_per_run}")
        report_parts.append(f"  Total episodes: {self.config.num_evaluation_runs * self.config.episodes_per_run}")
        report_parts.append("")
        
        # Performance comparison
        comparison_report = self.performance_metrics.generate_comparison_report()
        report_parts.append(comparison_report)
        report_parts.append("")
        
        # Statistical analysis summary
        if hasattr(self, '_last_benchmark_summary'):
            summary = self._last_benchmark_summary
            if 'statistical_comparisons' in summary:
                report_parts.append("STATISTICAL ANALYSIS:")
                significant_count = sum(
                    1 for comp in summary['statistical_comparisons'].values()
                    if comp['significant'] and comp['meaningful']
                )
                report_parts.append(f"  Statistically significant differences: {significant_count}")
                report_parts.append(f"  Confidence level: {self.config.confidence_level:.1%}")
        
        report_text = "\n".join(report_parts)
        
        # Save to file if requested
        if filepath:
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            with open(filepath, 'w') as f:
                f.write(report_text)
            print(f"Report saved to {filepath}")
        
        return report_text
    
    def save_results(self, filepath: str):
        """Save complete benchmark results to JSON file."""
        import json
        
        if not self.results:
            print("No results to save")
            return
        
        # Compute summary for saving
        summary = self._compute_benchmark_summary()
        self._last_benchmark_summary = summary  # Store for report generation
        
        save_data = {
            'benchmark_config': {
                'num_evaluation_runs': self.config.num_evaluation_runs,
                'episodes_per_run': self.config.episodes_per_run,
                'max_steps_per_episode': self.config.max_steps_per_episode,
                'confidence_level': self.config.confidence_level
            },
            'algorithms': list(self.algorithms.keys()),
            'summary': summary,
            'detailed_results': self.results if self.config.save_detailed_results else {},
            'generated_at': time.time()
        }
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(save_data, f, indent=2)
        
        print(f"Results saved to {filepath}")
    
    def get_wandb_summary(self) -> dict:
        """Get benchmark results formatted for wandb logging."""
        if not self.results:
            return {}
        
        summary = self._compute_benchmark_summary()
        
        wandb_data = {
            'benchmark/num_algorithms': len(self.algorithms),
            'benchmark/total_episodes': self.config.num_evaluation_runs * self.config.episodes_per_run,
            'benchmark/duration_seconds': summary['benchmark_config']['benchmark_duration']
        }
        
        # Best performers
        if summary['rankings']:
            for metric in ['success_rate', 'composite_score']:
                if metric in summary['rankings'] and summary['rankings'][metric]:
                    best_name, best_value = summary['rankings'][metric][0]
                    wandb_data[f'benchmark/best_{metric}'] = best_value
                    wandb_data[f'benchmark/best_{metric}_algorithm'] = best_name
        
        # Per-algorithm results
        for name, stats in summary['algorithm_statistics'].items():
            clean_name = name.replace(' ', '_').replace('-', '_')
            for metric, metric_stats in stats.items():
                wandb_data[f'benchmark/{clean_name}/{metric}_mean'] = metric_stats['mean']
                wandb_data[f'benchmark/{clean_name}/{metric}_std'] = metric_stats['std']
        
        return wandb_data


class AlgorithmComparison:
    """
    Utility class for comparing algorithm performance.
    
    This provides statistical tools to compare algorithms and determine
    if performance differences are meaningful and significant.
    """
    
    @staticmethod
    def compare_two_algorithms(results1: list, results2: list, metric: str = 'composite_score') -> dict:
        """
        Compare two algorithms statistically.
        
        Args:
            results1: Results from first algorithm
            results2: Results from second algorithm  
            metric: Metric to compare on
            
        Returns:
            Dictionary with comparison statistics
        """
        try:
            from scipy.stats import ttest_ind
        except ImportError:
            return {"error": "scipy required for statistical comparison"}
        
        values1 = [r[metric] for r in results1 if metric in r]
        values2 = [r[metric] for r in results2 if metric in r]
        
        if not values1 or not values2:
            return {"error": f"No {metric} values found in results"}
        
        # Basic statistics
        mean1, mean2 = np.mean(values1), np.mean(values2)
        std1, std2 = np.std(values1), np.std(values2)
        
        # Statistical test
        t_stat, p_value = ttest_ind(values1, values2)
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt((np.var(values1) + np.var(values2)) / 2)
        effect_size = (mean1 - mean2) / pooled_std if pooled_std > 0 else 0.0
        
        return {
            'algorithm_1_mean': float(mean1),
            'algorithm_1_std': float(std1),
            'algorithm_2_mean': float(mean2), 
            'algorithm_2_std': float(std2),
            'mean_difference': float(mean1 - mean2),
            't_statistic': float(t_stat),
            'p_value': float(p_value),
            'effect_size': float(effect_size),
            'significant_05': p_value < 0.05,
            'significant_01': p_value < 0.01,
            'large_effect': abs(effect_size) > 0.8,
            'medium_effect': abs(effect_size) > 0.5,
            'small_effect': abs(effect_size) > 0.2
        }
    
    @staticmethod
    def rank_algorithms(results_dict: dict, metric: str = 'composite_score') -> list:
        """
        Rank algorithms by performance on specified metric.
        
        Args:
            results_dict: Dictionary of {algorithm_name: [results]}
            metric: Metric to rank on
            
        Returns:
            List of (algorithm_name, mean_score) tuples sorted by performance
        """
        algorithm_scores = []
        
        for name, results in results_dict.items():
            values = [r[metric] for r in results if metric in r]
            if values:
                mean_score = np.mean(values)
                algorithm_scores.append((name, float(mean_score)))
        
        return sorted(algorithm_scores, key=lambda x: x[1], reverse=True)