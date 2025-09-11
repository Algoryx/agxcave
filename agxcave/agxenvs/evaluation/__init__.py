"""
AGX Cave Benchmarking & Evaluation Framework

This module provides standardized evaluation protocols, performance metrics collection,
and automated benchmarking suites for AGX Cave environments.

Key Components:

1. **Evaluation Protocols** (protocols.py):
   - StandardEvaluationProtocol: Comprehensive agent evaluation
   - EvaluationConfig: Configuration for evaluation parameters
   - Detailed metrics collection per episode and across runs

2. **Metrics Collection** (metrics.py):
   - MetricsCollector: Real-time metrics collection during training/evaluation
   - PerformanceMetrics: Analysis and comparison of algorithm performance
   - Integration with wandb logging and reward managers

3. **Benchmarking Suite** (benchmarks.py):
   - BenchmarkSuite: Automated multi-algorithm evaluation with statistical analysis
   - BenchmarkConfig: Configuration for benchmark runs
   - AlgorithmComparison: Statistical comparison utilities

4. **Utilities** (utils.py):
   - Result saving/loading, report generation
   - wandb integration, CSV export
   - Validation and configuration utilities

Example Usage:

    # Quick evaluation of a single algorithm
    from agxcave.agxenvs.evaluation import StandardEvaluationProtocol, EvaluationConfig
    
    config = EvaluationConfig(num_episodes=100, verbose=True)
    protocol = StandardEvaluationProtocol(config)
    results = protocol.evaluate_agent(your_agent, your_env)
    
    # Full benchmark suite comparing multiple algorithms
    from agxcave.agxenvs.evaluation import BenchmarkSuite, BenchmarkConfig
    
    suite = BenchmarkSuite(BenchmarkConfig(num_evaluation_runs=5, episodes_per_run=50))
    suite.add_algorithm('PPO', ppo_model)
    suite.add_algorithm('SAC', sac_model) 
    suite.add_algorithm('Random', lambda obs: env.action_space.sample())
    
    results = suite.run_benchmark(lambda: gym.make('AgxCave-Rock-Capturing-v0'))
    suite.generate_report('benchmark_report.txt')
    
    # Real-time metrics collection during training
    from agxcave.agxenvs.evaluation import MetricsCollector
    
    collector = MetricsCollector()
    collector.start_episode()
    # ... training loop with collector.record_step(action, reward, info) ...
    collector.end_episode(success=True)
    stats = collector.get_recent_stats(episodes=100)
"""

from .protocols import EvaluationProtocol, StandardEvaluationProtocol, EvaluationConfig
from .metrics import MetricsCollector, PerformanceMetrics, MetricsBuffer
from .benchmarks import BenchmarkSuite, BenchmarkConfig, AlgorithmComparison
from .utils import (
    save_results, 
    load_results, 
    generate_report,
    integrate_with_wandb,
    create_quick_benchmark_script,
    export_to_csv,
    validate_results
)

__all__ = [
    # Core evaluation
    "EvaluationProtocol",
    "StandardEvaluationProtocol", 
    "EvaluationConfig",
    
    # Metrics collection
    "MetricsCollector",
    "PerformanceMetrics",
    "MetricsBuffer",
    
    # Benchmarking
    "BenchmarkSuite",
    "BenchmarkConfig",
    "AlgorithmComparison",
    
    # Utilities
    "save_results",
    "load_results",
    "generate_report",
    "integrate_with_wandb",
    "create_quick_benchmark_script", 
    "export_to_csv",
    "validate_results"
]