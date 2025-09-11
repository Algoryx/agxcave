"""
Performance metrics collection and analysis for AGX Cave environments.

This module provides utilities to collect, store, and analyze performance metrics
during training and evaluation. It integrates with your existing reward system
and wandb logging.

Key Components:
1. MetricsCollector: Collects metrics during episodes
2. PerformanceMetrics: Stores and analyzes collected metrics
3. Integration utilities for wandb and reward managers
"""

import numpy as np
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field


@dataclass
class MetricsBuffer:
    """
    Rolling buffer for storing recent metrics.
    
    This keeps track of the last N values for any metric, allowing us to compute
    moving averages and recent statistics without storing everything in memory.
    """
    
    maxlen: int = 1000  # Keep last 1000 values
    data: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=1000)))
    
    def add(self, name: str, value: float):
        """Add a new value to the named metric buffer."""
        self.data[name].append(value)
    
    def get_recent(self, name: str, n: int = None) -> list:
        """Get the most recent n values (or all if n=None)."""
        values = list(self.data[name])
        return values[-n:] if n else values
    
    def get_mean(self, name: str, n: int = None) -> float:
        """Get mean of recent n values."""
        values = self.get_recent(name, n)
        return np.mean(values) if values else 0.0
    
    def get_std(self, name: str, n: int = None) -> float:
        """Get standard deviation of recent n values."""
        values = self.get_recent(name, n)
        return np.std(values) if len(values) > 1 else 0.0
    
    def get_stats(self, name: str, n: int = None) -> dict:
        """Get comprehensive statistics for a metric."""
        values = self.get_recent(name, n)
        if not values:
            return {'count': 0, 'mean': 0.0, 'std': 0.0, 'min': 0.0, 'max': 0.0}
        
        return {
            'count': len(values),
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
            'min': float(np.min(values)),
            'max': float(np.max(values)),
            'median': float(np.median(values))
        }


class MetricsCollector:
    """
    Collects and manages performance metrics during training/evaluation.
    
    This class integrates with your AGX Cave environments to automatically
    collect various performance metrics:
    - Episode rewards (total and per-component)
    - Success/failure rates
    - Safety violations
    - Action statistics (magnitude, smoothness)
    - Episode lengths and durations
    
    Usage:
        collector = MetricsCollector()
        
        # During training loop:
        collector.start_episode()
        for step in range(max_steps):
            collector.record_step(action, reward, info)
            # ... environment step ...
        collector.end_episode(success=True)
        
        # Get recent performance:
        stats = collector.get_recent_stats(episodes=100)
    """
    
    def __init__(self, buffer_size: int = 10000):
        self.buffer = MetricsBuffer(maxlen=buffer_size)
        
        # Current episode tracking
        self.current_episode = {
            'start_time': None,
            'total_reward': 0.0,
            'step_count': 0,
            'actions': [],
            'rewards': [],
            'safety_violations': 0,
            'reward_components': defaultdict(float)
        }
        
        # Episode counters
        self.total_episodes = 0
        self.total_steps = 0
        
    def start_episode(self):
        """Start tracking a new episode."""
        self.current_episode = {
            'start_time': time.time(),
            'total_reward': 0.0,
            'step_count': 0,
            'actions': [],
            'rewards': [],
            'safety_violations': 0,
            'reward_components': defaultdict(float)
        }
    
    def record_step(self, action, reward: float, info: dict = None):
        """
        Record metrics from a single environment step.
        
        Args:
            action: Action taken (numpy array or scalar)
            reward: Reward received from environment
            info: Info dict from environment (contains reward components, etc.)
        """
        self.current_episode['total_reward'] += reward
        self.current_episode['step_count'] += 1
        self.current_episode['rewards'].append(reward)
        
        # Track action statistics
        if hasattr(action, '__len__'):  # Array-like action
            self.current_episode['actions'].append(np.linalg.norm(action))
        else:  # Scalar action
            self.current_episode['actions'].append(abs(action))
        
        # Extract additional metrics from environment info
        if info:
            # Reward components (from your reward manager)
            for key, value in info.items():
                if key.startswith('Episode_Reward/'):
                    component_name = key.replace('Episode_Reward/', '')
                    self.current_episode['reward_components'][component_name] = value
                elif key == 'safety_violation' and value:
                    self.current_episode['safety_violations'] += 1
        
        self.total_steps += 1
    
    def end_episode(self, success: bool = False, termination_reason: str = 'unknown'):
        """
        Finish tracking current episode and store metrics.
        
        Args:
            success: Whether episode was successful
            termination_reason: Why episode ended ('success', 'failure', 'timeout')
        """
        if self.current_episode['start_time'] is None:
            return  # No episode was started
        
        # Calculate episode-level metrics
        episode_duration = time.time() - self.current_episode['start_time']
        action_magnitude = np.mean(self.current_episode['actions']) if self.current_episode['actions'] else 0.0
        
        # Action smoothness (how much actions change between steps)
        action_smoothness = 0.0
        if len(self.current_episode['actions']) > 1:
            action_diffs = np.diff(self.current_episode['actions'])
            action_smoothness = np.mean(np.abs(action_diffs))
        
        # Safety rate for this episode
        safety_rate = 1.0 - (self.current_episode['safety_violations'] / 
                            max(self.current_episode['step_count'], 1))
        
        # Store all metrics in buffer
        self.buffer.add('episode_reward', self.current_episode['total_reward'])
        self.buffer.add('episode_length', self.current_episode['step_count'])
        self.buffer.add('episode_duration', episode_duration)
        self.buffer.add('success', 1.0 if success else 0.0)
        self.buffer.add('safety_rate', safety_rate)
        self.buffer.add('safety_violations', self.current_episode['safety_violations'])
        self.buffer.add('action_magnitude', action_magnitude)
        self.buffer.add('action_smoothness', action_smoothness)
        
        # Store reward components
        for component, value in self.current_episode['reward_components'].items():
            self.buffer.add(f'reward_{component}', value)
        
        # Store termination reason (encoded as different metrics)
        self.buffer.add(f'termination_{termination_reason}', 1.0)
        
        self.total_episodes += 1
        
        # Reset current episode
        self.current_episode = {
            'start_time': None,
            'total_reward': 0.0,
            'step_count': 0,
            'actions': [],
            'rewards': [],
            'safety_violations': 0,
            'reward_components': defaultdict(float)
        }
    
    def get_recent_stats(self, episodes: int = None, steps: int = None) -> dict:
        """
        Get statistics for recent episodes or steps.
        
        Args:
            episodes: Number of recent episodes to analyze (None = all)
            steps: Number of recent steps to analyze (overrides episodes if set)
            
        Returns:
            Dictionary with comprehensive statistics
        """
        # Determine how many data points to use
        n = steps if steps else episodes
        
        stats = {
            'episodes_analyzed': len(self.buffer.get_recent('episode_reward', n)),
            'total_episodes': self.total_episodes,
            'total_steps': self.total_steps,
        }
        
        # Core performance metrics
        for metric in ['episode_reward', 'episode_length', 'episode_duration']:
            stats[metric] = self.buffer.get_stats(metric, n)
        
        # Success and safety metrics
        success_values = self.buffer.get_recent('success', n)
        stats['success_rate'] = np.mean(success_values) if success_values else 0.0
        
        safety_values = self.buffer.get_recent('safety_rate', n)
        stats['average_safety_rate'] = np.mean(safety_values) if safety_values else 1.0
        
        # Action efficiency metrics
        for metric in ['action_magnitude', 'action_smoothness']:
            stats[metric] = self.buffer.get_stats(metric, n)
        
        # Termination reason analysis
        termination_stats = {}
        for reason in ['success', 'failure', 'timeout']:
            values = self.buffer.get_recent(f'termination_{reason}', n)
            termination_stats[reason] = np.sum(values) if values else 0
        
        total_terminations = sum(termination_stats.values())
        if total_terminations > 0:
            stats['termination_reasons'] = {
                reason: count / total_terminations 
                for reason, count in termination_stats.items()
            }
        else:
            stats['termination_reasons'] = {}
        
        # Reward component analysis
        reward_components = {}
        for name in self.buffer.data.keys():
            if name.startswith('reward_'):
                component_name = name.replace('reward_', '')
                reward_components[component_name] = self.buffer.get_stats(name, n)
        
        if reward_components:
            stats['reward_components'] = reward_components
        
        # Composite performance score
        success_rate = stats['success_rate']
        safety_rate = stats['average_safety_rate']
        efficiency_score = 1.0 - min(stats['action_magnitude']['mean'] / 10.0, 1.0)
        
        stats['composite_score'] = (
            success_rate * 0.4 +
            safety_rate * 0.4 + 
            efficiency_score * 0.2
        )
        
        return stats
    
    def get_wandb_logs(self, episodes: int = 100) -> dict:
        """
        Get metrics formatted for wandb logging.
        
        This creates a dictionary suitable for wandb.log() that includes
        all the key metrics from recent episodes.
        """
        stats = self.get_recent_stats(episodes=episodes)
        
        wandb_logs = {
            # Core metrics
            'eval/success_rate': stats['success_rate'],
            'eval/average_reward': stats['episode_reward']['mean'],
            'eval/reward_std': stats['episode_reward']['std'],
            'eval/average_episode_length': stats['episode_length']['mean'],
            'eval/safety_rate': stats['average_safety_rate'],
            'eval/composite_score': stats['composite_score'],
            
            # Action efficiency
            'eval/action_magnitude': stats['action_magnitude']['mean'],
            'eval/action_smoothness': stats['action_smoothness']['mean'],
            
            # Episode counts
            'eval/total_episodes': stats['total_episodes'],
            'eval/episodes_analyzed': stats['episodes_analyzed'],
        }
        
        # Add reward components
        if 'reward_components' in stats:
            for component, component_stats in stats['reward_components'].items():
                wandb_logs[f'eval/reward_{component}'] = component_stats['mean']
        
        # Add termination reasons
        if stats['termination_reasons']:
            for reason, fraction in stats['termination_reasons'].items():
                wandb_logs[f'eval/termination_{reason}'] = fraction
        
        return wandb_logs
    
    def print_summary(self, episodes: int = 100):
        """Print a formatted summary of recent performance."""
        stats = self.get_recent_stats(episodes=episodes)
        
        print(f"\n--- Performance Summary (Last {stats['episodes_analyzed']} Episodes) ---")
        print(f"Success Rate: {stats['success_rate']:.1%}")
        print(f"Average Reward: {stats['episode_reward']['mean']:.2f} ± {stats['episode_reward']['std']:.2f}")
        print(f"Safety Rate: {stats['average_safety_rate']:.1%}")
        print(f"Composite Score: {stats['composite_score']:.3f}")
        print(f"Avg Episode Length: {stats['episode_length']['mean']:.1f}")
        
        if stats['termination_reasons']:
            print("\nTermination Reasons:")
            for reason, fraction in stats['termination_reasons'].items():
                print(f"  {reason.capitalize()}: {fraction:.1%}")
        
        if 'reward_components' in stats and stats['reward_components']:
            print("\nReward Components:")
            for component, component_stats in stats['reward_components'].items():
                print(f"  {component}: {component_stats['mean']:.3f}")


class PerformanceMetrics:
    """
    High-level performance metrics analysis and comparison.
    
    This class provides utilities to:
    - Compare performance between different algorithms
    - Track performance over time
    - Generate performance reports
    - Integrate with wandb for logging
    
    Usage:
        metrics = PerformanceMetrics()
        metrics.add_algorithm_results('PPO', ppo_results)
        metrics.add_algorithm_results('SAC', sac_results)
        metrics.generate_comparison_report()
    """
    
    def __init__(self):
        self.algorithm_results = {}  # {algorithm_name: results_dict}
        self.time_series_data = defaultdict(list)  # For tracking over time
    
    def add_algorithm_results(self, name: str, results: dict):
        """
        Add evaluation results for an algorithm.
        
        Args:
            name: Algorithm name (e.g., 'PPO', 'SAC', 'Random')
            results: Results dictionary from StandardEvaluationProtocol
        """
        self.algorithm_results[name] = results
        
        # Also add to time series for tracking progress
        timestamp = time.time()
        self.time_series_data[name].append({
            'timestamp': timestamp,
            'success_rate': results.get('success_rate', 0.0),
            'average_reward': results.get('average_reward', 0.0),
            'composite_score': results.get('composite_score', 0.0)
        })
    
    def get_best_algorithm(self, metric: str = 'composite_score') -> tuple[str, float]:
        """
        Find the best performing algorithm according to specified metric.
        
        Args:
            metric: Metric to optimize ('success_rate', 'average_reward', 'composite_score')
            
        Returns:
            Tuple of (algorithm_name, metric_value)
        """
        if not self.algorithm_results:
            return None, 0.0
        
        best_name = max(self.algorithm_results.keys(), 
                       key=lambda name: self.algorithm_results[name].get(metric, 0.0))
        best_value = self.algorithm_results[best_name].get(metric, 0.0)
        
        return best_name, best_value
    
    def generate_comparison_report(self) -> str:
        """Generate a formatted comparison report for all algorithms."""
        if not self.algorithm_results:
            return "No algorithm results available."
        
        report = []
        report.append("ALGORITHM PERFORMANCE COMPARISON")
        report.append("=" * 50)
        
        # Header
        report.append(f"{'Algorithm':<12} {'Success':<8} {'Reward':<8} {'Safety':<8} {'Score':<8}")
        report.append("-" * 50)
        
        # Sort algorithms by composite score
        sorted_algorithms = sorted(
            self.algorithm_results.items(),
            key=lambda x: x[1].get('composite_score', 0.0),
            reverse=True
        )
        
        # Add each algorithm's stats
        for name, results in sorted_algorithms:
            success_rate = results.get('success_rate', 0.0)
            avg_reward = results.get('average_reward', 0.0)
            safety_rate = results.get('average_safety_rate', 0.0)
            composite = results.get('composite_score', 0.0)
            
            report.append(f"{name:<12} {success_rate:<8.1%} {avg_reward:<8.2f} "
                         f"{safety_rate:<8.1%} {composite:<8.3f}")
        
        # Best performers
        report.append("\nBEST PERFORMERS:")
        for metric in ['success_rate', 'average_reward', 'composite_score']:
            best_name, best_value = self.get_best_algorithm(metric)
            metric_display = metric.replace('_', ' ').title()
            if metric in ['success_rate', 'average_safety_rate']:
                report.append(f"{metric_display}: {best_name} ({best_value:.1%})")
            else:
                report.append(f"{metric_display}: {best_name} ({best_value:.3f})")
        
        return "\n".join(report)
    
    def save_comparison_data(self, filepath: str):
        """Save algorithm comparison data to JSON file."""
        import json
        from pathlib import Path
        
        # Prepare data for saving
        save_data = {
            'algorithm_results': self.algorithm_results,
            'time_series_data': dict(self.time_series_data),
            'generated_at': time.time(),
            'best_performers': {
                metric: self.get_best_algorithm(metric)
                for metric in ['success_rate', 'average_reward', 'composite_score']
            }
        }
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(save_data, f, indent=2)
        
        print(f"Comparison data saved to {filepath}")
    
    def get_wandb_comparison_table(self):
        """Get algorithm comparison data formatted for wandb table logging."""
        try:
            import wandb
            
            if not self.algorithm_results:
                return None
            
            # Create table data
            data = []
            for name, results in self.algorithm_results.items():
                data.append([
                    name,
                    results.get('success_rate', 0.0),
                    results.get('average_reward', 0.0),
                    results.get('average_safety_rate', 0.0),
                    results.get('composite_score', 0.0),
                    results.get('num_episodes', 0)
                ])
            
            # Create wandb table
            table = wandb.Table(
                columns=["Algorithm", "Success Rate", "Avg Reward", "Safety Rate", "Composite Score", "Episodes"],
                data=data
            )
            
            return table
            
        except ImportError:
            print("wandb not available for table creation")
            return None