"""
Standardized evaluation protocols for AGX Cave environments.

This module defines evaluation protocols that ensure consistent and reproducible
evaluation across different tasks and algorithms.

Key Components:
1. EvaluationConfig: Configuration class for evaluation parameters
2. EvaluationProtocol: Abstract base class for evaluation protocols  
3. StandardEvaluationProtocol: Concrete implementation with comprehensive metrics

The StandardEvaluationProtocol evaluates agents by:
- Running multiple episodes with consistent settings
- Collecting detailed metrics per episode (rewards, success, safety, actions)
- Computing statistical summaries across episodes
- Providing composite scores for overall performance ranking
"""

from __future__ import annotations

import time
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass
class EvaluationConfig:
    """
    Configuration for evaluation protocols.
    
    This dataclass holds all parameters needed for evaluation:
    - Episode settings: how many episodes, max steps per episode
    - Reproducibility: random seed for consistent results
    - Output settings: whether to render, record videos, print progress
    - Task-specific thresholds: what constitutes success/safety
    - Scoring weights: how to combine different metrics into final score
    """
    
    # Basic evaluation parameters
    num_episodes: int = 100              # How many episodes to run
    max_steps_per_episode: int = 1000    # Max steps before timeout
    seed: int | None = None              # Random seed for reproducibility
    render: bool = False                 # Show visual rendering
    record_video: bool = False           # Record episode videos
    video_folder: str | None = None      # Where to save videos
    deterministic: bool = True           # Use deterministic agent actions
    verbose: bool = True                 # Print progress updates
    
    # Task-specific evaluation parameters
    success_threshold: float = 0.8       # Minimum success rate considered good
    safety_threshold: float = 0.95       # Minimum safety rate considered good
    
    # Weights for composite score calculation
    efficiency_weight: float = 0.3       # Weight for action efficiency
    safety_weight: float = 0.4           # Weight for safety metrics  
    success_weight: float = 0.3          # Weight for task success


class EvaluationProtocol(ABC):
    """
    Abstract base class for evaluation protocols.
    
    This defines the interface that all evaluation protocols must implement.
    Subclasses must implement:
    - evaluate_agent(): Run evaluation and return results
    - get_evaluation_summary(): Provide summary of results
    """
    
    def __init__(self, config: EvaluationConfig):
        self.config = config
        
    @abstractmethod
    def evaluate_agent(self, agent, env) -> dict:
        """Evaluate an agent on the given environment."""
        pass
    
    @abstractmethod
    def get_evaluation_summary(self) -> dict:
        """Get summary of evaluation results."""
        pass


class StandardEvaluationProtocol(EvaluationProtocol):
    """
    Standard evaluation protocol for AGX Cave environments.
    
    This implements a comprehensive evaluation that:
    1. Runs N episodes with the agent
    2. Collects detailed metrics for each episode:
       - Total reward and reward components
       - Episode length and termination reason
       - Success/failure status
       - Safety violations count
       - Action statistics (magnitude, smoothness)
    3. Computes statistical summaries across all episodes
    4. Calculates composite performance score
    
    The evaluation is designed to work with:
    - SB3 agents (with predict() method)
    - Custom agents (with act() method) 
    - Function-based agents (callable objects)
    """
    
    def __init__(self, config: EvaluationConfig):
        super().__init__(config)
        self.episode_results = []           # Stores results from each episode
        self.evaluation_start_time = None   # Track total evaluation time
        self.evaluation_end_time = None
    
    def evaluate_agent(self, agent, env) -> dict:
        """
        Main evaluation method that runs all episodes and computes final metrics.
        
        Process:
        1. Initialize evaluation (set seeds, reset metrics)
        2. Run each episode and collect detailed data
        3. Compute statistical summaries across all episodes
        4. Calculate composite performance score
        
        Args:
            agent: The agent to evaluate (SB3 model, custom agent, or function)
            env: The AGX Cave environment instance
            
        Returns:
            Dictionary with comprehensive evaluation results including:
            - Basic stats: success rate, average reward, episode length
            - Safety metrics: safety rate, violation counts
            - Action analysis: magnitude and smoothness statistics
            - Reward breakdown: per-component analysis
            - Composite score: weighted combination for ranking
        """
        if self.config.verbose:
            print(f"Starting evaluation with {self.config.num_episodes} episodes...")
        
        self.evaluation_start_time = time.time()
        self.episode_results = []
        
        # Set random seed for reproducible results
        if self.config.seed is not None:
            np.random.seed(self.config.seed)
            if hasattr(env, 'seed'):
                env.seed(self.config.seed)
        
        # Run all episodes
        for episode in range(self.config.num_episodes):
            episode_result = self._evaluate_episode(agent, env, episode)
            self.episode_results.append(episode_result)
            
            # Progress updates every 10 episodes
            if self.config.verbose and (episode + 1) % 10 == 0:
                success_rate = np.mean([r['success'] for r in self.episode_results])
                avg_reward = np.mean([r['total_reward'] for r in self.episode_results])
                print(f"Episode {episode + 1}/{self.config.num_episodes} - "
                      f"Success Rate: {success_rate:.2%}, Avg Reward: {avg_reward:.2f}")
        
        self.evaluation_end_time = time.time()
        
        # Compute final statistical summaries
        results = self._compute_final_metrics()
        
        if self.config.verbose:
            self._print_evaluation_summary(results)
            
        return results
    
    def _evaluate_episode(self, agent, env, episode_idx: int) -> dict:
        """
        Evaluate a single episode and collect detailed metrics.
        
        This method runs one complete episode and tracks:
        - Basic episode data: reward, length, success
        - Safety metrics: violations count
        - Action statistics: magnitudes and smoothness
        - Reward components: individual reward terms
        - Timing information: episode duration
        
        The method is flexible to work with different agent types by checking
        for predict(), act() methods or treating as callable.
        
        Args:
            agent: The agent being evaluated
            env: The environment instance
            episode_idx: Episode number (for tracking)
            
        Returns:
            Dictionary with all episode metrics
        """
        obs, info = env.reset()
        
        # Initialize episode data structure
        episode_data = {
            'episode_idx': episode_idx,
            'total_reward': 0.0,
            'step_count': 0,
            'success': False,
            'safety_violations': 0,
            'reward_components': {},        # Individual reward terms
            'termination_reason': 'timeout',
            'episode_length': 0,
            'action_magnitudes': [],        # Track action sizes
            'action_smoothness': 0.0,       # Track action changes
            'start_time': time.time()
        }
        
        prev_action = None
        action_diffs = []  # For computing action smoothness
        
        # Run episode steps
        for step in range(self.config.max_steps_per_episode):
            # Get action from agent (flexible interface)
            if hasattr(agent, 'predict'):
                # SB3-style agent
                action, _ = agent.predict(obs, deterministic=self.config.deterministic)
            elif hasattr(agent, 'act'):
                # Custom agent interface
                action = agent.act(obs)
            elif callable(agent):
                # Function-based agent
                action = agent(obs)
            else:
                raise ValueError("Agent must have 'predict', 'act' method or be callable")
            
            # Track action statistics for efficiency analysis
            if isinstance(action, np.ndarray):
                episode_data['action_magnitudes'].append(float(np.linalg.norm(action)))
                if prev_action is not None:
                    # Action smoothness = how much actions change between steps
                    action_diffs.append(float(np.linalg.norm(action - prev_action)))
                prev_action = action.copy()
            
            # Execute action in environment
            obs, reward, done, truncated, info = env.step(action)
            
            episode_data['total_reward'] += reward
            episode_data['step_count'] += 1
            
            # Extract additional metrics from environment info
            if isinstance(info, dict):
                # Reward components (from your reward manager)
                for key, value in info.items():
                    if key.startswith('reward/') or key.startswith('Episode_Reward/'):
                        component_name = key.replace('reward/', '').replace('Episode_Reward/', '')
                        episode_data['reward_components'][component_name] = value
                    elif key == 'safety_violation':
                        if value:
                            episode_data['safety_violations'] += 1
                    elif key == 'success':
                        episode_data['success'] = bool(value)
                    elif key == 'termination_reason':
                        episode_data['termination_reason'] = str(value)
            
            # Check for episode termination
            if done or truncated:
                if done and not truncated:
                    # Try to determine if this was successful termination
                    if hasattr(env, '_check_success'):
                        episode_data['success'] = env._check_success()
                    elif 'success' not in episode_data or not episode_data['success']:
                        # Fallback: infer success from positive reward
                        episode_data['success'] = reward > 0 or episode_data['total_reward'] > 0
                
                # Classify termination reason
                episode_data['termination_reason'] = (
                    'success' if episode_data['success'] 
                    else ('failure' if done else 'timeout')
                )
                break
        
        # Compute derived metrics
        episode_data['episode_length'] = episode_data['step_count']
        episode_data['success_rate'] = 1.0 if episode_data['success'] else 0.0
        episode_data['safety_rate'] = 1.0 - (
            episode_data['safety_violations'] / max(episode_data['step_count'], 1)
        )
        
        # Action smoothness = average change between consecutive actions
        if action_diffs:
            episode_data['action_smoothness'] = float(np.mean(action_diffs))
        
        episode_data['end_time'] = time.time()
        episode_data['episode_duration'] = episode_data['end_time'] - episode_data['start_time']
        
        return episode_data
    
    def _compute_final_metrics(self) -> dict:
        """
        Compute comprehensive evaluation metrics from all episode results.
        
        This method takes all individual episode results and computes:
        1. Basic performance statistics (mean, std, min, max)
        2. Success and safety metrics
        3. Action efficiency analysis
        4. Reward component breakdown
        5. Termination reason distribution
        6. Composite performance score
        
        The composite score combines success, safety, and efficiency with
        configurable weights to provide a single ranking metric.
        
        Returns:
            Dictionary with complete evaluation results
        """
        if not self.episode_results:
            return {}
        
        # Extract data arrays for statistical analysis
        total_rewards = [ep['total_reward'] for ep in self.episode_results]
        episode_lengths = [ep['episode_length'] for ep in self.episode_results]
        successes = [ep['success'] for ep in self.episode_results]
        safety_rates = [ep['safety_rate'] for ep in self.episode_results]
        
        # Action statistics across all episodes
        all_action_magnitudes = []
        all_action_smoothness = []
        for ep in self.episode_results:
            all_action_magnitudes.extend(ep['action_magnitudes'])
            if ep['action_smoothness'] > 0:
                all_action_smoothness.append(ep['action_smoothness'])
        
        # Comprehensive results dictionary
        results = {
            # Core performance metrics
            'success_rate': float(np.mean(successes)),
            'success_rate_std': float(np.std(successes)),
            'average_reward': float(np.mean(total_rewards)),
            'reward_std': float(np.std(total_rewards)),
            'median_reward': float(np.median(total_rewards)),
            'min_reward': float(np.min(total_rewards)),
            'max_reward': float(np.max(total_rewards)),
            
            # Episode length statistics  
            'average_episode_length': float(np.mean(episode_lengths)),
            'episode_length_std': float(np.std(episode_lengths)),
            'median_episode_length': float(np.median(episode_lengths)),
            
            # Safety metrics
            'average_safety_rate': float(np.mean(safety_rates)),
            'safety_rate_std': float(np.std(safety_rates)),
            'total_safety_violations': sum(ep['safety_violations'] for ep in self.episode_results),
            
            # Efficiency metrics (lower action magnitudes = more efficient)
            'average_action_magnitude': float(np.mean(all_action_magnitudes)) if all_action_magnitudes else 0.0,
            'action_magnitude_std': float(np.std(all_action_magnitudes)) if all_action_magnitudes else 0.0,
            'average_action_smoothness': float(np.mean(all_action_smoothness)) if all_action_smoothness else 0.0,
            
            # Detailed analysis
            'termination_reasons': self._analyze_termination_reasons(),
            'reward_components': self._analyze_reward_components(),
            
            # Evaluation metadata
            'num_episodes': len(self.episode_results),
            'total_evaluation_time': self.evaluation_end_time - self.evaluation_start_time,
            'episodes_per_second': len(self.episode_results) / (self.evaluation_end_time - self.evaluation_start_time),
        }
        
        # Composite score: weighted combination of success, safety, and efficiency
        # This provides a single number for ranking different algorithms
        efficiency_score = 1.0 - min(results['average_action_magnitude'] / 10.0, 1.0)
        results['composite_score'] = (
            results['success_rate'] * self.config.success_weight +
            results['average_safety_rate'] * self.config.safety_weight +
            efficiency_score * self.config.efficiency_weight
        )
        
        return results
    
    def _analyze_termination_reasons(self) -> dict:
        """
        Analyze the distribution of why episodes ended.
        
        This helps understand agent behavior:
        - High 'success' rate = agent completes tasks well
        - High 'timeout' rate = agent is slow or gets stuck
        - High 'failure' rate = agent makes mistakes
        """
        reasons = [ep['termination_reason'] for ep in self.episode_results]
        unique_reasons = set(reasons)
        return {reason: reasons.count(reason) / len(reasons) for reason in unique_reasons}
    
    def _analyze_reward_components(self) -> dict:
        """
        Analyze individual reward components across episodes.
        
        This breaks down the total reward into its components (from your reward manager)
        to understand what the agent is good/bad at. For example:
        - High 'action_penalty' = agent uses too much energy
        - Low 'task_progress' = agent not making progress
        - High 'safety_reward' = agent is being safe
        """
        if not self.episode_results or not self.episode_results[0]['reward_components']:
            return {}
        
        # Find all reward component names across episodes
        all_components = set()
        for ep in self.episode_results:
            all_components.update(ep['reward_components'].keys())
        
        # Compute statistics for each component
        component_analysis = {}
        for component in all_components:
            values = []
            for ep in self.episode_results:
                if component in ep['reward_components']:
                    values.append(ep['reward_components'][component])
            
            if values:
                component_analysis[component] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values))
                }
        
        return component_analysis
    
    def _print_evaluation_summary(self, results: dict):
        """Print formatted evaluation summary to console."""
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        print(f"Episodes: {results['num_episodes']}")
        print(f"Success Rate: {results['success_rate']:.2%} ± {results['success_rate_std']:.3f}")
        print(f"Average Reward: {results['average_reward']:.2f} ± {results['reward_std']:.3f}")
        print(f"Safety Rate: {results['average_safety_rate']:.2%} ± {results['safety_rate_std']:.3f}")
        print(f"Composite Score: {results['composite_score']:.3f}")
        print(f"Evaluation Time: {results['total_evaluation_time']:.1f}s ({results['episodes_per_second']:.1f} eps/s)")
        
        if results['reward_components']:
            print("\nReward Components:")
            for component, stats in results['reward_components'].items():
                print(f"  {component}: {stats['mean']:.3f} ± {stats['std']:.3f}")
        
        print("\nTermination Reasons:")
        for reason, fraction in results['termination_reasons'].items():
            print(f"  {reason}: {fraction:.2%}")
        
        print("="*60)
    
    def get_evaluation_summary(self) -> dict:
        """Get summary of evaluation results."""
        if not self.episode_results:
            return {"error": "No evaluation results available"}
        
        return self._compute_final_metrics()
    
    def save_results(self, filepath: str):
        """Save detailed results to JSON file."""
        import json
        
        if not self.episode_results:
            print("No results to save")
            return
            
        # Prepare data for saving
        save_data = {
            'config': {
                'num_episodes': self.config.num_episodes,
                'max_steps_per_episode': self.config.max_steps_per_episode,
                'seed': self.config.seed,
                'deterministic': self.config.deterministic
            },
            'summary': self._compute_final_metrics(),
            'episode_details': self.episode_results
        }
        
        # Create directory if needed
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(save_data, f, indent=2)
        
        print(f"Results saved to {filepath}")