#!/usr/bin/env python3
"""
Comprehensive benchmarking example for AGX Cave environments.

This script demonstrates how to use the new benchmarking and evaluation framework
to evaluate and compare different algorithms on AGX Cave tasks.

Features demonstrated:
1. Single agent evaluation with detailed metrics
2. Multi-algorithm benchmarking with statistical comparison  
3. Real-time metrics collection during training
4. Integration with wandb logging
5. Report generation and result saving

Usage:
    python benchmark_example.py [--env ENV_NAME] [--wandb] [--quick]
    
Examples:
    python benchmark_example.py --env AgxCave-Rock-Capturing-v0
    python benchmark_example.py --env AgxCave-Rock-Capturing-v0 --wandb --quick
"""

import argparse
import gymnasium as gym
import numpy as np
from pathlib import Path

# Import the new evaluation framework
from agxcave.agxenvs.evaluation import (
    StandardEvaluationProtocol,
    EvaluationConfig,
    BenchmarkSuite, 
    BenchmarkConfig,
    MetricsCollector,
    save_results,
    integrate_with_wandb,
    create_quick_benchmark_script
)


def create_dummy_agents():
    """
    Create dummy agents for demonstration purposes.
    
    In practice, you would replace these with your trained SB3 models
    or custom agents.
    
    Returns:
        Dictionary of {agent_name: agent} pairs
    """
    
    # Agent 1: Random agent (baseline)
    def random_agent(obs):
        # This simulates a random policy
        if hasattr(obs, 'shape'):
            action_dim = 4  # Typical for excavator tasks
            return np.random.uniform(-1, 1, action_dim)
        else:
            return np.random.uniform(-1, 1, 4)
    
    # Agent 2: Simple heuristic agent
    def heuristic_agent(obs):
        # This simulates a simple rule-based agent
        # In practice, you might have domain-specific heuristics
        if hasattr(obs, 'shape') and len(obs.shape) > 0:
            # Use some observation features to make decisions
            action = np.zeros(4)
            action[0] = np.clip(obs[0] * 0.5, -1, 1)  # Use first obs feature
            action[1] = np.clip(obs[1] * 0.3, -1, 1) if len(obs) > 1 else 0.0
            return action
        else:
            return np.array([0.1, 0.2, 0.0, -0.1])
    
    # Agent 3: Slightly better random agent
    def smart_random_agent(obs):
        # This simulates a slightly better random policy
        # that avoids extreme actions
        action = np.random.uniform(-0.7, 0.7, 4)
        return action
    
    # Agent 4: Conservative agent (small actions)
    def conservative_agent(obs):
        # This simulates an agent that takes small, safe actions
        return np.random.uniform(-0.3, 0.3, 4)
    
    return {
        'Random': random_agent,
        'Heuristic': heuristic_agent,
        'Smart_Random': smart_random_agent,
        'Conservative': conservative_agent
    }


def load_trained_models():
    """
    Load trained SB3 models if available.
    
    This function demonstrates how you would load your actual trained models.
    Replace the paths and model types with your actual models.
    
    Returns:
        Dictionary of {model_name: model} pairs, or empty dict if no models found
    """
    models = {}
    
    # Example of loading SB3 models (uncomment and modify paths as needed)
    """
    try:
        from stable_baselines3 import PPO, SAC
        
        # Load PPO model
        ppo_path = "path/to/your/ppo_model.zip"
        if Path(ppo_path).exists():
            models['PPO'] = PPO.load(ppo_path)
            print(f"Loaded PPO model from {ppo_path}")
        
        # Load SAC model
        sac_path = "path/to/your/sac_model.zip"
        if Path(sac_path).exists():
            models['SAC'] = SAC.load(sac_path)
            print(f"Loaded SAC model from {sac_path}")
            
    except ImportError:
        print("SB3 not available for model loading")
    except Exception as e:
        print(f"Error loading models: {e}")
    """
    
    return models


def demo_single_evaluation(env_name: str = "AgxCave-Rock-Capturing-v0"):
    """
    Demonstrate evaluation of a single agent with detailed analysis.
    
    This shows how to use StandardEvaluationProtocol for comprehensive
    evaluation of a single algorithm.
    """
    print("\n" + "="*60)
    print("DEMO 1: Single Agent Evaluation")
    print("="*60)
    
    # Create environment
    try:
        env = gym.make(env_name)
        print(f"Created environment: {env_name}")
    except Exception as e:
        print(f"Error creating environment {env_name}: {e}")
        print("Using fallback environment creation...")
        # Fallback - you might need to adjust this based on your env setup
        return
    
    # Create a simple test agent
    def test_agent(obs):
        return env.action_space.sample()
    
    # Configure evaluation
    config = EvaluationConfig(
        num_episodes=20,              # Run 20 episodes for demo
        max_steps_per_episode=500,    # Max 500 steps per episode
        seed=42,                      # Fixed seed for reproducibility
        verbose=True,                 # Show progress
        deterministic=False           # Allow stochastic actions
    )
    
    # Run evaluation
    protocol = StandardEvaluationProtocol(config)
    results = protocol.evaluate_agent(test_agent, env)
    
    # Save results
    save_results(results, "demo_results/single_evaluation.json")
    
    print(f"\nEvaluation completed!")
    print(f"Results saved to: demo_results/single_evaluation.json")
    
    env.close()
    return results


def demo_benchmark_suite(env_name: str = "AgxCave-Rock-Capturing-v0", quick: bool = False):
    """
    Demonstrate multi-algorithm benchmarking with statistical comparison.
    
    This shows how to use BenchmarkSuite to compare multiple algorithms
    with proper statistical analysis.
    """
    print("\n" + "="*60)
    print("DEMO 2: Multi-Algorithm Benchmark Suite")
    print("="*60)
    
    # Create environment factory
    def make_env():
        try:
            return gym.make(env_name)
        except Exception as e:
            print(f"Error creating environment: {e}")
            # You might need to create a fallback here
            raise
    
    # Configure benchmark
    if quick:
        # Quick demo settings
        config = BenchmarkConfig(
            num_evaluation_runs=2,      # 2 runs for quick demo
            episodes_per_run=10,        # 10 episodes per run
            max_steps_per_episode=200,  # Shorter episodes
            verbose=True
        )
    else:
        # Full benchmark settings
        config = BenchmarkConfig(
            num_evaluation_runs=3,      # 3 independent runs
            episodes_per_run=25,        # 25 episodes per run
            max_steps_per_episode=500,  # 500 steps per episode
            max_parallel_jobs=2,        # Run 2 algorithms in parallel
            verbose=True
        )
    
    # Create benchmark suite
    suite = BenchmarkSuite(config)
    
    # Add algorithms
    print("Adding algorithms to benchmark suite...")
    
    # Add dummy agents (replace with your trained models)
    dummy_agents = create_dummy_agents()
    for name, agent in dummy_agents.items():
        suite.add_algorithm(name, agent)
    
    # Try to add trained models if available
    trained_models = load_trained_models()
    for name, model in trained_models.items():
        suite.add_algorithm(name, model)
    
    # Run benchmark
    print(f"\nStarting benchmark with {len(suite.algorithms)} algorithms...")
    results = suite.run_benchmark(make_env)
    
    # Generate and save reports
    output_dir = Path("demo_results")
    output_dir.mkdir(exist_ok=True)
    
    suite.save_results(output_dir / "benchmark_results.json")
    suite.generate_report(output_dir / "benchmark_report.txt")
    
    print(f"\nBenchmark completed!")
    print(f"Results saved to: {output_dir}/")
    
    return results


def demo_metrics_collection(env_name: str = "AgxCave-Rock-Capturing-v0"):
    """
    Demonstrate real-time metrics collection during training/evaluation.
    
    This shows how to use MetricsCollector to track performance metrics
    in real-time during training loops.
    """
    print("\n" + "="*60)
    print("DEMO 3: Real-time Metrics Collection")
    print("="*60)
    
    # Create environment
    try:
        env = gym.make(env_name)
        print(f"Created environment: {env_name}")
    except Exception as e:
        print(f"Error creating environment: {e}")
        return
    
    # Create metrics collector
    collector = MetricsCollector(buffer_size=1000)
    
    # Create a simple agent
    def training_agent(obs):
        return env.action_space.sample()
    
    print("Running episodes with metrics collection...")
    
    # Simulate training/evaluation loop
    num_episodes = 15
    for episode in range(num_episodes):
        # Start episode tracking
        collector.start_episode()
        
        obs, info = env.reset()
        total_reward = 0
        
        # Run episode
        for step in range(200):  # Max 200 steps per episode
            action = training_agent(obs)
            obs, reward, done, truncated, info = env.step(action)
            
            # Record step metrics
            collector.record_step(action, reward, info)
            total_reward += reward
            
            if done or truncated:
                break
        
        # End episode (simulate success/failure randomly for demo)
        success = total_reward > 0  # Simple success criterion
        termination_reason = 'success' if success else 'failure'
        collector.end_episode(success=success, termination_reason=termination_reason)
        
        # Print progress every 5 episodes
        if (episode + 1) % 5 == 0:
            recent_stats = collector.get_recent_stats(episodes=5)
            print(f"Episodes {episode-4}-{episode+1}: "
                  f"Success Rate = {recent_stats['success_rate']:.1%}, "
                  f"Avg Reward = {recent_stats['episode_reward']['mean']:.2f}")
    
    # Get final statistics
    print("\nFinal Statistics:")
    collector.print_summary(episodes=num_episodes)
    
    # Get data formatted for wandb logging
    wandb_data = collector.get_wandb_logs(episodes=num_episodes)
    print(f"\nWandB-ready metrics: {len(wandb_data)} keys")
    
    env.close()
    return collector


def demo_wandb_integration(results: dict, project_name: str = "agxcave-demo"):
    """
    Demonstrate integration with Weights & Biases logging.
    """
    print("\n" + "="*60) 
    print("DEMO 4: Weights & Biases Integration")
    print("="*60)
    
    try:
        integrate_with_wandb(
            results=results,
            project_name=project_name,
            run_name="benchmark_demo",
            tags=["demo", "benchmark", "agxcave"]
        )
    except Exception as e:
        print(f"W&B integration demo skipped: {e}")


def main():
    """Main function demonstrating the complete benchmarking framework."""
    
    parser = argparse.ArgumentParser(description="AGX Cave Benchmarking Demo")
    parser.add_argument("--env", default="AgxCave-Rock-Capturing-v0", 
                       help="Environment name to benchmark")
    parser.add_argument("--wandb", action="store_true",
                       help="Enable wandb logging demo")
    parser.add_argument("--quick", action="store_true",
                       help="Run quick demo with fewer episodes")
    parser.add_argument("--skip-single", action="store_true",
                       help="Skip single agent evaluation demo")
    parser.add_argument("--skip-benchmark", action="store_true",
                       help="Skip benchmark suite demo")
    parser.add_argument("--skip-metrics", action="store_true", 
                       help="Skip metrics collection demo")
    
    args = parser.parse_args()
    
    print("AGX CAVE BENCHMARKING & EVALUATION DEMO")
    print("="*60)
    print(f"Environment: {args.env}")
    print(f"Quick mode: {args.quick}")
    print(f"W&B logging: {args.wandb}")
    
    # Create output directory
    output_dir = Path("demo_results")
    output_dir.mkdir(exist_ok=True)
    
    results_collection = {}
    
    try:
        # Demo 1: Single agent evaluation
        if not args.skip_single:
            single_results = demo_single_evaluation(args.env)
            if single_results:
                results_collection['single_evaluation'] = single_results
        
        # Demo 2: Multi-algorithm benchmark
        if not args.skip_benchmark:
            benchmark_results = demo_benchmark_suite(args.env, args.quick)
            if benchmark_results:
                results_collection['benchmark_suite'] = benchmark_results
        
        # Demo 3: Metrics collection
        if not args.skip_metrics:
            collector = demo_metrics_collection(args.env)
            if collector:
                metrics_stats = collector.get_recent_stats()
                results_collection['metrics_collection'] = metrics_stats
        
        # Demo 4: W&B integration
        if args.wandb and results_collection:
            # Use benchmark results for W&B demo
            demo_results = results_collection.get('benchmark_suite', 
                                                results_collection.get('single_evaluation', {}))
            if demo_results:
                demo_wandb_integration(demo_results)
        
        # Generate quick benchmark script
        print("\n" + "="*60)
        print("BONUS: Quick Benchmark Script Generation")
        print("="*60)
        
        script_path = create_quick_benchmark_script(args.env, "benchmark_results")
        print(f"Benchmark script generated: {script_path}")
        
        print("\n" + "="*60)
        print("DEMO COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"All results saved to: {output_dir}/")
        print("\nNext steps:")
        print("1. Replace dummy agents with your trained SB3 models")
        print("2. Customize evaluation configurations for your needs")
        print("3. Integrate metrics collection into your training loops")
        print("4. Use the benchmark suite for algorithm comparison")
        
    except Exception as e:
        print(f"\nDemo failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())