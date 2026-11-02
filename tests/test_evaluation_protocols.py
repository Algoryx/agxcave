from types import SimpleNamespace

import numpy as np
import pytest

from agxcave.agxenvs.evaluation import protocols
from agxcave.agxenvs.evaluation.protocols import EvaluationConfig, StandardEvaluationProtocol


class _Env:
    """Two-step episode that records the actions it receives."""

    def __init__(self):
        self.actions: list[np.ndarray] = []

    def reset(self):
        self.actions.clear()
        return np.zeros(1), {}

    def step(self, action):
        self.actions.append(action)
        done = len(self.actions) == 2
        return np.zeros(1), 1.0, done, False, {}


class _PredictAgent:
    def __init__(self):
        self.deterministic: list[bool] = []

    def predict(self, obs, deterministic: bool):
        self.deterministic.append(deterministic)
        return np.array([1.0]), None


class _ActAgent:
    def act(self, obs):
        return np.array([2.0])


class _PredictAndActAgent(_PredictAgent):
    def act(self, obs):
        raise AssertionError("predict() takes precedence over act()")


def _function_agent(obs):
    return np.array([3.0])


def _evaluate(agent, env: _Env) -> dict:
    protocol = StandardEvaluationProtocol(EvaluationConfig(num_episodes=1, max_steps_per_episode=5, verbose=False))
    return protocol.evaluate_agent(agent, env)


def test_predict_agent_is_called_with_deterministic_flag():
    agent = _PredictAgent()
    env = _Env()

    results = _evaluate(agent, env)

    assert agent.deterministic == [True, True]
    assert [a.tolist() for a in env.actions] == [[1.0], [1.0]]
    assert results["average_episode_length"] == 2.0


def test_act_agent_is_used():
    env = _Env()

    _evaluate(_ActAgent(), env)

    assert [a.tolist() for a in env.actions] == [[2.0], [2.0]]


def test_function_agent_is_called():
    env = _Env()

    _evaluate(_function_agent, env)

    assert [a.tolist() for a in env.actions] == [[3.0], [3.0]]


def test_predict_takes_precedence_over_act():
    agent = _PredictAndActAgent()
    env = _Env()

    _evaluate(agent, env)

    assert [a.tolist() for a in env.actions] == [[1.0], [1.0]]


def test_invalid_agent_raises_value_error():
    with pytest.raises(ValueError, match="Agent must have"):
        _evaluate(object(), _Env())


@pytest.mark.parametrize(
    "wall_times",
    [(1000.0, 1000.0, 1000.0, 1000.0), (1000.0, 999.0, 998.0, 997.0)],
    ids=["frozen-wall-clock", "backward-wall-clock"],
)
def test_elapsed_metrics_use_monotonic_time_and_preserve_timestamps(monkeypatch, wall_times):
    wall_clock = iter(wall_times)
    counter = iter((10.0, 10.1, 10.3, 10.5))
    monkeypatch.setattr(
        protocols,
        "time",
        SimpleNamespace(time=lambda: next(wall_clock), perf_counter=lambda: next(counter)),
    )
    protocol = StandardEvaluationProtocol(EvaluationConfig(num_episodes=1, verbose=False))

    results = protocol.evaluate_agent(_function_agent, _Env())

    assert results["total_evaluation_time"] == pytest.approx(0.5)
    assert results["episodes_per_second"] == pytest.approx(2.0)
    assert protocol.evaluation_start_time == wall_times[0]
    assert protocol.evaluation_end_time == wall_times[3]
    episode = protocol.episode_results[0]
    assert episode["start_time"] == wall_times[1]
    assert episode["end_time"] == wall_times[2]
    assert episode["episode_duration"] == pytest.approx(0.2)
    assert protocol.get_evaluation_summary() == results


def test_evaluation_handles_a_counter_that_does_not_advance(monkeypatch):
    monkeypatch.setattr(protocols, "time", SimpleNamespace(time=lambda: 1000.0, perf_counter=lambda: 10.0))
    protocol = StandardEvaluationProtocol(EvaluationConfig(num_episodes=1, verbose=False))

    results = protocol.evaluate_agent(_function_agent, _Env())

    assert results["total_evaluation_time"] == 0.0
    assert results["episodes_per_second"] == 0.0
    assert protocol.episode_results[0]["episode_duration"] == 0.0


def test_repeated_evaluation_replaces_elapsed_metrics(monkeypatch):
    counter = iter((10.0, 10.1, 10.3, 10.5, 20.0, 20.1, 20.3, 22.0))
    monkeypatch.setattr(protocols, "time", SimpleNamespace(time=lambda: 1000.0, perf_counter=lambda: next(counter)))
    protocol = StandardEvaluationProtocol(EvaluationConfig(num_episodes=1, verbose=False))

    first = protocol.evaluate_agent(_function_agent, _Env())
    second = protocol.evaluate_agent(_function_agent, _Env())

    assert first["total_evaluation_time"] == pytest.approx(0.5)
    assert second["total_evaluation_time"] == pytest.approx(2.0)
    assert second["episodes_per_second"] == pytest.approx(0.5)
    assert second["num_episodes"] == 1
    assert protocol.get_evaluation_summary() == second
