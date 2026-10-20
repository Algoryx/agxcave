import numpy as np
import pytest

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
