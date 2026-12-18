"""Exercise real ACT checkpoint loading and Zenoh playback across two episodes."""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import cast

import numpy as np
from lerobot.inference import FeatureSpec, RemoteInferenceConfig

from agxcave.agxrl.lerobot.agxcave_robot import AgxCaveRobot
from agxcave.agxrl.lerobot.async_inference import AgxCaveRobotClient
from agxcave.agxrl.lerobot.remote_contract import save_server_config
from lerobot_remote_helpers import SimulationRobot, contract, save_act_checkpoint


def test_real_act_server_and_remote_playback(tmp_path):
    model = tmp_path / "model"
    save_act_checkpoint(model)
    deployment = contract()
    deployment.model.repo_or_path = str(model)
    deployment.features.append(
        FeatureSpec("observation.environment_state", (2,), "float32", names=("object", "target"), semantics="task-v1")
    )
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    endpoint = f"tcp/127.0.0.1:{port}"
    deployment.zenoh.listen_endpoints = [endpoint]
    path = tmp_path / "deployment.yaml"
    save_server_config(deployment, path)

    class Robot(SimulationRobot):
        def __init__(self):
            super().__init__()
            self.features["observation.environment_state"] = {
                "shape": (2,),
                "dtype": "float32",
                "names": ["object", "target"],
            }

        def get_observation(self):
            return {
                **super().get_observation(),
                "observation.environment_state.object": 0.0,
                "observation.environment_state.target": 0.0,
            }

    robot = Robot()
    client = AgxCaveRobotClient(
        RemoteInferenceConfig(endpoint=endpoint, deployment="test", semantics="task-v1"),
        cast(AgxCaveRobot, robot),
        deployment,
        num_episodes=2,
    )
    log = tmp_path / "server.log"
    with log.open("w") as stream:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "agxcave.cli.cli",
                "play-async",
                "lerobot",
                "server",
                "--config",
                str(path),
            ],
            cwd=Path(__file__).resolve().parents[1],
            stdout=stream,
            stderr=subprocess.STDOUT,
            env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
    try:
        # A fresh Windows process can take longer than 30 seconds to import the policy stack.
        startup_timeout = 120
        deadline = time.monotonic() + startup_timeout
        while "Policy server ready" not in log.read_text():
            assert process.poll() is None, log.read_text()
            assert time.monotonic() < deadline, (
                f"Policy server did not become ready in {startup_timeout}s.\n{log.read_text()}"
            )
            time.sleep(0.01)
        client.start("test ACT")
        client.control_loop()
        assert robot.episode_index == 2 and robot.reset_seeds == [11]
        assert len(robot.actions) == 4 and all(np.isfinite(action) for _, action in robot.actions)
        assert client.client is not None  # start must admit the remote session.
        assert client.client.artifact_identity
    finally:
        try:
            client.stop()
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
    assert robot.disconnected
    assert "Session admitted" in log.read_text()
