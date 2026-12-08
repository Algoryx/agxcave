"""Controlled peers and simulation doubles implementing the remote playback contracts."""

from threading import Event
from types import SimpleNamespace

import torch
from lerobot.inference import ActionChunk, ActionProvenance, ExecutionMode, FeatureSpec, PolicyCapabilities
from lerobot.remote_inference import ExecutionConfig, ModelConfig, ServerConfig
from lerobot.transport import ZenohConfig


STATE = FeatureSpec("observation.state", (2,), "float32", names=("joint_0", "joint_1"), semantics="task-v1")
ACTION = FeatureSpec("action", (1,), "float32", names=("motor",), semantics="task-v1")


def contract():
    return ServerConfig(
        deployment="test",
        semantics="task-v1",
        robot_type="task",
        features=[STATE],
        action_feature=ACTION,
        model=ModelConfig(repo_or_path="unused", device="cpu"),
        execution=ExecutionConfig(action_fps=100),
        zenoh=ZenohConfig(listen_endpoints=["tcp/127.0.0.1:7447"]),
    )


class ControlledClient:
    def __init__(self):
        self.capabilities = PolicyCapabilities((ExecutionMode.CHUNK,), 8, 8, 0.01, (STATE,), ACTION)
        self.descriptor = {"limits": {"max_input_chars": 4096}}
        self.blend_indices = ()
        self.instance_id = "instance"
        self.artifact_identity = "artifact"
        self.session_id = "session"
        self.present = True
        self.closed = Event()
        self.action_started = Event()
        self.action_release = Event()
        self.action_release.set()
        self.control_started = Event()
        self.control_release = Event()
        self.control_release.set()
        self.controls = []
        self.requests = []
        self.error = None

    def admit(self, **kwargs):
        self.admission = kwargs
        self.control("reset", 0)

    def control(self, operation, generation, *, cancelled=None):
        self.controls.append((operation, generation))
        self.control_started.set()
        if not self.control_release.wait(2):
            raise TimeoutError("reset acknowledgement deadline exceeded")

    def infer(self, request, *, cancelled):
        self.requests.append(request)
        self.action_started.set()
        if not self.action_release.wait(2):
            raise TimeoutError("action response deadline exceeded")
        if self.error:
            raise self.error
        # Deliberately allow a late completion after cancellation to test rejection.
        return ActionChunk(
            None,
            torch.full((8, 1), float(request.generation + 1)),
            ActionProvenance(request.observation.capture_time, request.observation.task),
            8,
        )

    def close(self):
        self.closed.set()


class SimulationRobot:
    def __init__(self, steps_per_episode=2, close_after_waits=None):
        self.config = SimpleNamespace(task="task", seed=10)
        self.features = {
            "observation.state": {"shape": (2,), "names": ["joint_0", "joint_1"], "dtype": "float32"},
            "action": {"shape": (1,), "names": ["motor"], "dtype": "float32"},
        }
        self.action_names = ["motor"]
        self.control_dt = 0.01
        self.last_terminated = False
        self.last_truncated = False
        self.episode_index = 0
        self.steps_per_episode = steps_per_episode
        self.close_after_waits = close_after_waits
        self.steps = 0
        self.waits = 0
        self.actions = []
        self.reset_seeds = []
        self.connected = False
        self.disconnected = False

    def connect(self):
        self.connected = True

    def get_observation(self):
        return {"observation.state.joint_0": float(self.steps), "observation.state.joint_1": float(self.episode_index)}

    def send_action(self, action):
        self.actions.append((self.episode_index, action["motor"]))
        self.steps += 1
        if self.steps >= self.steps_per_episode:
            self.last_truncated = True
            self.episode_index += 1
        return action

    def reset(self, seed=None):
        self.reset_seeds.append(seed)
        self.last_truncated = self.last_terminated = False
        self.steps = 0

    def hold(self):
        pass

    def render_wait(self):
        from agxcave.agxenvs.sim.simulation_context import ExitException

        if self.close_after_waits is not None and self.waits >= self.close_after_waits:
            raise ExitException("agxRender viewer session ended")
        self.waits += 1

    def disconnect(self):
        self.disconnected = True


def save_act_checkpoint(model):
    """Save a small ACT model and its real processors without downloading weights."""
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.configs.types import NormalizationMode
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    cfg = ACTConfig(
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (2,)),
            "observation.environment_state": PolicyFeature(FeatureType.ENV, (2,)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (1,))},
        device="cpu",
        chunk_size=8,
        n_action_steps=8,
        dim_model=16,
        n_heads=2,
        dim_feedforward=32,
        n_encoder_layers=1,
        n_decoder_layers=1,
        use_vae=False,
        pretrained_backbone_weights=None,
        dropout=0,
        normalization_mapping={
            "STATE": NormalizationMode.IDENTITY,
            "ENV": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.IDENTITY,
        },
    )
    ACTPolicy(cfg).save_pretrained(model)
    preprocessor, postprocessor = make_pre_post_processors(cfg)
    preprocessor.save_pretrained(model)
    postprocessor.save_pretrained(model)
