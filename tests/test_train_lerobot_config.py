import importlib.util
from pathlib import Path

from omegaconf import OmegaConf

from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.optim import AdamWConfig
from lerobot.transforms import ImageTransformConfig, ImageTransformsConfig


def load_train_lerobot_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "imitation_learning" / "train_lerobot.py"
    spec = importlib.util.spec_from_file_location("train_lerobot", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class FakeLeRobotDatasetMetadata:
    def __init__(self, repo_id, root):
        self.repo_id = repo_id
        self.root = root
        self.features = {
            "observation.images.first_person_view": {
                "dtype": "image",
                "shape": (3, 96, 96),
                "names": ["channels", "height", "width"],
            },
            "observation.state": {
                "dtype": "float32",
                "shape": (2,),
                "names": ["joint_0", "joint_1"],
            },
            "action": {
                "dtype": "float32",
                "shape": (1,),
                "names": ["action_0"],
            },
        }


def test_make_lerobot_image_transforms_config_builds_nested_transform_configs():
    module = load_train_lerobot_module()
    cfg = OmegaConf.create(
        {
            "enable": True,
            "max_num_transforms": 1,
            "random_order": True,
            "tfs": {
                "brightness": {
                    "weight": 0.5,
                    "type": "ColorJitter",
                    "kwargs": {"brightness": [0.8, 1.2]},
                },
                "sharpness": {
                    "weight": 1.0,
                    "type": "SharpnessJitter",
                    "kwargs": {"sharpness": [0.5, 1.5]},
                },
            },
        }
    )

    image_transforms = module.make_lerobot_image_transforms_config(cfg)

    assert isinstance(image_transforms, ImageTransformsConfig)
    assert image_transforms.enable is True
    assert image_transforms.max_num_transforms == 1
    assert image_transforms.random_order is True
    assert all(isinstance(transform_cfg, ImageTransformConfig) for transform_cfg in image_transforms.tfs.values())
    assert image_transforms.tfs["brightness"].type == "ColorJitter"
    assert image_transforms.tfs["brightness"].kwargs == {"brightness": [0.8, 1.2]}


def test_make_lerobot_dataset_config_builds_nested_image_transform_configs():
    module = load_train_lerobot_module()
    cfg = OmegaConf.create(
        {
            "image_transforms": {
                "enable": True,
                "tfs": {
                    "brightness": {
                        "weight": 0.5,
                        "type": "ColorJitter",
                        "kwargs": {"brightness": [0.8, 1.2]},
                    },
                },
            }
        }
    )

    dataset_config = module.make_lerobot_dataset_config(cfg, "agx/test", "datasets/agx/test")

    assert isinstance(dataset_config, DatasetConfig)
    assert isinstance(dataset_config.image_transforms.tfs["brightness"], ImageTransformConfig)
    assert dataset_config.image_transforms.tfs["brightness"].kwargs == {"brightness": [0.8, 1.2]}


def test_make_lerobot_train_pipeline_config_with_missing_optional_sections(monkeypatch, tmp_path):
    module = load_train_lerobot_module()
    monkeypatch.setattr(module, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)
    cfg = OmegaConf.create(
        {
            "output_dir": str(tmp_path / "outputs"),
            "on_exist": "error",
            "device": "cpu",
            "dataset_root": str(tmp_path / "datasets"),
            "dataset_id": "agx/test",
            "policy": {
                "type": "groot",
                "pretrained_path": None,
                "push_to_hub": False,
            },
        }
    )

    train_cfg, _ = module.make_lerobot_train_pipeline_config(cfg)

    assert isinstance(train_cfg, TrainPipelineConfig)
    assert train_cfg.dataset.repo_id == "agx/test"
    assert train_cfg.dataset.root == str(tmp_path / "datasets" / "agx" / "test")
    assert train_cfg.policy.type == "groot"
    assert train_cfg.policy.device == "cpu"
    assert train_cfg.optimizer is not None
    assert train_cfg.scheduler is not None


def test_make_lerobot_train_pipeline_config_defaults_output_dir(monkeypatch, tmp_path):
    module = load_train_lerobot_module()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)
    monkeypatch.setattr(module.time, "strftime", lambda fmt: "2026-07-03-12-34-56")
    cfg = OmegaConf.create(
        {
            "output_dir": None,
            "on_exist": "error",
            "device": "cpu",
            "dataset_root": "datasets",
            "dataset_id": "agx/test",
            "policy": {
                "type": "groot",
                "pretrained_path": None,
                "push_to_hub": False,
            },
        }
    )

    train_cfg, _ = module.make_lerobot_train_pipeline_config(cfg)

    assert train_cfg.output_dir == Path("outputs/groot/agx/test/2026-07-03-12-34-56")


def test_make_lerobot_train_pipeline_config_with_present_optional_sections(monkeypatch, tmp_path):
    module = load_train_lerobot_module()
    monkeypatch.setattr(module, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)
    cfg = OmegaConf.create(
        {
            "output_dir": str(tmp_path / "outputs"),
            "on_exist": "error",
            "device": "cpu",
            "dataset_root": str(tmp_path / "datasets"),
            "dataset_id": "agx/test",
            "policy": {
                "type": "groot",
                "pretrained_path": "outputs/pretrained",
                "push_to_hub": False,
            },
            "steps": 123,
            "batch_size": 4,
            "job_name": "unit_test",
            "use_policy_training_preset": False,
            "optimizer": {
                "type": "adamw",
                "lr": 0.0003,
                "betas": [0.9, 0.95],
                "eps": 1e-8,
                "weight_decay": 0.01,
                "grad_clip_norm": 5.0,
            },
            "dataset": {
                "episodes": [0, 2],
                "image_transforms": {
                    "enable": True,
                    "max_num_transforms": 1,
                    "tfs": {
                        "brightness": {
                            "weight": 0.5,
                            "type": "ColorJitter",
                            "kwargs": {"brightness": [0.8, 1.2]},
                        },
                    },
                },
            },
            "eval": {"n_episodes": 2, "batch_size": 1},
            "wandb": {"enable": True, "project": "unit-test", "mode": "offline"},
            "peft": {"target_modules": "all-linear", "r": 8},
        }
    )

    train_cfg, _ = module.make_lerobot_train_pipeline_config(cfg)

    assert isinstance(train_cfg.optimizer, AdamWConfig)
    assert train_cfg.optimizer.lr == 0.0003
    assert train_cfg.optimizer.betas == [0.9, 0.95]
    assert train_cfg.steps == 123
    assert train_cfg.batch_size == 4
    assert train_cfg.job_name == "unit_test"
    assert train_cfg.use_policy_training_preset is False
    assert train_cfg.dataset.episodes == [0, 2]
    assert train_cfg.dataset.image_transforms.enable is True
    assert isinstance(train_cfg.dataset.image_transforms.tfs["brightness"], ImageTransformConfig)
    assert train_cfg.eval.n_episodes == 2
    assert train_cfg.wandb.enable is True
    assert train_cfg.peft.r == 8


def test_make_lerobot_train_pipeline_config_loads_policy_path_with_overrides(monkeypatch, tmp_path):
    module = load_train_lerobot_module()
    monkeypatch.setattr(module, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)
    calls = []

    def fake_from_pretrained(policy_path, *, cli_overrides):
        calls.append((policy_path, cli_overrides))
        return module.make_policy_config(
            policy_type="groot",
            input_features={},
            output_features={},
            device="cpu",
            push_to_hub=True,
        )

    monkeypatch.setattr(module.PreTrainedConfig, "from_pretrained", fake_from_pretrained)
    cfg = OmegaConf.create(
        {
            "output_dir": str(tmp_path / "outputs"),
            "on_exist": "error",
            "device": "cpu",
            "dataset_root": str(tmp_path / "datasets"),
            "dataset_id": "agx/test",
            "policy": {
                "path": str(tmp_path / "checkpoint"),
                "type": "groot",
                "push_to_hub": False,
            },
        }
    )

    train_cfg, _ = module.make_lerobot_train_pipeline_config(cfg)

    assert calls == [(str(tmp_path / "checkpoint"), ["--push_to_hub=false"])]
    assert train_cfg.policy.type == "groot"
    assert train_cfg.policy.pretrained_path == tmp_path / "checkpoint"
    assert train_cfg.policy.device == "cpu"


def test_make_lerobot_train_pipeline_config_selects_policy_features(monkeypatch, tmp_path):
    module = load_train_lerobot_module()
    monkeypatch.setattr(module, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)
    cfg = OmegaConf.create(
        {
            "output_dir": str(tmp_path / "outputs"),
            "on_exist": "error",
            "device": "cpu",
            "dataset_root": str(tmp_path / "datasets"),
            "dataset_id": "agx/test",
            "policy": {
                "type": "diffusion",
                "pretrained_path": None,
                "push_to_hub": False,
                "input_features": [
                    "observation.images.first_person_view",
                    "observation.state",
                ],
                "output_features": ["action"],
            },
        }
    )

    train_cfg, _ = module.make_lerobot_train_pipeline_config(cfg)

    assert set(train_cfg.policy.input_features) == {
        "observation.images.first_person_view",
        "observation.state",
    }
    assert set(train_cfg.policy.output_features) == {"action"}
