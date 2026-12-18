import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import hydra
import pytest
from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.optim import AdamWConfig
from lerobot.policies.factory import make_policy_config
from lerobot.transforms import ImageTransformConfig, ImageTransformsConfig
from omegaconf import OmegaConf

from agxcave.agxrl.lerobot.run_utils import resolve_hydra_config_path, resolve_pretrained_path


pytestmark = pytest.mark.usefixtures("preserve_logging")


def load_train_lerobot_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "imitation_learning" / "train_lerobot.py"
    spec = importlib.util.spec_from_file_location("train_lerobot", script_path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def set_hydra_output_dir(monkeypatch, module, output_dir: Path) -> None:
    monkeypatch.setattr(
        module.HydraConfig,
        "get",
        lambda: SimpleNamespace(runtime=SimpleNamespace(output_dir=str(output_dir))),
    )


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


def make_training_config(monkeypatch, tmp_path, **sections):
    module = load_train_lerobot_module()
    monkeypatch.setattr(module, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)
    set_hydra_output_dir(monkeypatch, module, tmp_path / "outputs")
    cfg = OmegaConf.create(
        {
            "device": "cpu",
            "dataset_root": str(tmp_path / "datasets"),
            "dataset_id": "agx/test",
            "policy": {"type": "act", "push_to_hub": False},
            **sections,
        }
    )
    return module.make_lerobot_train_pipeline_config(cfg)[0]


def test_make_lerobot_image_transforms_config_builds_nested_transform_configs(monkeypatch, tmp_path):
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

    train_cfg = make_training_config(monkeypatch, tmp_path, dataset={"image_transforms": cfg})
    image_transforms = train_cfg.dataset.image_transforms

    assert isinstance(image_transforms, ImageTransformsConfig)
    assert image_transforms.enable is True
    assert image_transforms.max_num_transforms == 1
    assert image_transforms.random_order is True
    assert all(isinstance(transform_cfg, ImageTransformConfig) for transform_cfg in image_transforms.tfs.values())
    assert image_transforms.tfs["brightness"].type == "ColorJitter"
    assert image_transforms.tfs["brightness"].kwargs == {"brightness": [0.8, 1.2]}


def test_make_lerobot_dataset_config_builds_nested_image_transform_configs(monkeypatch, tmp_path):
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

    dataset_config = make_training_config(monkeypatch, tmp_path, dataset=cfg).dataset

    assert isinstance(dataset_config, DatasetConfig)
    assert isinstance(dataset_config.image_transforms.tfs["brightness"], ImageTransformConfig)
    assert dataset_config.image_transforms.tfs["brightness"].kwargs == {"brightness": [0.8, 1.2]}


@pytest.mark.parametrize(
    ("dataset", "expected_unit"),
    [(None, "mm"), ({"depth_output_unit": "mm"}, "mm"), ({"depth_output_unit": "m"}, "m")],
)
def test_new_training_sets_depth_output_unit(monkeypatch, tmp_path, dataset, expected_unit):
    train_cfg = make_training_config(monkeypatch, tmp_path, dataset=dataset)

    assert train_cfg.dataset.depth_output_unit == expected_unit


def test_make_lerobot_train_pipeline_config_with_missing_optional_sections(monkeypatch, tmp_path):
    module = load_train_lerobot_module()
    monkeypatch.setattr(module, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)
    output_dir = tmp_path / "outputs"
    set_hydra_output_dir(monkeypatch, module, output_dir)
    cfg = OmegaConf.create(
        {
            "run_dir": str(tmp_path / "outputs"),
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
    assert train_cfg.output_dir == output_dir / "train"
    assert train_cfg.dataset.repo_id == "agx/test"
    assert train_cfg.dataset.root == str(tmp_path / "datasets" / "agx" / "test")
    assert train_cfg.policy is not None
    assert train_cfg.policy.type == "groot"
    assert train_cfg.policy.device == "cpu"
    assert train_cfg.optimizer is not None
    assert train_cfg.scheduler is not None
    assert train_cfg.trackio.enable is False


def test_make_lerobot_train_pipeline_config_requires_output_dir(monkeypatch, tmp_path):
    module = load_train_lerobot_module()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)
    cfg = OmegaConf.create(
        {
            "run_dir": None,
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

    with pytest.raises(
        ValueError,
        match="Could not resolve output directory. Launch training through the LeRobot Hydra entry point.",
    ):
        module.make_lerobot_train_pipeline_config(cfg)


def test_resolve_lerobot_output_dir_keeps_runs_named_hydra_isolated(monkeypatch, tmp_path):
    module = load_train_lerobot_module()
    hydra_output_dir = tmp_path / "run" / "hydra"
    monkeypatch.setattr(
        module.HydraConfig,
        "get",
        lambda: SimpleNamespace(runtime=SimpleNamespace(output_dir=str(hydra_output_dir))),
    )
    cfg = OmegaConf.create({"run_dir": str(tmp_path / "other" / "train")})

    output_dir = module.resolve_lerobot_output_dir(cfg)

    assert output_dir == hydra_output_dir / "train"


def test_resolve_lerobot_output_dir_returns_none_without_hydra(monkeypatch, tmp_path):
    module = load_train_lerobot_module()

    def raise_missing_hydra_config():
        raise ValueError("HydraConfig was not set")

    monkeypatch.setattr(module.HydraConfig, "get", raise_missing_hydra_config)
    cfg = OmegaConf.create({"output_dir": str(tmp_path / "run" / "train")})

    output_dir = module.resolve_lerobot_output_dir(cfg)

    assert output_dir is None


def test_make_lerobot_train_pipeline_config_uses_hydra_output_dir(monkeypatch, tmp_path):
    module = load_train_lerobot_module()
    monkeypatch.setattr(module, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)
    hydra_output_dir = tmp_path / "hydra-run"
    set_hydra_output_dir(monkeypatch, module, hydra_output_dir)
    cfg = OmegaConf.create(
        {
            "output_dir": str(tmp_path / "ignored" / "train"),
            "run_dir": str(tmp_path / "run"),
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

    assert train_cfg.output_dir == hydra_output_dir / "train"


def test_make_lerobot_train_pipeline_config_sets_resume_from_argument(monkeypatch, tmp_path):
    module = load_train_lerobot_module()
    monkeypatch.setattr(module, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)
    set_hydra_output_dir(monkeypatch, module, tmp_path / "resume-run")
    existing_output_dir = tmp_path / "resume-run" / "train"
    existing_output_dir.mkdir(parents=True)
    checkpoint_marker = existing_output_dir / "checkpoint-marker"
    checkpoint_marker.touch()
    cfg = OmegaConf.create(
        {
            "run_dir": str(tmp_path / "run"),
            "resume_from": str(tmp_path / "run" / "train" / "checkpoints" / "010000" / "pretrained_model"),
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

    train_cfg, _ = module.make_lerobot_train_pipeline_config(cfg, resume=True)

    assert train_cfg.resume is True
    assert checkpoint_marker.exists()


@pytest.mark.parametrize(
    ("saved_dataset_options", "expected_unit"),
    [({"depth_output_unit": "m"}, "m"), ({"depth_output_unit": "mm"}, "mm"), ({}, "mm")],
    ids=["meters", "millimeters", "legacy"],
)
def test_main_forwards_resume_from_as_lerobot_config_path(monkeypatch, tmp_path, saved_dataset_options, expected_unit):
    module = load_train_lerobot_module()
    captured = {}
    train_cfg = TrainPipelineConfig(dataset=DatasetConfig(repo_id="agx/test"), resume=True)
    train_cfg.dataset.depth_output_unit = "mm" if expected_unit == "m" else "m"
    resume_from = tmp_path / "run" / "train" / "checkpoints" / "010000" / "pretrained_model" / "train_config.json"
    resume_from.parent.mkdir(parents=True)
    resume_from.write_text(json.dumps({"dataset": {"repo_id": "agx/test", **saved_dataset_options}}), encoding="utf-8")

    def fake_make_lerobot_train_pipeline_config(cfg, resume):
        assert captured["plugins_discovered"]
        captured["builder_resume"] = resume
        return train_cfg, tmp_path / "run" / "train"

    def fake_train(cfg):
        captured["train_cfg"] = cfg
        captured["argv"] = module.sys.argv[:]

    monkeypatch.setattr(module, "register_third_party_plugins", lambda: captured.update(plugins_discovered=True))
    monkeypatch.setattr(module, "make_lerobot_train_pipeline_config", fake_make_lerobot_train_pipeline_config)
    monkeypatch.setattr(module, "train", fake_train)
    monkeypatch.setattr(module.sys, "argv", ["train_lerobot.py"])
    cfg = OmegaConf.create(
        {
            "resume_from": str(resume_from),
        }
    )

    module.main.__wrapped__(cfg)

    assert captured["builder_resume"] is True
    assert captured["train_cfg"] is train_cfg
    assert train_cfg.dataset.depth_output_unit == expected_unit
    assert captured["argv"] == [
        "train_lerobot.py",
        f"--config_path={resume_from}",
        f"--output_dir={tmp_path / 'run' / 'train'}",
    ]
    assert module.sys.argv == ["train_lerobot.py"]


@pytest.mark.parametrize("recipe", ["act", "diffusion", "gr00t"])
@pytest.mark.parametrize("chdir", [False, True])
def test_lerobot_recipe_keeps_hydra_and_checkpoints_in_one_run(monkeypatch, tmp_path, recipe, chdir):
    module = load_train_lerobot_module()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    monkeypatch.setattr(module, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)
    info_file = tmp_path / "datasets" / "agx" / "test" / "meta" / "info.json"
    info_file.parent.mkdir(parents=True)
    info_file.write_text(json.dumps({"robot_type": "agxcave/ArtifactPathsTest-v0"}), encoding="utf-8")
    monkeypatch.setattr(
        module.sys,
        "argv",
        ["test", "dataset_id=agx/test", "device=cpu", f"hydra.job.chdir={str(chdir).lower()}"],
    )
    config_dir = Path(__file__).resolve().parents[1] / "training_configs" / "lerobot"
    outputs: list[Path] = []

    @module.training_hydra_output()
    @hydra.main(version_base="1.3", config_path=str(config_dir), config_name=recipe)
    def run(cfg):
        train_cfg, output_dir = module.make_lerobot_train_pipeline_config(cfg)
        assert train_cfg.output_dir == output_dir
        assert train_cfg.dataset.root == str(tmp_path / "datasets" / "agx" / "test")
        assert train_cfg.trackio.enable is False
        assert train_cfg.trackio.project == "agxcave_lerobot"
        checkpoint = output_dir / "checkpoints" / "010000" / "pretrained_model"
        checkpoint.mkdir(parents=True)
        assert resolve_pretrained_path(run_dir=output_dir.parent, checkpoint="010000") == checkpoint
        assert resolve_hydra_config_path(output_dir.parent)[2].is_file()
        outputs.append(output_dir)

    run()

    assert len(outputs) == 1
    output = outputs[0]
    policy_type = "groot" if recipe == "gr00t" else recipe
    assert output.parent.parent == (tmp_path / "agxcave_outputs" / "lerobot" / policy_type / "ArtifactPathsTest-v0")
    assert output.name == "train"
    assert not (tmp_path / "outputs").exists()
    assert Path.cwd() == tmp_path


@pytest.mark.parametrize(
    ("task", "task_folder"),
    [("agxcave/Task-v0", "Task-v0"), ("agxcave/Task-v1", "Task-v1"), ("custom/Task-v0", "custom/Task-v0")],
)
@pytest.mark.parametrize("explicit", [False, True])
def test_lerobot_task_identity_in_default_run_path(monkeypatch, tmp_path, task, task_folder, explicit):
    module = load_train_lerobot_module()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    monkeypatch.setattr(module, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)
    info_file = tmp_path / "datasets" / "agx" / "demo" / "meta" / "info.json"
    info_file.parent.mkdir(parents=True)
    info_file.write_text(json.dumps({"robot_type": "franka" if explicit else task}), encoding="utf-8")
    cli_args = ["test", "dataset_id=agx/demo", "device=cpu"]
    if explicit:
        cli_args.append(f"task={task}")
    monkeypatch.setattr(module.sys, "argv", cli_args)
    outputs: list[Path] = []
    config_dir = Path(__file__).resolve().parents[1] / "training_configs" / "lerobot"

    @module.training_hydra_output()
    @hydra.main(version_base="1.3", config_path=str(config_dir), config_name="act")
    def run(cfg):
        assert cfg.task == task
        train_cfg, output = module.make_lerobot_train_pipeline_config(cfg)
        assert train_cfg.output_dir == output
        outputs.append(output)

    run()
    assert len(outputs) == 1
    assert outputs[0].parent.parent == tmp_path / "agxcave_outputs" / "lerobot" / "act" / task_folder
    assert (outputs[0].parent / ".hydra" / "config.yaml").is_file()


def test_lerobot_explicit_task_does_not_need_metadata_for_output_selection(monkeypatch, tmp_path):
    module = load_train_lerobot_module()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    monkeypatch.setattr(module.sys, "argv", ["test", "dataset_id=agx/demo", "task=custom/Task-v2"])
    config_dir = Path(__file__).resolve().parents[1] / "training_configs" / "lerobot"
    outputs: list[Path] = []

    @module.training_hydra_output()
    @hydra.main(version_base="1.3", config_path=str(config_dir), config_name="act")
    def run(cfg):
        outputs.append(Path(module.HydraConfig.get().runtime.output_dir))

    run()
    assert outputs[0].parent == tmp_path / "agxcave_outputs" / "lerobot" / "act" / "custom" / "Task-v2"
    assert not (tmp_path / "datasets").exists()


def test_lerobot_default_sweep_keeps_task_and_job_metadata_together(monkeypatch, tmp_path):
    module = load_train_lerobot_module()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    info_file = tmp_path / "datasets" / "agx" / "demo" / "meta" / "info.json"
    info_file.parent.mkdir(parents=True)
    info_file.write_text(json.dumps({"robot_type": "agxcave/Task-v1"}), encoding="utf-8")
    monkeypatch.setattr(module.sys, "argv", ["test", "-m", "dataset_id=agx/demo", "seed=1,2"])
    config_dir = Path(__file__).resolve().parents[1] / "training_configs" / "lerobot"
    outputs: list[Path] = []

    @module.training_hydra_output()
    @hydra.main(version_base="1.3", config_path=str(config_dir), config_name="act")
    def run(cfg):
        outputs.append(Path(module.HydraConfig.get().runtime.output_dir))

    run()
    assert len(outputs) == 2
    assert outputs[0].parent == outputs[1].parent
    assert outputs[0].parent.parent == tmp_path / "agxcave_outputs" / "lerobot" / "act" / "Task-v1" / "sweeps"
    assert [output.name for output in outputs] == ["0", "1"]
    assert all((output / ".hydra" / "config.yaml").is_file() for output in outputs)


def test_lerobot_forwards_pipeline_interpolations_without_resolving_unused_output_defaults(monkeypatch, tmp_path):
    module = load_train_lerobot_module()
    monkeypatch.setattr(module, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)
    set_hydra_output_dir(monkeypatch, module, tmp_path / "explicit-run")
    cfg = OmegaConf.create(
        {
            "device": "cpu",
            "dataset_root": str(tmp_path / "missing"),
            "dataset_id": "agx/demo",
            "task": "${agxcave_dataset_task:${dataset_root},${dataset_id}}",
            "run_dir": "${task}",
            "sweep_dir": "${task}",
            "policy": {"type": "act", "push_to_hub": False},
            "requested_steps": 32,
            "steps": "${requested_steps}",
        }
    )

    train_cfg, output = module.make_lerobot_train_pipeline_config(cfg)

    assert train_cfg.steps == 32
    assert output == tmp_path / "explicit-run" / "train"
    assert not (tmp_path / "missing").exists()


@pytest.mark.parametrize("multirun", [False, True])
@pytest.mark.parametrize("direct_hydra_override", [False, True])
def test_lerobot_explicit_output_overrides_and_sweep_jobs(monkeypatch, tmp_path, multirun, direct_hydra_override):
    module = load_train_lerobot_module()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    monkeypatch.setattr(module, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)
    if multirun:
        key = "hydra.sweep.dir" if direct_hydra_override else "sweep_dir"
        cli_args = ["-m", "seed=1,2", f"{key}=selected-sweep"]
    else:
        key = "hydra.run.dir" if direct_hydra_override else "run_dir"
        cli_args = [f"{key}=selected"]
    monkeypatch.setattr(module.sys, "argv", ["test", *cli_args, "dataset_id=agx/test", "device=cpu"])
    config_dir = Path(__file__).resolve().parents[1] / "training_configs" / "lerobot"
    outputs: list[Path] = []

    @module.training_hydra_output()
    @hydra.main(version_base="1.3", config_path=str(config_dir), config_name="act")
    def run(cfg):
        train_cfg, output_dir = module.make_lerobot_train_pipeline_config(cfg)
        assert train_cfg.output_dir == output_dir
        outputs.append(output_dir)

    run()

    expected = (
        [tmp_path / "selected-sweep" / str(index) / "train" for index in range(2)]
        if multirun
        else [tmp_path / "selected" / "train"]
    )
    assert outputs == expected
    for output in outputs:
        assert (output.parent / ".hydra" / "config.yaml").is_file()
    assert not (tmp_path / "agxcave_outputs").exists()


@pytest.mark.parametrize("on_exist", ["error", "overwrite"])
def test_lerobot_collision_or_overwrite_is_restricted_to_selected_train_directory(monkeypatch, tmp_path, on_exist):
    module = load_train_lerobot_module()
    monkeypatch.setattr(module, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)
    run_dir = tmp_path / "run" / "myhydra"
    train_dir = run_dir / "train"
    train_dir.mkdir(parents=True)
    existing_model = train_dir / "model"
    existing_model.touch()
    sibling_model = run_dir.parent / "train" / "model"
    sibling_model.parent.mkdir()
    sibling_model.touch()
    metadata = run_dir / ".hydra" / "config.yaml"
    metadata.parent.mkdir()
    metadata.touch()
    dataset = tmp_path / "datasets" / "keep"
    dataset.parent.mkdir()
    dataset.touch()
    set_hydra_output_dir(monkeypatch, module, run_dir)
    cfg = OmegaConf.create(
        {
            "device": "cpu",
            "dataset_root": str(dataset.parent),
            "dataset_id": "agx/test",
            "policy": {"type": "act", "push_to_hub": False},
            "on_exist": on_exist,
        }
    )

    if on_exist == "error":
        with pytest.raises(ValueError, match="already exists"):
            module.make_lerobot_train_pipeline_config(cfg)
        assert existing_model.exists()
    else:
        train_cfg, output_dir = module.make_lerobot_train_pipeline_config(cfg)
        assert output_dir == train_dir
        assert train_cfg.output_dir == train_dir
        assert not train_dir.exists()
    assert sibling_model.exists()
    assert metadata.exists()
    assert dataset.exists()


@pytest.mark.parametrize("hub_source", [False, True])
def test_lerobot_resume_validation_retains_selected_output_directory(monkeypatch, tmp_path, hub_source):
    module = load_train_lerobot_module()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)
    output_dir = tmp_path / "selected" / "train"
    set_hydra_output_dir(monkeypatch, module, output_dir.parent)
    checkpoint = tmp_path / "legacy" / "checkpoints" / "010000"
    pretrained = checkpoint / "pretrained_model"
    pretrained.mkdir(parents=True)
    (pretrained / "train_config.json").write_text(
        json.dumps({"dataset": {"repo_id": "agx/test", "depth_output_unit": "m"}}),
        encoding="utf-8",
    )
    resume_source = "org/checkpoint-repo" if hub_source else str(pretrained)
    if hub_source:
        from lerobot.common import train_utils

        def resolve_hub_checkpoint(source, destination):
            assert source == resume_source
            assert destination == output_dir
            return checkpoint

        monkeypatch.setattr(train_utils, "resolve_resume_checkpoint", resolve_hub_checkpoint)
    cfg = OmegaConf.create(
        {
            "device": "cpu",
            "dataset_root": str(tmp_path / "datasets"),
            "dataset_id": "agx/test",
            "policy": {"type": "act", "push_to_hub": False},
            "resume_from": resume_source,
        }
    )
    captured: list[TrainPipelineConfig] = []

    def validate_without_training(train_cfg):
        train_cfg.validate()
        captured.append(train_cfg)

    monkeypatch.setattr(module, "train", validate_without_training)
    monkeypatch.setattr(module.sys, "argv", ["test"])
    module.main.__wrapped__(cfg)

    assert len(captured) == 1
    assert captured[0].output_dir == output_dir
    assert captured[0].checkpoint_path == checkpoint
    assert captured[0].dataset.depth_output_unit == "m"
    assert module.sys.argv == ["test"]


def test_make_lerobot_train_pipeline_config_with_present_optional_sections(monkeypatch, tmp_path):
    module = load_train_lerobot_module()
    monkeypatch.setattr(module, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)
    output_dir = tmp_path / "outputs"
    set_hydra_output_dir(monkeypatch, module, output_dir)
    cfg = OmegaConf.create(
        {
            "run_dir": str(tmp_path / "outputs"),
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
            "trackio": {"enable": True, "project": "unit-test", "space_id": "test/training", "capture_console": False},
            "peft": {"target_modules": "all-linear", "r": 8},
        }
    )

    train_cfg, _ = module.make_lerobot_train_pipeline_config(cfg)

    assert isinstance(train_cfg.optimizer, AdamWConfig)
    assert train_cfg.output_dir == output_dir / "train"
    assert train_cfg.optimizer.lr == 0.0003
    assert train_cfg.optimizer.betas == (0.9, 0.95)
    assert train_cfg.steps == 123
    assert train_cfg.batch_size == 4
    assert train_cfg.job_name == "unit_test"
    assert train_cfg.use_policy_training_preset is False
    assert train_cfg.dataset.episodes == [0, 2]
    assert train_cfg.dataset.image_transforms.enable is True
    assert isinstance(train_cfg.dataset.image_transforms.tfs["brightness"], ImageTransformConfig)
    assert train_cfg.eval.n_episodes == 2
    assert train_cfg.trackio.enable is True
    assert train_cfg.trackio.project == "unit-test"
    assert train_cfg.trackio.space_id == "test/training"
    assert train_cfg.trackio.capture_console is False
    assert train_cfg.peft.r == 8


def test_make_lerobot_train_pipeline_config_loads_policy_path_with_overrides(monkeypatch, tmp_path):
    module = load_train_lerobot_module()
    monkeypatch.setattr(module, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)
    set_hydra_output_dir(monkeypatch, module, tmp_path / "outputs")
    calls = []

    def fake_from_pretrained(policy_path, *, cli_overrides):
        calls.append((policy_path, cli_overrides))
        return make_policy_config(
            policy_type="groot",
            input_features={},
            output_features={},
            device="cpu",
            push_to_hub=True,
        )

    monkeypatch.setattr(module.PreTrainedConfig, "from_pretrained", fake_from_pretrained)
    cfg = OmegaConf.create(
        {
            "run_dir": str(tmp_path / "outputs"),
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
    set_hydra_output_dir(monkeypatch, module, tmp_path / "outputs")
    cfg = OmegaConf.create(
        {
            "run_dir": str(tmp_path / "outputs"),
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


@pytest.mark.parametrize("dtype", ["bfloat16", "torch.bfloat16", "float32", None])
def test_fresh_policy_decodes_precision(dtype):
    import torch

    module = load_train_lerobot_module()
    policy = module.make_lerobot_policy_config(
        OmegaConf.create({"type": "act", "dtype": dtype, "push_to_hub": False}), {}, {}, torch.device("cpu")
    )

    expected = None if dtype is None else torch.float32 if dtype == "float32" else torch.bfloat16
    assert policy.dtype is expected


def test_fresh_policy_rejects_invalid_precision():
    import torch

    module = load_train_lerobot_module()
    from draccus.utils import DecodingError

    with pytest.raises(DecodingError, match="Invalid dtype"):
        module.make_lerobot_policy_config(
            OmegaConf.create({"type": "act", "dtype": "invalid"}), {}, {}, torch.device("cpu")
        )


@pytest.mark.parametrize("ema", [{"type": "constant", "decay": 0.99}, {}, None])
def test_training_decodes_nested_runtime_configuration(monkeypatch, tmp_path, ema):
    import torch
    from lerobot.configs.accelerator import AcceleratorConfig, ActivationCheckpointingMode
    from lerobot.configs.parallelism import ParallelismConfig
    from lerobot.optim.ema import ConstantEMAConfig, WarmupEMAConfig

    module = load_train_lerobot_module()
    monkeypatch.setattr(module, "LeRobotDatasetMetadata", FakeLeRobotDatasetMetadata)
    set_hydra_output_dir(monkeypatch, module, tmp_path / "outputs")
    cfg = OmegaConf.create(
        {
            "device": "cpu",
            "dataset_root": str(tmp_path / "datasets"),
            "dataset_id": "agx/test",
            "policy": {"type": "act", "push_to_hub": False, "dtype": "float32"},
            "parallelism": {"dp_shard": 1, "context_parallel": {"ring_degree": 1}},
            "accelerator": {
                "mixed_precision": "bf16",
                "gradient_accumulation": {"steps": 2},
                "activation_checkpointing": {"mode": "none"},
                "fsdp": {"mixed_precision_policy": {"param_dtype": "bfloat16", "reduce_dtype": "float32"}},
            },
            "ema": ema,
        }
    )

    train_cfg, _ = module.make_lerobot_train_pipeline_config(cfg)

    assert train_cfg.policy.dtype is torch.float32
    assert isinstance(train_cfg.parallelism, ParallelismConfig)
    assert train_cfg.parallelism.cp_size == 1
    assert isinstance(train_cfg.accelerator, AcceleratorConfig)
    assert train_cfg.accelerator.mixed_precision == "bf16"
    assert train_cfg.accelerator.gradient_accumulation.steps == 2
    assert train_cfg.accelerator.activation_checkpointing.mode is ActivationCheckpointingMode.NONE
    assert train_cfg.accelerator.fsdp.mixed_precision_policy.param_dtype is torch.bfloat16
    assert train_cfg.accelerator.fsdp.mixed_precision_policy.reduce_dtype is torch.float32
    if ema is None:
        assert train_cfg.ema is None
    elif not ema:
        assert isinstance(train_cfg.ema, WarmupEMAConfig)
    else:
        assert isinstance(train_cfg.ema, ConstantEMAConfig)
        assert train_cfg.ema.get_decay(2) == 0.99


@pytest.mark.parametrize("choice_key", ["type", "legacy"])
def test_training_decodes_optimizer_scheduler_choices(monkeypatch, tmp_path, choice_key):
    from lerobot.optim import DiffuserSchedulerConfig

    from draccus.utils import DecodingError

    optimizer_key = "optimizer" if choice_key == "legacy" else "type"
    scheduler_key = "scheduler" if choice_key == "legacy" else "type"
    sections = {
        "optimizer": {optimizer_key: "adamw", "lr": 0.0002, "betas": [0.8, 0.95]},
        "scheduler": {scheduler_key: "diffuser", "num_warmup_steps": 50},
    }
    if choice_key == "legacy":
        with pytest.raises(DecodingError):
            make_training_config(monkeypatch, tmp_path, **sections)
        return
    config = make_training_config(monkeypatch, tmp_path, **sections)

    assert isinstance(config.optimizer, AdamWConfig)
    assert config.optimizer.lr == 0.0002
    assert config.optimizer.betas == (0.8, 0.95)
    assert isinstance(config.scheduler, DiffuserSchedulerConfig)
    assert config.scheduler.num_warmup_steps == 50


@pytest.mark.parametrize("preset", ["omitted", None, {}, {"type": "policy"}])
def test_training_preserves_policy_presets(monkeypatch, tmp_path, preset):
    from draccus.utils import DecodingError

    if isinstance(preset, dict):
        with pytest.raises(DecodingError):
            make_training_config(monkeypatch, tmp_path, optimizer=preset, scheduler=preset)
        return
    sections = {} if preset == "omitted" else {"optimizer": preset, "scheduler": preset}
    config = make_training_config(monkeypatch, tmp_path, **sections)

    assert config.optimizer == config.policy.get_optimizer_preset()
    assert config.scheduler == config.policy.get_scheduler_preset()


def test_training_decodes_schema_enums_and_policy_features(monkeypatch, tmp_path):
    from lerobot.configs import FeatureType, NormalizationMode
    from lerobot.configs.train import CheckpointFormat

    config = make_training_config(
        monkeypatch,
        tmp_path,
        checkpoint_format="safetensors_dcp",
        policy={
            "type": "act",
            "push_to_hub": False,
            "normalization_mapping": {"STATE": "MEAN_STD", "ACTION": "MIN_MAX", "VISUAL": "IDENTITY"},
        },
        dataset={"repo_id": "ignored/id", "root": "/ignored/root", "image_transforms": None},
        eval=None,
        trackio=None,
    )

    assert config.checkpoint_format is CheckpointFormat.SAFETENSORS_DCP
    assert config.policy.normalization_mapping[FeatureType.ACTION] is NormalizationMode.MIN_MAX
    assert config.policy.input_features["observation.state"].shape == (2,)
    assert config.policy.output_features["action"].type is FeatureType.ACTION
    assert config.dataset.repo_id == "agx/test"
    assert config.dataset.root == str(tmp_path / "datasets" / "agx" / "test")
    assert isinstance(config.dataset.image_transforms, ImageTransformsConfig)
    assert config.trackio.enable is False
