"""Exercise the training wrapper's real dependency imports in fresh processes."""

import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest
import yaml


@pytest.mark.parametrize(("recipe", "policy_type"), [("act", "act"), ("diffusion", "diffusion"), ("gr00t", "groot")])
def test_lerobot_training_configuration_starts_without_agx(tmp_path, recipe, policy_type):
    script = Path(__file__).resolve().parents[1] / "scripts/imitation_learning/train_lerobot.py"
    bootstrap = dedent(
        """
        import os
        import sys

        if os.name == "nt":
            import ctypes
            # Suppress modal Windows crash dialogs; faulthandler still logs faults.
            ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)

        class RejectAGX:
            def find_spec(self, fullname, path=None, target=None):
                if (
                    fullname.split(".")[0].startswith("agx") and not fullname.startswith("agxcave")
                    or fullname == "agxcave.agxenvs" or fullname.startswith("agxcave.agxenvs.")
                    or fullname == "agxcave.agxtasks" or fullname.startswith("agxcave.agxtasks.")
                ):
                    raise ImportError("Training configuration tried to import AGX: " + fullname)

        sys.meta_path.insert(0, RejectAGX())
        import runpy
        sys.argv = sys.argv[1:]
        runpy.run_path(sys.argv[0], run_name="__main__")
        """
    )
    environment = {key: value for key, value in os.environ.items() if not key.upper().startswith("AGX")}
    for name in ("PYTHONPATH", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
        environment.pop(name, None)
    sdk_root = os.environ.get("AGX_DIR")
    if sdk_root:
        sdk_path = Path(sdk_root).resolve()
        environment["PATH"] = os.pathsep.join(
            part
            for part in environment.get("PATH", "").split(os.pathsep)
            if part and not Path(part).resolve().is_relative_to(sdk_path)
        )
    environment["HF_HUB_OFFLINE"] = "1"
    environment["TRANSFORMERS_OFFLINE"] = "1"
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "faulthandler",
            "-c",
            bootstrap,
            str(script),
            "--config-name",
            recipe,
            "--cfg",
            "job",
            "--resolve",
            "dataset_id=agx/demo",
            # Configuration display should not require local dataset task metadata.
            "++task=agxcave/Task-v0",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Windows fatal exception" not in result.stderr, result.stderr
    assert "Fatal Python error" not in result.stderr, result.stderr
    config = yaml.safe_load(result.stdout)
    assert config["policy"]["type"] == policy_type
    assert config["dataset_id"] == "agx/demo"
    assert not list(tmp_path.iterdir())
