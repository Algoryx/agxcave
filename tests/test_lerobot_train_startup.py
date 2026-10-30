"""Guard the import order needed by the Windows LeRobot startup workaround."""

import ast
from pathlib import Path


def test_dataset_metadata_is_imported_before_training_dependencies():
    script = Path(__file__).resolve().parents[1] / "scripts/imitation_learning/train_lerobot.py"
    module = ast.parse(script.read_text(encoding="utf-8"))
    imports = [node.module for node in module.body if isinstance(node, ast.ImportFrom)]
    dataset_module = "lerobot.datasets.lerobot_dataset"
    dataset_import = imports.index(dataset_module)

    for training_module in ("lerobot.configs.train", "lerobot.scripts.lerobot_train"):
        assert dataset_import < imports.index(training_module), f"Import {dataset_module} before {training_module}"
