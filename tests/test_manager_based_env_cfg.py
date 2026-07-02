import pytest

try:
    from agxcave.agxenvs.manager_based_env_cfg import ManagerBasedEnvCfg
    from agxcave.agxenvs.sim import SimulationCfg
    from agxcave.agxenvs.scene import InteractiveSceneCfg
    from agxcave.agxenvs.relaxation_cfg import ResetRelaxationCfg
except Exception:
    pytest.skip(
        "AGX Dynamics bindings are required to import ManagerBasedEnvCfg.",
        allow_module_level=True,
    )


def _make_cfg(*, headless: bool, render_interval: int, render_relaxation: bool) -> ManagerBasedEnvCfg:
    return ManagerBasedEnvCfg(
        sim=SimulationCfg(headless=headless, render_interval=render_interval),
        decimation=1,
        scene=InteractiveSceneCfg(reset_relaxation=ResetRelaxationCfg(render=render_relaxation)),
        observations=object(),
        rewards=object(),
        actions=object(),
        terminations=object(),
    )


def test_manager_based_env_cfg_validate_rejects_render_relaxation_without_graphics_context():
    cfg = _make_cfg(headless=True, render_interval=0, render_relaxation=True)

    with pytest.raises(AssertionError, match="reset_relaxation.render"):
        cfg.validate()


def test_manager_based_env_cfg_validate_allows_render_relaxation_with_render_interval():
    cfg = _make_cfg(headless=True, render_interval=1, render_relaxation=True)

    cfg.validate()


def test_manager_based_env_cfg_validate_allows_render_relaxation_when_not_headless():
    cfg = _make_cfg(headless=False, render_interval=0, render_relaxation=True)

    cfg.validate()


def test_manager_based_env_cfg_validate_allows_relaxation_render_disabled_without_graphics_context():
    cfg = _make_cfg(headless=True, render_interval=0, render_relaxation=False)

    cfg.validate()
