import pytest

from agxcave.agxenvs.mdp.terminations import time_out

try:
    from agxcave.agxenvs.manager_based_env_cfg import ManagerBasedEnvCfg, TerminationsCfg
    from agxcave.agxenvs.managers import TerminationTermCfg
    from agxcave.agxenvs.sim import SimulationCfg
    from agxcave.agxenvs.scene import InteractiveSceneCfg
    from agxcave.agxenvs.relaxation_cfg import ResetRelaxationCfg
    from agxcave.agxenvs.utils.configclass import MISSING
except Exception:
    pytest.skip(
        "AGX Dynamics bindings are required to import ManagerBasedEnvCfg.",
        allow_module_level=True,
    )


def _make_cfg(*, headless: bool, render_interval: int, render_relaxation: bool) -> ManagerBasedEnvCfg:
    return ManagerBasedEnvCfg(
        sim=SimulationCfg(headless=headless, render_interval=render_interval),
        decimation=1,
        scene=InteractiveSceneCfg(reset_relaxation=ResetRelaxationCfg(render_relaxation=render_relaxation)),
        observations=object(),
        rewards=object(),
        actions=object(),
        terminations=TerminationsCfg(
            max_steps=TerminationTermCfg(
                func=time_out,
                time_out=True,
                params={"limit": 1},
            )
        ),
    )


def test_manager_based_env_cfg_validate_rejects_render_relaxation_without_graphics_context():
    cfg = _make_cfg(headless=True, render_interval=0, render_relaxation=True)

    with pytest.raises(AssertionError, match="reset_relaxation.render_relaxation"):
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


def test_manager_based_env_cfg_validate_runs_generic_missing_field_check():
    # `configclass` attaches a generic MISSING-field checker to every config
    # class; `ManagerBasedEnvCfg` also defines its own `validate()`. Both must
    # run — this covers the generic one, left in place by leaving `decimation`
    # unset (MISSING) while everything else the custom validate() checks is set.
    cfg = ManagerBasedEnvCfg(
        sim=SimulationCfg(),
        scene=InteractiveSceneCfg(),
        observations=object(),
        rewards=object(),
        actions=object(),
        terminations=TerminationsCfg(
            max_steps=TerminationTermCfg(
                func=time_out,
                time_out=True,
                params={"limit": 1},
            )
        ),
    )
    assert type(cfg.decimation) is type(MISSING)

    with pytest.raises(TypeError, match="decimation"):
        cfg.validate()


def test_manager_based_env_cfg_validate_runs_custom_validate_method():
    # Covers the other half: ManagerBasedEnvCfg's own validate() (decimation
    # >= 1) must still run and not be shadowed by the generic MISSING checker.
    cfg = _make_cfg(headless=False, render_interval=1, render_relaxation=False)
    cfg.decimation = 0

    with pytest.raises(AssertionError, match="decimation must be"):
        cfg.validate()
