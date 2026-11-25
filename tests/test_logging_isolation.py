"""Verify logging cleanup across pytest test boundaries, including failures."""

from pathlib import Path

import pytest


pytest_plugins = ("pytester",)


@pytest.mark.parametrize("fail_after_configuration", [False, True])
def test_preserve_logging_restores_state_after_hydra(pytester: pytest.Pytester, fail_after_configuration: bool):
    shared_conftest = Path(__file__).with_name("conftest.py")
    pytester.makeconftest(
        f"""
        import runpy

        preserve_logging = runpy.run_path({str(shared_conftest)!r})["preserve_logging"]
        """
    )
    pytester.makepyfile(
        f"""
        import logging

        import pytest
        from hydra.core.utils import configure_log
        from omegaconf import OmegaConf

        logger = logging.getLogger("logging_isolation_probe")
        logger.setLevel(logging.WARNING)
        logger.propagate = False
        original_handler = logging.NullHandler()
        original_filter = logging.Filter()
        logger.addHandler(original_handler)
        logger.addFilter(original_filter)
        root = logging.getLogger()
        original_root_level = root.level
        original_disable = root.manager.disable
        added_handlers = []


        @pytest.mark.usefixtures("preserve_logging")
        def test_hydra_logging_changes(tmp_path):
            # This is Hydra's job_logging: disabled preset, used by the LeRobot recipes.
            configure_log(OmegaConf.create({{
                "version": 1,
                "root": {{"level": "ERROR"}},
                "disable_existing_loggers": True,
            }}))
            assert logger.disabled
            handler = logging.FileHandler(tmp_path / "hydra.log")
            added_handlers.append(handler)
            root.addHandler(handler)
            logger.setLevel(logging.DEBUG)
            logger.propagate = True
            logger.handlers.clear()
            logger.filters.clear()
            logging.disable(logging.INFO)
            if {fail_after_configuration!r}:
                pytest.fail("Simulate a failure after Hydra reconfigures logging")


        def test_logging_is_restored(caplog):
            assert not logger.disabled
            assert logger.level == logging.WARNING
            assert not logger.propagate
            assert logger.handlers == [original_handler]
            assert logger.filters == [original_filter]
            assert root.level == original_root_level
            assert root.manager.disable == original_disable
            assert all(handler.stream is None for handler in added_handlers)
            assert all(handler not in root.handlers for handler in added_handlers)
            assert caplog.handler in root.handlers
            logger.propagate = True
            with caplog.at_level(logging.INFO, logger=logger.name):
                logger.info("Logging still works after Hydra")
            assert caplog.messages == ["Logging still works after Hydra"]
        """
    )
    result = pytester.runpytest_subprocess("-n", "0", "--confcutdir", str(pytester.path))
    result.assert_outcomes(passed=1 if fail_after_configuration else 2, failed=int(fail_after_configuration))
