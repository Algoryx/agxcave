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
        from pathlib import Path

        import pytest
        from hydra.core.utils import configure_log
        from omegaconf import OmegaConf

        logger = logging.getLogger("logging_isolation_probe")
        logger.setLevel(logging.WARNING)
        logger.propagate = False
        original_logfile = Path(__file__).with_suffix(".log")
        original_handler = logging.FileHandler(original_logfile, mode="w")
        original_handler.set_name("original_file")
        original_filter = logging.Filter()
        logger.addHandler(original_handler)
        logger.addFilter(original_filter)
        logger.warning("before")
        root = logging.getLogger()
        original_root_level = root.level
        original_disable = root.manager.disable
        added_handlers = []
        created_logger_name = "logging_isolation_created_by_hydra"
        named_logfiles = []


        def teardown_module():
            logger.removeHandler(original_handler)
            original_handler.close()


        @pytest.mark.usefixtures("preserve_logging")
        def test_hydra_logging_changes(tmp_path):
            named_logfile = tmp_path / "hydra-named.log"
            named_logfiles.append(named_logfile)
            # Keep the disabled preset's effect on existing loggers while Hydra creates a named logger.
            configure_log(OmegaConf.create({{
                "version": 1,
                "root": {{"level": "ERROR"}},
                "disable_existing_loggers": True,
                "handlers": {{
                    "named_file": {{"class": "logging.FileHandler", "filename": str(named_logfile)}},
                }},
                "loggers": {{
                    created_logger_name: {{"level": "INFO", "handlers": ["named_file"], "propagate": False}},
                }},
            }}))
            assert logger.disabled
            created_logger = logging.getLogger(created_logger_name)
            added_handlers.extend(created_logger.handlers)
            created_logger.addFilter(logging.Filter())
            created_logger.info("Logging during Hydra setup")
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
            logger.warning("after")
            assert original_logfile.read_text().splitlines() == ["before", "after"]
            assert logging.getHandlerByName("original_file") is original_handler
            assert root.level == original_root_level
            assert root.manager.disable == original_disable
            assert all(handler.stream is None for handler in added_handlers)
            assert all(handler not in root.handlers for handler in added_handlers)
            assert caplog.handler in root.handlers
            created_logger = logging.getLogger(created_logger_name)
            assert created_logger.level == logging.NOTSET
            assert not created_logger.disabled
            assert created_logger.propagate
            assert not created_logger.handlers
            assert not created_logger.filters
            logger.propagate = True
            with caplog.at_level(logging.INFO, logger=logger.name), caplog.at_level(logging.INFO):
                logger.info("Logging still works after Hydra")
                created_logger.info("Logging from the new logger after Hydra")
            assert caplog.messages == [
                "Logging still works after Hydra",
                "Logging from the new logger after Hydra",
            ]
            assert named_logfiles[0].read_text().splitlines() == ["Logging during Hydra setup"]
        """
    )
    result = pytester.runpytest_subprocess("-n", "0", "--confcutdir", str(pytester.path))
    result.assert_outcomes(passed=1 if fail_after_configuration else 2, failed=int(fail_after_configuration))
