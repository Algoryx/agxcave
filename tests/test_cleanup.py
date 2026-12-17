from contextlib import AbstractContextManager
from unittest.mock import ANY, Mock

import pytest

from agxcave.agxenvs.utils.cleanup import CleanupStack


class ExitRecorder(AbstractContextManager):
    def __init__(self):
        self.on_exit = Mock()

    def __exit__(self, exc_type, exc, traceback):
        self.on_exit(exc_type, exc, traceback)
        return False


@pytest.mark.parametrize("initial_error_type", [None, LookupError, KeyboardInterrupt])
def test_nested_cleanup_retains_all_failures_and_attempts_remaining_callbacks(initial_error_type):
    calls: list[str] = []
    initial_error = initial_error_type("initial failure") if initial_error_type is not None else None
    first_error = ValueError("first cleanup failure")
    second_error = RuntimeError("second cleanup failure")
    nested = CleanupStack()

    def fail(name, error):
        calls.append(name)
        raise error

    nested.callback(fail, "second", second_error)
    with pytest.raises(RuntimeError, match="second cleanup failure") as result:
        with CleanupStack() as cleanup:
            cleanup.callback(calls.append, "last")
            # Exercise exception-context recovery through close(), which is what CleanupStack improves over ExitStack;
            # enter_context() would instead pass the exception directly.
            cleanup.callback(nested.close)
            cleanup.callback(fail, "first", first_error)
            if initial_error is not None:
                raise initial_error

    assert calls == ["first", "second", "last"]
    assert result.value is second_error
    assert second_error.__context__ is first_error
    assert first_error.__context__ is initial_error


def test_transferring_cleanup_keeps_resources_alive_until_new_owner_closes():
    calls: list[str] = []
    with CleanupStack() as cleanup:
        cleanup.callback(calls.append, "closed")
        owner = cleanup.pop_all()

    assert calls == []
    owner.close()
    owner.close()
    assert calls == ["closed"]


def test_successful_cleanup_inside_exception_handler_does_not_reraise_handled_error():
    calls: list[str] = []
    resource = ExitRecorder()
    try:
        raise ValueError("already handled")
    except ValueError:
        with CleanupStack() as cleanup:
            cleanup.enter_context(resource)
            cleanup.callback(calls.append, "closed")

    assert calls == ["closed"]
    resource.on_exit.assert_called_once_with(None, None, None)


def test_close_inside_exception_handler_ignores_handled_error():
    resource = ExitRecorder()
    cleanup = CleanupStack()
    cleanup.enter_context(resource)
    try:
        raise ValueError("already handled")
    except ValueError:
        cleanup.close()

    resource.on_exit.assert_called_once_with(None, None, None)


def test_only_nested_close_inherits_cleanup_failure():
    nested = CleanupStack()
    inherited = ExitRecorder()
    nested.enter_context(inherited)
    independent = ExitRecorder()
    failure = ValueError("cleanup failed")

    def close_resources():
        with CleanupStack() as cleanup:
            cleanup.enter_context(independent)
        nested.close()

    def fail():
        raise failure

    with pytest.raises(ValueError, match="cleanup failed"):
        with CleanupStack() as cleanup:
            cleanup.callback(close_resources)
            cleanup.callback(fail)

    independent.on_exit.assert_called_once_with(None, None, None)
    inherited.on_exit.assert_called_once_with(ValueError, failure, ANY)


@pytest.mark.parametrize("fixture_name", ["panda_action_env", "forwarder_action_env"])
@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_action_scene_fixture_closes_scene_after_failed_reset(
    sim_ctx, request, monkeypatch, fixture_name, cleanup_fails
):
    from agxcave.agxenvs.scene import InteractiveScene
    from agxcave.agxenvs.sim import SimulationContext

    calls: list[str] = []
    scene_close = InteractiveScene.close
    reset_error = RuntimeError("fixture reset failed")
    cleanup_error = ValueError("fixture cleanup failed")

    def fail_reset(scene):
        raise reset_error

    def close_scene(scene):
        calls.append("scene.close")
        scene_close(scene)
        if cleanup_fails:
            raise cleanup_error

    monkeypatch.setattr(InteractiveScene, "reset", fail_reset)
    monkeypatch.setattr(InteractiveScene, "close", close_scene)

    expected_error = cleanup_error if cleanup_fails else reset_error
    with pytest.raises(type(expected_error)) as error:
        request.getfixturevalue(fixture_name)

    assert error.value is expected_error
    if cleanup_fails:
        assert cleanup_error.__context__ is reset_error
    assert calls == ["scene.close"]
    # The fixture borrows this context; its failed setup must leave it usable.
    assert SimulationContext._singleton is sim_ctx
    sim_ctx.step()
