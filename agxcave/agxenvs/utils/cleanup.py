"""Resource cleanup that retains earlier failures while attempting every callback."""

from collections.abc import Callable
from contextlib import ExitStack
import sys
from types import TracebackType


class CleanupStack(ExitStack):
    """ExitStack whose callbacks run with preceding exceptions active.

    Plain `ExitStack` callbacks can lose exception context when a callback closes
    another stack. `CleanupStack` instead run each callback while handling the
    preceding failure, so nested cleanup can retrieve that failure as the active
    exception.
    """

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        """Use the currently handled exception when no exception was supplied.

        Forward it to `ExitStack.__exit__()` so nested `close()` calls preserve
        earlier failures as exception context.
        """
        # This lets errors propagate from an other stack into an inner stack, providing better error context, which is
        # important since `__exit__` is only passed an exception when exiting a `with` block, but not when calling
        # `ExitStack.close()` from within an exception handler.
        if exc is None:
            # Get the exception being handled by an other stack, if any.
            exc = sys.exception()
            if exc is not None:
                exc_type = type(exc)
                traceback = exc.__traceback__
        return super().__exit__(exc_type, exc, traceback)

    def callback[**P, T](self, callback: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> Callable[P, T]:
        """Register a callback to run when the stack closes.

        The callback is run while handling any preceding failure so nested
        cleanup can retrieve that failure and preserve it as exception context.

        Returns the original callback without executing it.
        """

        def cleanup(
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            traceback: TracebackType | None,
        ) -> bool:
            """Run the registered callback with any preceding failure as exception context."""
            if exc is None:
                callback(*args, **kwargs)
            else:
                previous_traceback = exc.__traceback__
                previous_context = exc.__context__
                # Temporarily raise and catch the preceding exception so nested cleanup can retrieve it through
                # sys.exception() and use it as context for new failures.
                try:
                    raise exc
                except BaseException:
                    try:
                        callback(*args, **kwargs)
                    finally:
                        # Undo changes to the preceding exception caused by temporarily raising it.
                        exc.__traceback__ = previous_traceback
                        exc.__context__ = previous_context
            # Do not supress the preceding exception.
            return False

        self.push(cleanup)
        return callback
