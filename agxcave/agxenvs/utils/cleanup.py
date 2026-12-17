"""Resource cleanup that retains earlier failures while attempting every callback."""

from collections.abc import Callable
from contextlib import ExitStack
from contextvars import ContextVar
from types import TracebackType


_cleanup_error: ContextVar[BaseException | None] = ContextVar("cleanup_error", default=None)


class CleanupStack(ExitStack):
    """Runs callbacks with preceding failures active across nested ``close()`` calls.

    Plain ``ExitStack`` callbacks can lose exception context when a callback closes
    another stack. ``CleanupStack`` runs each callback while handling the preceding
    failure and makes that failure available to nested ``close()`` calls through
    a context variable. This preserves the exception chain without propagating
    unrelated exceptions being handled by the caller.
    """

    def close(self) -> None:
        """Forward a failure from an enclosing cleanup callback to this stack.

        A normal with-block exit uses ``ExitStack.__exit__`` directly, so a
        successful block never inherits an exception being handled by its caller.
        """
        exc = _cleanup_error.get()
        if exc is None:
            super().close()
        else:
            self.__exit__(type(exc), exc, exc.__traceback__)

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
            # Set even when exc is None to prevent callbacks from inheriting a
            # failure from an enclosing cleanup stack.
            token = _cleanup_error.set(exc)
            try:
                if exc is None:
                    callback(*args, **kwargs)
                else:
                    # Keep the failure active so Python chains errors raised by the callback.
                    previous_traceback = exc.__traceback__
                    previous_context = exc.__context__
                    # Temporarily raise and catch the preceding exception so Python automatically
                    # sets it as the __context__ of any new exception raised by the callback.
                    try:
                        raise exc
                    except BaseException:
                        callback(*args, **kwargs)
                    finally:
                        # Prevent the temporary raise from altering the original exception's traceback and context.
                        exc.__traceback__ = previous_traceback
                        exc.__context__ = previous_context
            finally:
                _cleanup_error.reset(token)
            # Return False to tell ExitStack not to suppress the preceding exception.
            return False

        # Register the wrapper as an exit callback so it receives the preceding exception, if any.
        self.push(cleanup)
        return callback
