import os
import atexit
import cProfile

PROFILING_ENVIRONMENT = None


def enable_child_profiler(prefix="profiles/sb3"):
    """Enable cProfile in the current process and dump on exit."""
    global PROFILING_ENVIRONMENT
    if PROFILING_ENVIRONMENT is not None:
        return  # already enabled
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    profiler = cProfile.Profile()
    PROFILING_ENVIRONMENT = profiler
    profiler.enable()

    def _dump():
        profiler.disable()
        profiler.dump_stats(f"{prefix}/{os.getpid()}.prof")

    atexit.register(_dump)
