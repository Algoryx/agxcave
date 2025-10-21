# profiler_helper.py
import os, atexit, cProfile

_prof = None

def enable_child_profiler(prefix="profiles/sb3"):
    """Enable cProfile in the current process and dump on exit."""
    global _prof
    if _prof is not None:
        return  # already enabled
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    _prof = cProfile.Profile()
    _prof.enable()

    def _dump():
        _prof.disable()
        import os as _os
        _prof.dump_stats(f"{prefix}.{_os.getpid()}.prof")

    atexit.register(_dump)
