"""Run the Windows renderer probe in a memory-limited Job Object."""

import ctypes
from ctypes import wintypes
import os
import subprocess
import sys
import tempfile
from uuid import uuid4


if sys.platform != "win32":
    raise ImportError("Windows Job Objects require Windows")


MISSING_CAP_EXIT = 78
_ASSIGN_PROCESS = 0x0001
_QUERY_JOB = 0x0004
_JOB_MEMORY_LIMIT = 0x0200
_KILL_ON_JOB_CLOSE = 0x2000
_EXTENDED_LIMIT_INFORMATION = 9
_REQUIRED_FLAGS = _JOB_MEMORY_LIMIT | _KILL_ON_JOB_CLOSE


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimits),
        ("IoInfo", ctypes.c_ulonglong * 6),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


_kernel = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
_kernel.CreateJobObjectW.restype = wintypes.HANDLE
_kernel.OpenJobObjectW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
_kernel.OpenJobObjectW.restype = wintypes.HANDLE
_kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
_kernel.SetInformationJobObject.restype = wintypes.BOOL
_kernel.QueryInformationJobObject.argtypes = [
    wintypes.HANDLE,
    ctypes.c_int,
    ctypes.c_void_p,
    wintypes.DWORD,
    ctypes.POINTER(wintypes.DWORD),
]
_kernel.QueryInformationJobObject.restype = wintypes.BOOL
_kernel.GetCurrentProcess.argtypes = []
_kernel.GetCurrentProcess.restype = wintypes.HANDLE
_kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
_kernel.AssignProcessToJobObject.restype = wintypes.BOOL
_kernel.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
_kernel.IsProcessInJob.restype = wintypes.BOOL
_kernel.CloseHandle.argtypes = [wintypes.HANDLE]
_kernel.CloseHandle.restype = wintypes.BOOL


def _checked(result: int | None) -> int:
    if not result:
        raise ctypes.WinError(ctypes.get_last_error())
    return result


def enter_probe_job(name: str, memory_max: int) -> None:
    """Verify the limit and attach the interpreter that will import AGX."""
    job = _checked(_kernel.OpenJobObjectW(_ASSIGN_PROCESS | _QUERY_JOB, False, name))
    try:
        limits = _ExtendedLimits()
        _checked(
            _kernel.QueryInformationJobObject(
                job, _EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits), ctypes.sizeof(limits), None
            )
        )
        if (
            limits.BasicLimitInformation.LimitFlags & _REQUIRED_FLAGS != _REQUIRED_FLAGS
            or not 0 < limits.JobMemoryLimit <= memory_max
        ):
            raise OSError("job does not enforce the required memory and cleanup limits")
        process = _kernel.GetCurrentProcess()
        _checked(_kernel.AssignProcessToJobObject(job, process))
        in_job = wintypes.BOOL()
        _checked(_kernel.IsProcessInJob(process, job, ctypes.byref(in_job)))
        if not in_job.value:
            raise OSError("renderer probe could not verify job membership")
    finally:
        # The parent owns the last handle so it can terminate the job on timeout.
        _kernel.CloseHandle(job)


def run_in_probe_job(command: list[str], memory_max: int, timeout: float) -> subprocess.CompletedProcess[str]:
    """Start a bootstrap that receives the job name and limit as its final arguments."""
    name = f"agxcave-pytest-gpu-{uuid4().hex}"
    arguments = [*command, name, str(memory_max)]
    # A file keeps timeout cleanup independent of pipes held open by descendants.
    with tempfile.TemporaryFile() as output:
        job = _checked(_kernel.CreateJobObjectW(None, name))
        process = None
        try:
            limits = _ExtendedLimits()
            limits.BasicLimitInformation.LimitFlags = _REQUIRED_FLAGS
            limits.JobMemoryLimit = memory_max
            _checked(
                _kernel.SetInformationJobObject(
                    job, _EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits), ctypes.sizeof(limits)
                )
            )
            process = subprocess.Popen(arguments, stdout=output, stderr=subprocess.STDOUT)
            status = process.wait(timeout=timeout)
        finally:
            _kernel.CloseHandle(job)
            # The Windows venv launcher itself may be outside the job.
            if process is not None and process.poll() is None:
                process.kill()
                process.wait(timeout=5)
        end = output.seek(0, os.SEEK_END)
        output.seek(max(0, end - 8192))
        return subprocess.CompletedProcess(arguments, status, stdout=output.read().decode("utf-8", errors="replace"))


def _main() -> int:
    try:
        if len(sys.argv) != 3:
            raise OSError("job name and memory limit are required")
        enter_probe_job(sys.argv[1], int(sys.argv[2]))
    except (OSError, ValueError) as exc:
        print(f"cannot start a memory-capped Windows job: {exc}", flush=True)
        return MISSING_CAP_EXIT

    # The bootstrap starts with -S so environment site hooks also run inside the job.
    import site

    site.main()
    from gpu_test_support import _render_probe

    return _render_probe()


if __name__ == "__main__":
    sys.exit(_main())
