"""Check Windows containment without loading the AGX renderer."""

from pathlib import Path
import subprocess
import sys
from textwrap import dedent
from uuid import uuid4

import pytest

import gpu_test_support as gpu

if sys.platform == "win32":

    @pytest.mark.parametrize(
        ("status", "output", "reason", "containment_unavailable"),
        [
            (0, "AGX renderer probe passed on a GPU", "", False),
            (0, "stopped early", "without confirming hardware rendering", False),
            (1, "software rendering", "software rendering", False),
            (78, "missing limit", "missing limit", True),
        ],
    )
    def test_windows_probe_classifies_result(monkeypatch, status, output, reason, containment_unavailable):
        import windows_probe_job

        def run(command, *, memory_max, timeout):
            assert "-S" in command
            assert memory_max == 4 * 1024**3
            assert timeout == 105
            return subprocess.CompletedProcess(command, status, stdout=output)

        monkeypatch.setattr(windows_probe_job, "run_in_probe_job", run)
        result = gpu._probe_gpu()
        if reason:
            assert reason in result.reason
        else:
            assert not result.reason
        assert result.containment_unavailable is containment_unavailable

    def test_windows_probe_refuses_to_render_without_job():
        import windows_probe_job

        result = subprocess.run(
            [sys.executable, "-S", windows_probe_job.__file__, f"missing-{uuid4().hex}", str(4 * 1024**3)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == windows_probe_job.MISSING_CAP_EXIT
        assert "cannot start a memory-capped Windows job" in result.stdout

    def test_windows_job_limits_memory_before_loading_agx():
        from windows_probe_job import run_in_probe_job

        script = dedent("""
            import ctypes
            import sys
            sys.path.insert(0, sys.argv[1])
            from windows_probe_job import enter_probe_job

            memory_max = int(sys.argv[3])
            enter_probe_job(sys.argv[2], memory_max)
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
            kernel.VirtualAlloc.restype = ctypes.c_void_p
            assert kernel.VirtualAlloc(None, 1024**2, 0x3000, 0x04), "small allocation failed"
            assert not kernel.VirtualAlloc(None, memory_max, 0x3000, 0x04), "allocation exceeded job limit"
            print("job limit enforced")
            """)
        result = run_in_probe_job(
            [sys.executable, "-S", "-c", script, str(Path(__file__).parent)], memory_max=64 * 1024**2, timeout=15
        )
        assert result.returncode == 0, result.stdout
        assert "job limit enforced" in result.stdout

    def test_windows_job_kills_descendants_on_timeout(tmp_path):
        import ctypes
        from ctypes import wintypes

        from windows_probe_job import run_in_probe_job

        pid_file = tmp_path / "descendant.pid"
        script = dedent("""
            import subprocess
            import sys
            sys.path.insert(0, sys.argv[1])
            from windows_probe_job import enter_probe_job

            enter_probe_job(sys.argv[3], int(sys.argv[4]))
            descendant = (
                "import os, sys, time; from pathlib import Path; "
                "Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(60)"
            )
            subprocess.run([sys.executable, "-S", "-c", descendant, sys.argv[2]], check=True)
            """)
        command = [sys.executable, "-S", "-c", script, str(Path(__file__).parent), str(pid_file)]
        with pytest.raises(subprocess.TimeoutExpired):
            run_in_probe_job(command, memory_max=64 * 1024**2, timeout=5)

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        process = kernel.OpenProcess(0x00100000, False, int(pid_file.read_text()))  # SYNCHRONIZE
        if process:
            try:
                assert kernel.WaitForSingleObject(process, 3000) == 0, "descendant survived job cleanup"
            finally:
                kernel.CloseHandle(process)
        else:
            assert ctypes.get_last_error() == 87  # ERROR_INVALID_PARAMETER: the PID is gone.
else:
    pytest.skip("Windows Job Objects require Windows", allow_module_level=True)
