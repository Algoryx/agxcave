from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time

import pytest

import gpu_test_support as gpu

pytest_plugins = ("pytester",)


@pytest.mark.parametrize("strict", [False, True])
def test_gpu_requirement_reports_skip_or_failure(request, monkeypatch, strict):
    probe_result = gpu.GpuProbeResult("software adapter")
    monkeypatch.setattr(gpu, "_get_gpu_probe_result", lambda session: probe_result)
    monkeypatch.delenv("NO_GPU", raising=False)
    monkeypatch.setenv("AGXCAVE_REQUIRE_GPU_TESTS", str(int(strict)))
    outcome = pytest.fail.Exception if strict else pytest.skip.Exception

    with pytest.raises(outcome, match=probe_result.reason):
        gpu.require_gpu(request.session)


def test_explicit_opt_in_allows_unavailable_probe(request, monkeypatch):
    probe_result = gpu.GpuProbeResult("no cap", containment_unavailable=True)
    monkeypatch.setattr(gpu, "_get_gpu_probe_result", lambda session: probe_result)
    monkeypatch.delenv("NO_GPU", raising=False)
    monkeypatch.setattr(request.config.option, "run_rendering_tests", True)

    gpu.require_gpu(request.session)


def test_no_gpu_bypasses_probe(request, monkeypatch):
    monkeypatch.setattr(gpu, "_get_gpu_probe_result", lambda session: pytest.fail("GPU probe was requested"))
    monkeypatch.setenv("NO_GPU", "1")
    monkeypatch.setenv("AGXCAVE_REQUIRE_GPU_TESTS", "1")
    monkeypatch.setattr(request.config.option, "run_rendering_tests", True)

    with pytest.raises(pytest.skip.Exception, match="NO_GPU"):
        gpu.require_gpu(request.session)


@pytest.mark.parametrize("no_gpu", [True, False], ids=["NO_GPU", "unusable-probe"])
def test_gpu_guard_skips_marked_test_before_module_fixture(pytester, monkeypatch, no_gpu):
    if no_gpu:
        monkeypatch.setenv("NO_GPU", "1")
    else:
        monkeypatch.delenv("NO_GPU", raising=False)
    monkeypatch.delenv("AGXCAVE_REQUIRE_GPU_TESTS", raising=False)
    monkeypatch.setattr(gpu, "_probe_gpu", lambda: gpu.GpuProbeResult("software adapter"))
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    pytester.makeini("[pytest]\nmarkers = requires_gpu: requires hardware acceleration")
    pytester.makeconftest(Path(__file__).with_name("conftest.py").read_text(encoding="utf-8"))
    pytester.makepyfile(
        """
        from pathlib import Path

        import pytest


        @pytest.fixture(scope="module")
        def renderer():
            Path(__file__).with_name("renderer_started").touch()


        @pytest.mark.requires_gpu
        def test_render(renderer):
            pytest.fail("the GPU test should have been skipped")
        """
    )

    result = pytester.runpytest_inprocess("-rs")

    result.assert_outcomes(skipped=1)
    reason = "NO_GPU is set" if no_gpu else "software adapter"
    result.stdout.fnmatch_lines([f"*{reason}*"])
    assert not (pytester.path / "renderer_started").exists(), "module-scoped renderer fixture started before the skip"


def test_missing_scope_launcher_skips_probe(monkeypatch):
    monkeypatch.setattr(gpu.sys, "platform", "linux")
    monkeypatch.setattr(gpu.shutil, "which", lambda _: None)
    monkeypatch.setattr(gpu.subprocess, "run", lambda *args, **kwargs: pytest.fail("launched unbounded probe"))

    assert gpu._probe_gpu().containment_unavailable


@pytest.mark.parametrize(
    ("exit_code", "output", "containment_unavailable"),
    [(0, "", False), (1, "software rendering", False), (-9, "killed", False), (78, "missing limit", True)],
)
def test_gpu_probe_classifies_result(monkeypatch, exit_code, output, containment_unavailable):
    monkeypatch.setattr(gpu.sys, "platform", "linux")
    monkeypatch.setattr(gpu.shutil, "which", lambda _: "/usr/bin/systemd-run")

    def run(command, **kwargs):
        assert "MemoryMax=4294967296" in command
        assert "MemorySwapMax=0" in command
        assert "RuntimeMaxSec=90s" in command
        if command[-1] == "true":
            return subprocess.CompletedProcess(command, 0)
        return subprocess.CompletedProcess(command, exit_code, stdout=output)

    monkeypatch.setattr(gpu.subprocess, "run", run)
    result = gpu._probe_gpu()
    assert result.containment_unavailable is containment_unavailable
    if exit_code:
        assert output in result.reason
    else:
        assert not result.reason


def test_probe_times_out(monkeypatch):
    monkeypatch.setattr(gpu.sys, "platform", "linux")
    monkeypatch.setattr(gpu.shutil, "which", lambda _: "/usr/bin/systemd-run")

    def run(command, *, timeout, **kwargs):
        if command[-1] == "true":
            return subprocess.CompletedProcess(command, 0)
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(gpu.subprocess, "run", run)
    assert "timed out" in gpu._probe_gpu().reason


def test_probe_refuses_to_render_without_an_active_cap(monkeypatch, capsys):
    monkeypatch.setattr(gpu, "_memory_cap_is_active", lambda: False)

    assert gpu._render_probe_linux() == 78
    assert "does not enforce" in capsys.readouterr().out


def test_local_workers_share_probe_result(monkeypatch, tmp_path):
    if sys.platform != "win32":
        pytest.importorskip("fcntl")
    calls = []

    def probe():
        calls.append(True)
        time.sleep(0.15)  # Keep the first worker in the probe while the others try to read the cache.
        return gpu.GpuProbeResult("software adapter")

    monkeypatch.setattr(gpu, "_probe_gpu", probe)
    with ThreadPoolExecutor(max_workers=5) as executor:
        results = list(executor.map(gpu._probe_gpu_with_shared_cache, [tmp_path] * 5))

    assert calls == [True]
    assert results == [gpu.GpuProbeResult("software adapter")] * 5
