from concurrent.futures import ThreadPoolExecutor
import subprocess

import pytest

import gpu_test_support as gpu


@pytest.fixture
def gpu_probe_result(request):
    return request.param


@pytest.mark.parametrize("gpu_probe_result", [gpu.GpuProbeResult("software adapter")], indirect=True)
@pytest.mark.parametrize("strict", [False, True])
def test_gpu_requirement_reports_skip_or_failure(request, monkeypatch, gpu_probe_result, strict):
    monkeypatch.delenv("NO_GPU", raising=False)
    monkeypatch.setenv("AGXCAVE_REQUIRE_GPU_TESTS", str(int(strict)))
    outcome = pytest.fail.Exception if strict else pytest.skip.Exception

    with pytest.raises(outcome, match=gpu_probe_result.reason):
        request.getfixturevalue("require_gpu")


@pytest.mark.parametrize(
    "gpu_probe_result", [gpu.GpuProbeResult("no cap", containment_unavailable=True)], indirect=True
)
def test_explicit_opt_in_allows_unavailable_probe(request, monkeypatch, gpu_probe_result):
    monkeypatch.delenv("NO_GPU", raising=False)
    monkeypatch.setattr(request.config.option, "run_rendering_tests", True)

    request.getfixturevalue("require_gpu")


def test_no_gpu_bypasses_probe(request, monkeypatch):
    # This module's probe fixture needs a parameter and would fail if requested.
    monkeypatch.setenv("NO_GPU", "1")
    monkeypatch.setenv("AGXCAVE_REQUIRE_GPU_TESTS", "1")
    monkeypatch.setattr(request.config.option, "run_rendering_tests", True)

    with pytest.raises(pytest.skip.Exception, match="NO_GPU"):
        request.getfixturevalue("require_gpu")


def test_missing_scope_launcher_skips_probe(monkeypatch):
    monkeypatch.setattr(gpu.sys, "platform", "linux")
    monkeypatch.setattr(gpu.shutil, "which", lambda _: None)
    monkeypatch.setattr(gpu.subprocess, "run", lambda *args, **kwargs: pytest.fail("launched unbounded probe"))

    assert gpu.probe_gpu().containment_unavailable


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
    result = gpu.probe_gpu()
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
    assert "timed out" in gpu.probe_gpu().reason


def test_probe_refuses_to_render_without_an_active_cap(monkeypatch, capsys):
    monkeypatch.setattr(gpu, "_memory_cap_is_active", lambda: False)

    assert gpu._render_probe_linux() == 78
    assert "does not enforce" in capsys.readouterr().out


def test_local_workers_share_probe_result(monkeypatch, tmp_path):
    pytest.importorskip("fcntl")
    calls = []

    def probe():
        calls.append(True)
        return gpu.GpuProbeResult("software adapter")

    monkeypatch.setattr(gpu, "probe_gpu", probe)
    with ThreadPoolExecutor(max_workers=5) as executor:
        results = list(executor.map(gpu.shared_linux_gpu_probe, [tmp_path] * 5))

    assert calls == [True]
    assert results == [gpu.GpuProbeResult("software adapter")] * 5
