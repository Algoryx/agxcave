"""Memory-bounded detection of a hardware adapter usable by agxRender."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
import subprocess
import sys


_MEMORY_MAX = 4 * 1024**3
_MISSING_CAP_EXIT = 78


@dataclass(frozen=True)
class GpuProbeResult:
    reason: str = ""
    containment_unavailable: bool = False
    """Whether the probe could not start AGX under a verified memory limit."""


def shared_linux_gpu_probe(directory: Path) -> GpuProbeResult:
    """Share one probe result among local Linux xdist workers."""
    import fcntl

    result_path = directory / "agx-gpu-probe.json"
    with result_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if result_path.exists():
            return GpuProbeResult(**json.loads(result_path.read_text(encoding="utf-8")))
        result = probe_gpu()
        pending_path = result_path.with_suffix(".tmp")
        pending_path.write_text(json.dumps(asdict(result)), encoding="utf-8")
        pending_path.replace(result_path)
        return result


def probe_gpu() -> GpuProbeResult:
    if sys.platform.startswith("linux"):
        return _probe_linux_gpu()
    return GpuProbeResult("no supported memory-capped probe launcher", containment_unavailable=True)


def _probe_linux_gpu() -> GpuProbeResult:
    systemd_run = shutil.which("systemd-run")
    if systemd_run is None:
        return GpuProbeResult("no supported memory-capped probe launcher", containment_unavailable=True)

    prefix = [
        systemd_run,
        "--user",
        "--scope",
        "--quiet",
        "-p",
        f"MemoryMax={_MEMORY_MAX}",
        "-p",
        "MemorySwapMax=0",
        "-p",
        "RuntimeMaxSec=90s",
        "-p",
        "TimeoutStopSec=5s",
        "--",
    ]
    try:
        check = subprocess.run([*prefix, "true"], capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return GpuProbeResult(f"cannot start a memory-capped systemd scope: {exc}", containment_unavailable=True)
    if check.returncode:
        detail = check.stderr.decode(errors="replace").strip()
        return GpuProbeResult(f"cannot start a memory-capped systemd scope: {detail}", containment_unavailable=True)

    try:
        result = subprocess.run(
            [*prefix, sys.executable, "-X", "faulthandler", str(Path(__file__).resolve())],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=105,
        )
    except subprocess.TimeoutExpired:
        return GpuProbeResult("AGX renderer probe timed out")
    except OSError as exc:
        return GpuProbeResult(f"cannot launch AGX renderer probe: {exc}")

    if result.returncode:
        output = result.stdout.strip()[-1000:]
        return GpuProbeResult(
            f"AGX renderer probe exited with status {result.returncode}: {output}",
            containment_unavailable=result.returncode == _MISSING_CAP_EXIT,
        )
    return GpuProbeResult()


def _render_probe_linux() -> int:
    if not _memory_cap_is_active():
        print("probe cgroup does not enforce the required memory and swap limits", flush=True)
        return _MISSING_CAP_EXIT

    import agx
    import agxRender
    import agxSDK

    agx_init = agx.AutoInit()
    app = agxRender.Application()
    if not app.parseArgumentList(["--headless", "1", "--width", "320", "--height", "240"]):
        raise RuntimeError("could not configure the offscreen renderer")
    sim = agxSDK.Simulation()
    app.options().simulation = sim
    app.setAutoStepping(False)
    if not app.beginSession():
        raise RuntimeError("offscreen renderer startup failed")
    try:
        adapter = agxRender.getGraphicsAdapterName()
        if not adapter:
            raise RuntimeError("AGX did not report a graphics adapter")
        if agxRender.isSoftwareGraphicsAdapter():
            raise RuntimeError(f"AGX selected software rendering: {adapter}")
        for _ in range(3):
            if not app.stepFrame():
                raise RuntimeError("offscreen renderer stopped during the probe")
        print(f"AGX renderer probe passed on {adapter}", flush=True)
    finally:
        app.endSession()
        del app, sim, agx_init
    return 0


def _memory_cap_is_active() -> bool:
    """Verify the effective cgroup before loading AGX in the probe process."""
    try:
        for line in Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines():
            if line.startswith("0::"):
                cgroup = Path("/sys/fs/cgroup") / line.removeprefix("0::").lstrip("/")
                memory_max = int((cgroup / "memory.max").read_text(encoding="utf-8"))
                swap_max = (cgroup / "memory.swap.max").read_text(encoding="utf-8").strip()
                return 0 < memory_max <= _MEMORY_MAX and swap_max == "0"
    except (OSError, ValueError):
        return False
    return False


if __name__ == "__main__":
    sys.exit(_render_probe_linux())
