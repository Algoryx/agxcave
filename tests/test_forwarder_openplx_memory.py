from collections import Counter
import gc
import os
import weakref

import psutil
import pytest


if "AGX_DIR" not in os.environ:
    pytest.skip(
        "AGX Dynamics environment is not sourced; set AGX_DIR before running OpenPLX integration tests.",
        allow_module_level=True,
    )

from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895 import Forwarder895
from agxcave.agxenvs.assets.KomatsuForwarder.forwarder_895_cfg import KOMATSU_FORWARDER_CFG
from agxcave.agxenvs.sim import SimulationContext
from agxcave.agxenvs.sim.simulation_cfg import SimulationCfg


def _rss_mib(process: psutil.Process) -> float:
    return process.memory_info().rss / (1024 * 1024)


def _loop_count() -> int:
    raw_value = 5  # os.environ.get("AGXCAVE_FORWARDER_OPENPLX_LOOPS", "5")
    loop_count = int(raw_value)
    if loop_count < 1:
        raise ValueError("AGXCAVE_FORWARDER_OPENPLX_LOOPS must be >= 1")
    return loop_count


def test_forwarder_openplx_repeated_load_memory():
    # if os.environ.get("AGXCAVE_FORWARDER_OPENPLX_PROFILE") != "1":
    #     pytest.skip("Set AGXCAVE_FORWARDER_OPENPLX_PROFILE=1 to run this memory diagnostic test.")

    process = psutil.Process(os.getpid())
    loops = _loop_count()
    baseline_mib = _rss_mib(process)

    print(
        "loop,before_mib,after_load_mib,after_close_mib,after_gc_mib,"
        "load_delta_mib,retained_delta_mib,total_delta_mib,bodies,constraints",
        flush=True,
    )

    for loop_index in range(1, loops + 1):
        gc.collect()
        before_mib = _rss_mib(process)
        after_load_mib = before_mib
        body_count = 0
        constraint_count = 0
        robot: Forwarder895 = None
        sim_ctx = None

        try:
            sim_ctx = SimulationContext(
                SimulationCfg(headless=True, render_interval=0),
                agx_args=None,
            )
            robot = Forwarder895(KOMATSU_FORWARDER_CFG.copy())
            body_count = len(robot._bodies)
            constraint_count = len(robot._constraints)
            after_load_mib = _rss_mib(process)
        finally:
            openplx_ref = weakref.ref(robot._openplx_result)
            robot.close()
            if sim_ctx is not None:
                sim_ctx.close()
            after_close_mib = _rss_mib(process)

            # robot.joint_interface._articulation = None
            # robot.joint_interface = None

            robot_ref = weakref.ref(robot)
            # ji_ref = weakref.ref(robot.joint_interface)
            robot = None
            sim_ctx = None
            collected = gc.collect()
            print(f"gc collected={collected}", flush=True)

            target = robot_ref()
            if target is None:
                print("robot freed", flush=True)
            else:
                referrers = gc.get_referrers(target)
                referrer_classes = Counter(f"{type(ref).__module__}.{type(ref).__qualname__}" for ref in referrers)

                print("robot still alive; top referrer classes:", flush=True)
                for class_name, count in referrer_classes.most_common(10):
                    print(f"  {count}x {class_name}", flush=True)

            target = openplx_ref
            if target is None:
                print("Openplx freed", flush=True)
            else:
                referrers = gc.get_referrers(target)
                referrer_classes = Counter(f"{type(ref).__module__}.{type(ref).__qualname__}" for ref in referrers)

                print("openplx still alive; top referrer classes:", flush=True)
                for class_name, count in referrer_classes.most_common(10):
                    print(f"  {count}x {class_name}", flush=True)

            # target = ji_ref()
            # if target is None:
            #     print("robot freed", flush=True)
            # else:
            #     referrers = gc.get_referrers(target)
            #     referrer_classes = Counter(f"{type(ref).__module__}.{type(ref).__qualname__}" for ref in referrers)

            #     print("joint interface still alive; top referrer classes:", flush=True)
            #     for class_name, count in referrer_classes.most_common(10):
            #         print(f"  {count}x {class_name}", flush=True)

            target = None

            after_gc_mib = _rss_mib(process)

        print(
            f"{loop_index} - "
            f"{before_mib:.1f},"
            f"{after_load_mib:.1f},"
            f"{after_close_mib:.1f},"
            f"{after_gc_mib:.1f},"
            f"{after_load_mib - before_mib:.1f},"
            f"{after_gc_mib - before_mib:.1f},"
            f"{after_gc_mib - baseline_mib:.1f},"
            f"{body_count},"
            f"{constraint_count}",
            flush=True,
        )
