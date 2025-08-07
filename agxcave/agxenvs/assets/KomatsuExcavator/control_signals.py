from agxcave.agxenvs.assets.KomatsuExcavator.komatsu_excavator import KomatsuExcavator


def boom_velocity_input(excavator: KomatsuExcavator, velocity: float) -> None:
    excavator.signals.send("boom_l_cyl_vel_input", velocity)
    excavator.signals.send("boom_r_cyl_vel_input", velocity)

def arm_velocity_input(excavator: KomatsuExcavator, velocity: float) -> None:
    excavator.signals.send("arm_cyl_vel_input", velocity)

def bucket_tilt_velocity_input(excavator: KomatsuExcavator, velocity: float) -> None:
    excavator.signals.send("tilt_l_cyl_vel_input", velocity)
    excavator.signals.send("tilt_r_cyl_vel_input", -velocity)

def bucket_curl_velocity_input(excavator: KomatsuExcavator, velocity: float) -> None:
    excavator.signals.send("bucket_cyl_vel_input", velocity)

def bucket_rot_velocty_input(excavator: KomatsuExcavator, velocity: float) -> None:
    excavator.signals.send("bucket_rot_vel_input", velocity)
