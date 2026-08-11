"""Shared 29-DoF body configuration for Unitree G1 asset variants."""

from agxcave.agxenvs.control.controllers import ImplicitJointControllerCfg, JointControllerBaseCfg


UNITREE_G1_BODY_JOINT_POSITIONS: dict[str, float] = {
    # Slight crouch used as the current standing pose. The root height in the
    # asset configurations is tuned for these hip, knee, and ankle-pitch values.
    "left_hip_pitch_joint": -0.2,
    "left_hip_roll_joint": 0.0,
    "left_hip_yaw_joint": 0.0,
    "left_knee_joint": 0.5,
    "left_ankle_pitch_joint": -0.3,
    "left_ankle_roll_joint": 0.0,
    "right_hip_pitch_joint": -0.2,
    "right_hip_roll_joint": 0.0,
    "right_hip_yaw_joint": 0.0,
    "right_knee_joint": 0.5,
    "right_ankle_pitch_joint": -0.3,
    "right_ankle_roll_joint": 0.0,
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.0,
    "left_shoulder_pitch_joint": 0.0,
    "left_shoulder_roll_joint": 0.0,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 1.2,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_yaw_joint": 0.0,
    "right_shoulder_pitch_joint": 0.0,
    "right_shoulder_roll_joint": 0.0,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 1.2,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
}


UNITREE_G1_BODY_CONTROLLERS: dict[str, JointControllerBaseCfg] = {
    "left_hip_pitch_joint": ImplicitJointControllerCfg(stiffness=1000.0, damping=50.0),
    "left_hip_roll_joint": ImplicitJointControllerCfg(stiffness=2000.0, damping=75.0),
    "left_hip_yaw_joint": ImplicitJointControllerCfg(stiffness=500.0, damping=17.5),
    "left_knee_joint": ImplicitJointControllerCfg(stiffness=500.0, damping=17.5),
    "left_ankle_pitch_joint": ImplicitJointControllerCfg(stiffness=250.0, damping=25.0),
    "left_ankle_roll_joint": ImplicitJointControllerCfg(stiffness=150.0, damping=3.0),
    "right_hip_pitch_joint": ImplicitJointControllerCfg(stiffness=1000.0, damping=50.0),
    "right_hip_roll_joint": ImplicitJointControllerCfg(stiffness=2000.0, damping=75.0),
    "right_hip_yaw_joint": ImplicitJointControllerCfg(stiffness=500.0, damping=17.5),
    "right_knee_joint": ImplicitJointControllerCfg(stiffness=500.0, damping=17.5),
    "right_ankle_pitch_joint": ImplicitJointControllerCfg(stiffness=250.0, damping=25.0),
    "right_ankle_roll_joint": ImplicitJointControllerCfg(stiffness=150.0, damping=3.0),
    # Provisional implicit-controller values from isolated gravity-and-ground
    # trajectory sweeps; see unitree_g1_project_plan.md for test scope/results.
    "waist_yaw_joint": ImplicitJointControllerCfg(stiffness=500.0, damping=25.0),
    "waist_roll_joint": ImplicitJointControllerCfg(stiffness=1000.0, damping=45.0),
    "waist_pitch_joint": ImplicitJointControllerCfg(stiffness=1000.0, damping=35.0),
    "left_shoulder_pitch_joint": ImplicitJointControllerCfg(stiffness=500.0, damping=17.5),
    "left_shoulder_roll_joint": ImplicitJointControllerCfg(stiffness=500.0, damping=17.5),
    "left_shoulder_yaw_joint": ImplicitJointControllerCfg(stiffness=500.0, damping=12.5),
    "left_elbow_joint": ImplicitJointControllerCfg(stiffness=500.0, damping=12.5),
    "left_wrist_roll_joint": ImplicitJointControllerCfg(stiffness=200.0, damping=5.0),
    "left_wrist_pitch_joint": ImplicitJointControllerCfg(stiffness=200.0, damping=5.0),
    "left_wrist_yaw_joint": ImplicitJointControllerCfg(stiffness=100.0, damping=2.5),
    "right_shoulder_pitch_joint": ImplicitJointControllerCfg(stiffness=500.0, damping=17.5),
    "right_shoulder_roll_joint": ImplicitJointControllerCfg(stiffness=500.0, damping=17.5),
    "right_shoulder_yaw_joint": ImplicitJointControllerCfg(stiffness=500.0, damping=12.5),
    "right_elbow_joint": ImplicitJointControllerCfg(stiffness=500.0, damping=12.5),
    "right_wrist_roll_joint": ImplicitJointControllerCfg(stiffness=200.0, damping=5.0),
    "right_wrist_pitch_joint": ImplicitJointControllerCfg(stiffness=200.0, damping=5.0),
    "right_wrist_yaw_joint": ImplicitJointControllerCfg(stiffness=100.0, damping=2.5),
}
