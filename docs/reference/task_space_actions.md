# Task-space actions

Relative task-space position and pose actions resolve their scaled displacement
against the measured end-effector pose once in `process_actions()`. All inner
physics steps pursue that fixed target. A new action references the latest
measured pose, even if the previous target has not been reached. Rotational
increments use base-frame rotation vectors in radians and left-multiply the
measured quaternion. With `constrain_orientation=True`, relative and absolute
position actions hold orientation measured at action arrival. Absolute pose commands also resolve their target during
processing. Position and pose actions initialize their target to the current
pose (or position when orientation is unconstrained) and restore it on reset. Velocity actions initialize
and reset their velocity target to zero. Each subclass resolves its generic target
during processing and uses it directly during application. Targets are always defined.

This corrects the earlier behavior that reapplied each delta on every physics
step. Existing policies or teleoperation settings that relied on that repeated
application may need their action scale retuned for the policy update rate.


[All reference](../README.md#reference)
