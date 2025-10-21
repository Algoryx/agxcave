* AgxCave -> AGXCave
* torch is installed automatically. But not sb3
* tensorboard is not installed with pip install -e .
* train.py and random_agent.py does not exist clean on windows.
* readme says I can set logger to none. But I cannot.


## performance notes
Some of the observations are under post when collecting signals.
But every other type of observation that requires some sort of python calculations are under the specific python calls.

### AgxCave-Rock-Capturing-v0
Training for 12,288 steps takes ~48.4s for the process running the environment


| method                                | cum_time | ncalls | percentage |   |
|---------------------------------------|----------|--------|------------|---|
| env.step                              | 48.21    | 12288  | 99.64      |   |
| sim.stepForward                       | 40.93    | 13569  | 89.49      |   |
| signals.py:_update_outputs            | 2.31     | 13569  | 4.78       |   |
| observation_manager.py:compute        | 2.15     | 12309  | 4.43       |   |
| reward_manager.py:compute             | 5.16     | 12309  | 10.66      |   |
| rewards.py:rotate_vector_by_quat_xyzw | 1.059    | 12309  | 2.19%      |   |

The observations takes about 9% of the total stepping time of the environment. Which is less then the reward computations. Also not everything is not movable to openPLX. But some are.


A lot of the time for the reward computations is that it constantly does agx.py:get etc.
And also that it then sends to torch and to do transformations of vector values.
torch.tensor takes 0.7 s in total. It is done 258447 times. On a lot of floats that is gotten from agx.
for example

```
tip_pos_agx = robot.tool.tool_tip.getPosition()
tip_rot_agx = robot.tool.tool_tip.getRotation().asVec4()
tip_pos = torch.tensor([tip_pos_agx.x(), tip_pos_agx.y(), tip_pos_agx.z()], device=env.device)
tip_rot_xyzw = torch.tensor([tip_rot_agx.x(), tip_rot_agx.y(), tip_rot_agx.z(), tip_rot_agx.w()], device=env.device)
rock_pos = torch.tensor([rock_pos_agx.x(), rock_pos_agx.y(), rock_pos_agx.z()], device=env.device)
```

and are then used to calculate

```
# Convert rock position to the bucket's local coordinate frame.
vec_to_rock_world = rock_pos - tip_pos
vec_to_rock_local = rotate_vector_by_quat_xyzw(tip_rot_xyzw, vec_to_rock_world, inverse=True)
# 1a. Smooth score for being past the tip (front-to-back)
smooth_past_tip = 0.5 * (torch.tanh(80 * (vec_to_rock_local[0] - 0.15)) + 1.0)
```

and many other things. With torch. Instead of doing it on the agx vec3 and quats directly. and then only returning the final float reward as torch.tensor.

Not sure it will be faster do do it in AGX instead. But it might.

At least you should gain in minimizing .x() getting etc.
