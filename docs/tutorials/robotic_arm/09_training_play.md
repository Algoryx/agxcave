# Part 9: Training and play

[Back to tutorial overview](../robotic_arm.md)

**Previous:** [`CurriculumCfg`](08_curriculum_cfg.md)

This step shows how to train the task and play the trained policy.

## Training

To start the training with the default settings, run the following command:

```bash
uv run agxcave train agxcave/PandaSandbox-Custom-Task-v0 --headless --num-envs 16 --device cuda --total-timesteps 100000
```

The command will print the configuration for each environment, you can read this output to make sure that the configuration is correct. Then it will start training the policy which should take about a minute, depending on the speed of the computer.

After the training is complete it will print the path to the trained policy.

Checkpoints and training metrics are saved under
`agxcave_outputs/sb3/agxcave/PandaSandbox-Custom-Task-v0/<experiment>/<timestamp>/`.
The run's `tensorboard/` directory can be visualized with
[TensorBoard](https://www.tensorflow.org/).

## Play

Use the play command to test the trained policy.

**Replace the model path with the `final_model.zip` path printed by the train command above.**

```bash
uv run agxcave play sb3 agxcave/PandaSandbox-Custom-Task-v0 agxcave_outputs/sb3/agxcave/PandaSandbox-Custom-Task-v0/panda_sandbox_custom_task_sb3/2026-05-12_15-56-33/final_model.zip
```

This will use the same scene and use the trained policy to solve the task.

Note that this amount of training is not enough to solve this task, but you can experiment with the settings and total timesteps to try and solve the task.
