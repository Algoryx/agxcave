# Part 9: Training and play

[Back to tutorial overview](../robotic_arm.md)

**Previous:** [`CurriculumCfg`](08_curriculum_cfg.md)

This step shows how to train the task and play the trained policy.

## Validate the completed task

After implementing the preceding configuration steps, run one headless episode:

```bash
uv run agxcave random-agent agxcave/PandaSandbox-Custom-Task-v0 --headless --render-interval 0 --num-episodes 1
```

The command should construct the scene, execute an episode, and exit without a
configuration error. Random actions need not accomplish the task.

## Training

To start the training with the default settings, run the following command:

```bash
uv run agxcave train agxcave/PandaSandbox-Custom-Task-v0 --headless --num-envs 16 --device cuda --total-timesteps 100000
```

The command will print the configuration for each environment, you can read this output to make sure that the configuration is correct. Then it will start training. Runtime depends on the hardware and simulation settings.

After the training is complete it will print the path to the trained policy.

Checkpoints and training metrics are saved under
`agxcave_outputs/sb3/PandaSandbox-Custom-Task-v0/<experiment>/<timestamp>/`.
The run's `tensorboard/` directory can be visualized with
[TensorBoard](https://www.tensorflow.org/).

## Play

Use the play command to test the trained policy.

**Replace the model path with the `final_model.zip` path printed by the train command above.**

```bash
uv run agxcave play sb3 agxcave/PandaSandbox-Custom-Task-v0 agxcave_outputs/sb3/PandaSandbox-Custom-Task-v0/panda_sandbox_custom_task_sb3/2026-05-12_15-56-33/final_model.zip
```

This loads the policy in the task scene so you can inspect its behavior.

This short run is a training/playback smoke test. It is not expected to produce a successful policy. Increase the training budget and evaluate the task outcome as described in the [SB3 guide](../../guides/stable_baselines3.md).
