# Decision log for AGXCave

## Play env.yaml

Decision: Use saved env.yaml when playing trained policy.

Decision: Allow hydra overrides for both train and play command.

### Reasoning

Playing the policy with the saved env.yaml makes sure everything is configured the same way as in training. It's also needed when using --hydra-multirun because each run may have a different env.yaml.

Hydra overrides can still be usable for the play command, for example to test the policy in environments that were not used in training.

### Pros

- Pretrained policies will still work if config is changed.

### Cons

- Some breaking changes might make the saved env.yaml no longer compatible, for example OpenPLX breaking changes.

### Alternatives

- Always use current config for play command.
- Only use hydra overrides for train command.

## Consistent command line interface (2026-09-22)

Decision: Use explicit framework subcommands, such as `sb3` and `lerobot`, for common workflows, including playback and training.

### Reasoning

Having a consistent command line interface helps with discoverability for new users. It can also be used as an API for other applications (for example AGX-Browser).

### Pros

- Functionality discoverable from command line.
- Each framework can expose only the options it supports for each workflow.
- Command structure can remain consistent as additional frameworks and workflows are added.

### Cons

- Users must select a framework subcommand.
- Shared options must be kept consistent across framework implementations.

### Alternatives

- Keep separate framework-specific scripts as the only interfaces.
- Infer the framework from supplied configuration or model paths.

## Storing pretrained policies (2026-09-22)

Decision: Pretrained policies should be stored in a separate directory structure within the repo with keys for task name and framework (for example sb3, lerobot).

Review 2026-10-02: A small problem have arised when running agxcave from a separate project with agxcave as a dependency. In that case the path to the pretrained policy will be somewhere inside the .venv like ".venv/share/agxcave/pretrained" which differs from the documentation. However we decided to ignore this problem because in the future we want to separate assets from the lib completely, so this problem should dissapear.

### Reasoning

We want to be able to showcase what AGXCave can achieve. The goal is to have a pretrained policy for each task.

### Pros

- Easy to find the policy for a task.
- Policies are always available in the repo without additional downloads.

### Cons

- Every download of AGXCave needs to download all policies.

### Alternatives

- Download policies somewhere else.
