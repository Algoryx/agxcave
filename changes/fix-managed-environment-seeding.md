  - Seed managed environment RNGs at reset and give each SB3 worker a reproducible, distinct random stream.
    Resumed SB3 training uses the current `agent.seed` for the training process and worker seed calculation.
