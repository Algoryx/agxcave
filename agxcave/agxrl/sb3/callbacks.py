# Copyright (c) 2025, AGX Cave Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Custom callbacks for SB3 training."""

import logging
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

logger = logging.getLogger(__name__)


class VecNormalizeCheckpointCallback(BaseCallback):
    """Custom callback to save VecNormalize statistics with model checkpoints."""
    
    def __init__(self, save_freq: int, save_path: str, name_prefix: str = "model_checkpoint", verbose: int = 1):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path
        self.name_prefix = name_prefix
        
    def _on_step(self) -> bool:
        if self.num_timesteps % self.save_freq == 0:
            # Save model checkpoint
            model_path = f"{self.save_path}/{self.name_prefix}_{self.num_timesteps}_steps"
            self.model.save(model_path)
            
            # Save VecNormalize statistics if used
            if isinstance(self.model.env, VecNormalize):
                vec_normalize_path = f"{self.save_path}/vec_normalize_{self.num_timesteps}_steps.pkl"
                self.model.env.save(vec_normalize_path)
                if self.verbose > 0:
                    logger.info(f"Saved model checkpoint: {model_path}.zip")
                    logger.info(f"Saved VecNormalize stats: {vec_normalize_path}")
            else:
                if self.verbose > 0:
                    logger.info(f"Saved model checkpoint: {model_path}.zip")
                    
        return True