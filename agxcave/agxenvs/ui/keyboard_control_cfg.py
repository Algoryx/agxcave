# Karam Daaboul | daaboul@fzi.de

from __future__ import annotations

from dataclasses import MISSING
from agxcave.agxenvs.utils.configclass import configclass
import time
import numpy as np


@configclass
class KeyboardControlCfg:
    """Configuration for keyboard control system"""
    @configclass
    class JointKeyMappingCfg:
        """Configuration for a single joint's keyboard mapping"""
        key_positive: str = MISSING
        key_negative: str = MISSING
        doc: str = MISSING
        max_value: float = MISSING
        min_value: float = MISSING

    joint_mappings: dict[str, JointKeyMappingCfg] = MISSING
    hold_time: float = 0.1

#   Example:
#    @classmethod
#    def excavator_cfg(cls) -> KeyboardControlCfg:
#        """Configuration for an excavator-like machine"""
#        return cls(
#            joint_mappings={
#                "boom": JointKeyMappingCfg(
#                    key_positive='w',
#                    key_negative='s',
#                    doc="Boom up/down - 'w'/'s'",
#                    max_torque=100.0
#                ),
#                "arm": JointKeyMappingCfg(
#                    key_positive='a',
#                    key_negative='d',
#                    doc="Arm in/out - 'a'/'d'",
#                    max_torque=80.0
#                ),
#                "bucket": JointKeyMappingCfg(
#                    key_positive='q',
#                    key_negative='e',
#                    doc="Bucket curl - 'q'/'e'",
#                    max_torque=60.0
#                ),
#                "swing": JointKeyMappingCfg(
#                    key_positive='z',
#                    key_negative='c',
#                    doc="Swing left/right - 'z'/'c'",
#                    max_torque=120.0
#                )
#            }
#        )