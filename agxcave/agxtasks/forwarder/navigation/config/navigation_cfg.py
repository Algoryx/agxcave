# Viktor Wiberg | viktor.wiberg@algoryx.com

import torch  # TODO remove later


from agxcave.agxenvs.utils.configclass import configclass
from agxcave.agxenvs.managers import (
    RewardTermCfg,
    ObservationTermCfg,
    ObservationGroupCfg,
)
from agxcave.agxtasks.forwarder.forwarder_base_cfg import ForwarderBaseEnvCfg




# TODO Add reward function (like its a small thing to do)
@configclass
class NavigationRewardsCfg:
    dummy = RewardTermCfg(
        func=lambda _: torch.tensor(1),
        weight=1.0,
    )


# TODO Add observation space
@configclass
class NavigationObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_dummy = ObservationTermCfg(
            func=lambda _: torch.tensor([1.0]).unsqueeze(0),
        )

    policy: PolicyCfg = PolicyCfg()


@configclass
class NavigationEnvCfg(ForwarderBaseEnvCfg):
    # Only override those we changed.
    rewards: NavigationRewardsCfg = NavigationRewardsCfg()
    observations: NavigationObservationsCfg = NavigationObservationsCfg()

    def __post_init__(self):
        '''
        Remove action related to the crane
        '''
        self.actions.slew = None
        self.actions.boom = None
        self.actions.stick = None
        self.actions.extension = None
        self.actions.grapple_grip = None
        self.actions.grapple_rotate = None
