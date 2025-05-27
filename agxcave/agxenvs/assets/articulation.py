# agxcave/agxenvs/assets/articulation.py

from __future__ import annotations
from typing import TYPE_CHECKING
import agxOSG
import agx

from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.sim.tools import root

if TYPE_CHECKING:
    from .asset_cfg import ArticulationCfg

class Articulation(AssetBase):
    """
    Base for any multi-body AGX asset (Cart, Robot, …).
    Subclasses implement:
      - build(self, sim, cfg)  → should create bodies & joints and call
           self._register_body(name, body)
           self._register_joint(name, joint)
      - reset(self)            → put it back to its initial pose
    """

    cfg: ArticulationCfg

    def __init__(self, cfg: ArticulationCfg, sim=None):
        from agxcave.agxenvs.sim.tools import sim as default_sim

        # simulation handle
        self.sim    = sim or default_sim()
        # containers for build()
        self.bodies = {}   # name -> agx.RigidBody
        self.joints = {}   # name -> agx.Constraint
        super().__init__(cfg)

    def _initialize_impl(self):
        # call the subclass build; it must fill self.bodies & self.joints
        raise NotImplementedError("Articulation subclasses must implement __initialize_impl()")


    def _create_visual(self):
        # create a visual for every registered body
        for body in self.bodies.values():
            node = agxOSG.createVisual(body, root())
            # optionally color them if cfg provides a dict of colors
            if hasattr(self.cfg, "color_map") and body in self.cfg.color_map:
                c = self.cfg.color_map[body]
                agxOSG.setDiffuseColor(node, agxOSG.Vec4f(*c, 1.0))

    def _register_body(self, name: str, body: agx.RigidBody):
        self.bodies[name] = body

    def _register_joint(self, name: str, joint: agx.Constraint):
        self.joints[name] = joint

    ###########
    # Subclasses MUST implement these two:
    ###########

    def reset(self):
        """
        Return the bodies/joints to their starting configuration.
        """
        raise NotImplementedError("Articulation subclasses must implement reset()")
