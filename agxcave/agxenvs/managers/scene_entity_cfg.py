from dataclasses import MISSING

from agxcave.agxenvs.utils.configclass import configclass

@configclass
class SceneEntityCfg:
    name: str = MISSING              # e.g. "robot"
    body_names: str | list[str] | None = None
    body_ids: list[int] | slice = slice(None)
    preserve_order: bool = False

    def resolve(self, scene):
        entity = scene[self.name]            # GenericRobot
        if self.body_names is not None:
            self.body_ids, _ = entity.find_bodies(
                self.body_names, preserve_order=self.preserve_order
            )
