# Viktor Wiberg | viktor.wiberg@algoryx.com

from abc import ABC, abstractmethod
from typing import Type, Iterable

import agx
import agxCollide
from agxTerrain import Terrain
import agxSDK

from agxcave.agxenvs.assets.asset_base import AssetBase
from agxcave.agxenvs.assets.komatsu_excavator import KomatsuExcavator

from .contact_material_cfg import ContactMaterialBaseCfg
from .contact_material_cfg import ExcavatorTerrainContactMaterialCfg


class TerrainContactMaterial(ABC):
    def __init__(
        self,
        cfg: ContactMaterialBaseCfg,
        sim: agxSDK.Simulation,
        terrain: Terrain,
    ) -> None:
        self.cfg = cfg
        self.sim = sim
        self.terrain = terrain

    @abstractmethod
    def configure_contact_materials(self, asset: AssetBase):
        raise NotImplementedError

    def _apply_material(
        self, material: agx.Material, geometries: Iterable[agxCollide.Geometry]
    ) -> None:
        """
        Helper to apply material to all geometries that have collisions enabled.
        """
        for g in geometries:
            if g.getEnableCollisions():
                g.setMaterial(material)


class ExcavatorTerrainContactMaterial(TerrainContactMaterial):
    cfg: ExcavatorTerrainContactMaterialCfg

    def __init__(
        self,
        cfg: ExcavatorTerrainContactMaterialCfg,
        sim: agxSDK.Simulation,
        terrain: Terrain,
    ) -> None:
        super().__init__(cfg, sim, terrain)

    def configure_contact_materials(self, asset: KomatsuExcavator):
        self.configure_track_terrain_contact_material(asset)
        bucket_material = self.set_tool_material(asset)
        self.configure_bucket_terrain_contact_material(bucket_material)
        self.configure_bucket_particle_contact_material(bucket_material)

    def configure_track_terrain_contact_material(self, vehicle: KomatsuExcavator):
        """
        Configure contact materials between the terrain and excavator tracks
        """
        cfg = self.cfg
        mgr = self.sim.getMaterialManager()
        terrain_material = self.terrain.getMaterial()
        track_material = self.set_track_material(vehicle)

        cm = mgr.getOrCreateContactMaterial(track_material, terrain_material)

        primary = agx.ContactMaterial.PRIMARY_DIRECTION
        secondary = agx.ContactMaterial.SECONDARY_DIRECTION

        cm.setRestitution(cfg.track_terrain_restitution)
        cm.setFrictionCoefficient(cfg.friction_coeff_primary, primary)
        cm.setFrictionCoefficient(cfg.friction_coeff_secondary, secondary)
        cm.setSurfaceViscosity(cfg.surface_viscosity_primary, primary)
        cm.setSurfaceViscosity(cfg.surface_viscosity_secondary, secondary)

        # instantiate the friction model
        half_mass = 0.5 * vehicle.get_mass()
        frame = vehicle.ref_body.getFrame()
        primary_friction_direction = agx.Vec3.Y_AXIS()
        model_cls: Type[agx.FrictionModel] = cfg.friction_model_cls

        try:
            model = model_cls(
                half_mass,
                frame,
                primary_friction_direction,
                agx.FrictionModel.DIRECT,
                False,
            )
        except Exception as e:
            raise RuntimeError(f"Unsupported friction model {model_cls}: {e}") from e

        cm.setFrictionModel(model)

    def configure_bucket_terrain_contact_material(self, bucket_material: agx.Material):
        terrain_material = self.terrain.getMaterial(Terrain.MaterialType_TERRAIN)
        mgr = self.sim.getMaterialManager()
        cm = mgr.getOrCreateContactMaterial(bucket_material, terrain_material)

        cfg = self.cfg
        cm.setRestitution(cfg.bucket_terrain_restitution)
        cm.setYoungsModulus(cfg.bucket_terrain_youngs)
        cm.setFrictionCoefficient(cfg.bucket_particle_friction_coeff)

    def configure_bucket_particle_contact_material(self, bucket_material: agx.Material):
        particle_material = self.terrain.getMaterial(Terrain.MaterialType_PARTICLE)
        mgr = self.sim.getMaterialManager()
        cm = mgr.getOrCreateContactMaterial(bucket_material, particle_material)

        cfg = self.cfg
        cm.setRestitution(cfg.bucket_particle_restitution)
        cm.setYoungsModulus(cfg.bucket_particle_youngs)
        cm.setFrictionCoefficient(cfg.bucket_particle_friction_coeff)
        cm.setRollingResistanceCoefficient(cfg.bucket_particle_rr_coeff)

    def set_tool_material(self, vehicle) -> agx.Material:
        material = agx.Material(self.cfg.bucket_material_name)
        self._apply_material(material, vehicle.bucket_body.getGeometries())
        return material

    def set_track_material(self, vehicle) -> agx.Material:
        material = agx.Material(self.cfg.track_material_name)
        for track in vehicle.tracks:
            it = track.nodes().begin()
            while it != track.nodes().end():
                node = it.get()
                body = node.getRigidBody()
                self._apply_material(material, body.getGeometries())
                it.inc()

        return material
