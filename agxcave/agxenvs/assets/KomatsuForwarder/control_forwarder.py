import agx
import agxOSG
import agxCollide
import agxSDK
import agxRender
import agxTerrain

from agxPythonModules.utils.callbacks import KeyboardCallback as KeyboardInput
from agxPythonModules.utils.environment import application, simulation, root, init_app

from forwarder_895 import Forwarder895
from forwarder_895_cfg import KOMATSU_FORWARDER_CFG
from control_signals import drive_velocity_input
from agxcave.agxenvs.terrains.terrain_model import TerrainModel
from agxcave.agxenvs.terrains.terrain_model_cfg import TerrainModelCfg


class ForwarderControl:
    """
    Simple class for controlling a forwarder with keyboard inputs
    """

    def __init__(self, forwarder):
        super().__init__()
        self.target_speed = 1.5  # Speed amplitude for the vehicle (m/s)
        self.steer_amplitude = 0.5  # Angular velocity of turning hinge
        self.forwarder = forwarder

    def handle_forward(self, key) -> bool:
        """
        Handle forward key press/release events.

        :param key: Key event object
        :return: True if key handling was successful
        """
        if key.down:
            drive_velocity_input(self.forwarder, self.target_speed)  # Move forward on key press
        else:
            drive_velocity_input(self.forwarder, 0.0)  # Stop on key release

    def handle_backward(self, key) -> bool:
        """
        Handle backward key press/release events.

        :param key: Key event object
        :return: True if key handling was successful
        """
        if key.down:
            drive_velocity_input(self.forwarder, -self.target_speed)  # Move backward on key press
        else:
            drive_velocity_input(self.forwarder, 0.0)  # Stop on key release

    def handle_left(self, key) -> bool:
        """
        Handle left key press/release events.

        :param key: Key event object
        :return: True if key handling was successful
        """
        if key.down:
            self.forwarder.signals.send("articulation_vel_input", -self.steer_amplitude)
        else:
            self.forwarder.signals.send("articulation_vel_input", 0.0)  # Stop on key release

    def handle_right(self, key) -> bool:
        """
        Handle right key press/release events.

        :param key: Key event object
        :return: True if key handling was successful
        """
        if key.down:
            self.forwarder.signals.send("articulation_vel_input", self.steer_amplitude)
        else:
            self.forwarder.signals.send("articulation_vel_input", 0.0)  # Stop on key release

    def setup_keyboard_listener(self):
        """
        Set up keyboard listeners for forward and backward controls.
        """
        KeyboardInput.bind(
            name="forward", key=agxSDK.GuiEventListener.KEY_Up, callback=self.handle_forward
        )
        KeyboardInput.bind(
            name="backward", key=agxSDK.GuiEventListener.KEY_Down, callback=self.handle_backward
        )
        KeyboardInput.bind(
            name="left", key=agxSDK.GuiEventListener.KEY_Left, callback=self.handle_left
        )
        KeyboardInput.bind(
            name="right", key=agxSDK.GuiEventListener.KEY_Right, callback=self.handle_right
        )


def setup_contact_material(terrain, vehicle):
    tire_material = vehicle.materials["tires"]
    ground_material = terrain.getMaterial(agxTerrain.Terrain.MaterialType_TERRAIN)

    # Contact material
    tire_ground_contact_material = (
        simulation().getMaterialManager().getOrCreateContactMaterial(tire_material, ground_material)
    )
    simulation().add(tire_ground_contact_material)

    # Set contact material's friction coeffs
    tire_ground_contact_material.setFrictionCoefficient(1.0, agx.ContactMaterial.PRIMARY_DIRECTION)
    tire_ground_contact_material.setFrictionCoefficient(
        1.0, agx.ContactMaterial.SECONDARY_DIRECTION
    )

    # Set contact material restitution
    tire_ground_contact_material.setRestitution(0.0)

    # Set fricton model
    tire_ground_friction = agx.ScaleBoxFrictionModel()
    tire_ground_friction.setSolveType(agx.FrictionModel.DIRECT_AND_ITERATIVE)
    tire_ground_contact_material.setFrictionModel(tire_ground_friction)


def add_ground():
    texture = "data/textures/grid.png"
    ground = agxCollide.Geometry(agxCollide.Box(100, 100, 0.1))
    simulation().add(ground)
    node = agxOSG.createVisual(ground, root())
    agxOSG.setTexture(node, texture, True, 0, 10, 10)


# Build the simulation scene
def build_scene():
    """
    Build a simple scene with a forwarder and terrain.
    NOTE: This is just for testing and debugging and not the standard entry point when creating an
    environment.
    """
    # Read and set up forwarder from OpenPLX-file
    vehicle = Forwarder895(KOMATSU_FORWARDER_CFG, simulation())
    print(f"total mass: {vehicle.get_mass()} kg")

    # Set up keyboard listener for controlling the vehicle
    vehicle_control = ForwarderControl(vehicle)
    vehicle_control.setup_keyboard_listener()

    terrain = TerrainModel(TerrainModelCfg(), root(), simulation())
    terrain.reset()
    setup_contact_material(terrain.terrain, vehicle)

    # Fix near and far plane of camera to remove some flickering
    camera_data = application().getCameraData()
    camera_data.nearClippingPlane = 0.1
    camera_data.farClippingPlane = 5000
    application().applyCameraData(camera_data)

    application().getSceneDecorator().setBackgroundColor(agxRender.Color.LightSkyBlue().asVec4f())


if __name__ == "__main__":
    init = init_app(name="__main__", scenes=[(build_scene, "1")], autoStepping=True)
