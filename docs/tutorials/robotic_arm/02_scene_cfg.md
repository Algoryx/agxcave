# Part 2: `SceneCfg`

[Back to tutorial overview](../robotic_arm.md)

**Previous:** [Project setup](01_project_setup.md)

**Next:** [`ActionCfg`](03_action_cfg.md)

This step adds the robot, table, cube, and contact materials to the AGX scene.

## Define the Scene

Open the file `custom_task_cfg.py` and find the `SceneCfg` class. Here we will define everything that exists in the AGX scene:

- Viewer position and debug screen options.
- Robot or vehicle asset.
- Terrain model and material settings.
- Mesh objects, target markers, sensors, and contact materials.

Add the following to `SceneCfg`:

```python
from agxcave.agxenvs.assets.Franka.franka import FRANKA_PANDA_CFG
from agxcave.agxenvs.assets.rigid_body_cfg import BoxRigidBodyCfg

    robot = FRANKA_PANDA_CFG
    table = BoxRigidBodyCfg(
        name="table",
        size=(0.91, 1.28, 1.0),
        material_name="TableMaterial",
        color=(0.3, 0.3, 0.3),
        motion_control="static",
        init_state=BoxRigidBodyCfg.InitialStateCfg(
            pos=(0.3439, 0.0, -0.503),
            rot=(0.0, 0.0, 0.70710678, 0.70710678),
        ),
    )
    cube = BoxRigidBodyCfg(
        name="cube",
        size=(0.048, 0.048, 0.048),
        material_name="BoxMaterial",
        density=1000.0,
        color=(0.8, 0.2, 0.2),
        cm_frame_visual=True,
        motion_control="dynamics",
        init_state=BoxRigidBodyCfg.InitialStateCfg(
            pos=(0.5, 0.0, 0.055),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )
```

Now you can visually test the scene with the following command. If you are
unsure about the task name, run the `agxcave list-tasks` command. Note that the
training code is still just a placeholder, so the robot will do nothing.

It's usually a good idea to run this command after every tutorial step, to make sure there are no errors in the code.

```bash
uv run agxcave random-agent agxcave/PandaSandbox-Custom-Task-v0 --num_episodes 3
```

(Press Escape to exit the viewer)

Let's add the contact materials. These will be needed later, they define the
contact between the fingers and the cube.

```python
from agxcave.agxenvs.scene.materials.contact_material_cfg import (
    ContactMaterialCfg,
    ContactMaterialParametersCfg,
    FrictionModelCfg,
    AssetMaterialRef,
)

    # Contact material between cube and table
    cube_table_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
        entity2=AssetMaterialRef(asset_name="table", material_name="TableMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=1.0,
        ),
        friction_model=FrictionModelCfg(),
    )

    # Contact material between cube and left finger
    left_finger_cube_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="robot", material_name="PandaFingerMaterial"),
        entity2=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=0.6,
        ),
        friction_model=FrictionModelCfg(),
    )

    # Contact material between cube and right finger
    right_finger_cube_cm = ContactMaterialCfg(
        entity1=AssetMaterialRef(asset_name="robot", material_name="PandaFingerMaterial"),
        entity2=AssetMaterialRef(asset_name="cube", material_name="BoxMaterial"),
        mode="create",
        parameters=ContactMaterialParametersCfg(
            restitution=0.0,
            friction_coefficient=0.6,
        ),
        friction_model=FrictionModelCfg(),
    )
```

---

**Next:** [`ActionCfg`](03_action_cfg.md)
