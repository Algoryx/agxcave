+++
from = "0.34.1"
to = "0.35.0"
+++

## Explicit body implementations in MachineModeling

`MachineModeling.Components.Primitive.Base.body` now has type
`Physics3D.Bodies.Body`, rather than `Physics3D.Bodies.RigidBody`. Concrete models
that inherited the rigid body default must explicitly specialize the attribute
to preserve their behavior. This also applies through custom base models and
traits, not just declarations that name the standard base directly.

Review these owned body attributes:

| Model or configuration | Attribute to specialize |
| --- | --- |
| `Components.Primitive.Base` and its generic descendants | `body` |
| `Components.Primitive.Axle.Base` | `body` |
| `Components.Primitive.Link.CustomLength` | `body` |
| `Actuators.Linear.Cylinder.Part` | `body` |
| `Actuators.Linear.Cylinder.Base` and its descendants | `barrel.body` and `rod.body` |

All names in the table are relative to `MachineModeling`.

### Preserve a rigid component

Before:

```openplx
MyPart is MachineModeling.Components.Primitive.Base:
    body.is_dynamic: false
    body.geometry is Physics3D.Geometries.Box:
        size: {1, 0.2, 0.2}
```

After:

```openplx
MyPart is MachineModeling.Components.Primitive.Base:
    body becomes Physics3D.Bodies.RigidBody:
        is_dynamic: false
        geometry is Physics3D.Geometries.Box:
            size: {1, 0.2, 0.2}
```

Add the specialization once in the concrete model or shared rigid base used by
your instances. Keep common interfaces generic when they are also used by
flexible variants. A model that already specializes `body` to a rigid or concrete
flexible type needs no additional specialization.

### Models using shape traits

`Axle.Traits.Cylindrical` and `Link.Traits.ConvexShape` no longer select a rigid
body. Keep the trait and explicitly choose the body type:

```openplx
MyAxle is MachineModeling.Components.Primitive.Axle.Base:
    with MachineModeling.Components.Primitive.Axle.Traits.Cylindrical
    body becomes Physics3D.Bodies.RigidBody
    diameter: 0.05
    length: 0.4

MyLink is MachineModeling.Components.Primitive.Link.CustomLength:
    with MachineModeling.Components.Primitive.Link.Traits.ConvexShape
    body becomes Physics3D.Bodies.RigidBody
    length: 0.8
```

`MachineModeling.Components.Primitive.Axle.RigidCylindrical` already specializes
its body. Models inheriting that implementation do not need this change.

### Cylinder actuators

Choose an implementation for both parts. To retain rigid parts with generated
cylinder contact geometry:

```openplx
MyCylinder is MachineModeling.Actuators.Linear.Cylinder.Base:
    min_length: 1.0
    stroke_length: 0.5
    barrel.body becomes Physics3D.Bodies.RigidBody with MachineModeling.Actuators.Linear.Traits.CylinderShape:
        diameter: 0.1
    rod.body becomes Physics3D.Bodies.RigidBody with MachineModeling.Actuators.Linear.Traits.CylinderShape:
        diameter: 0.05
```

The inherited `RigidCylinderPart` trait supplies the connector and dimension
interface; its name no longer restricts the body to a rigid implementation.
Its generated contact geometry is now supplied separately by `CylinderShape`.
Add that trait if the model relied on the generated cylinder, or keep your own
geometry and inertia definitions.

### References and rigid-only consumers

`Components.Composite.BearingPair.body` accepts `Physics3D.Bodies.Body` and remains
a reference. Existing assignments such as `body: my_rigid_body` can stay as they
are; the bearing pair does not create a body that needs specializing.

If a custom reference slot or downstream interface specifically requires a rigid
body, declare that slot as `Physics3D.Bodies.RigidBody reference`, or narrow an
inherited slot with `body becomes Physics3D.Bodies.RigidBody`. Assigning a rigid
object to a broadly typed reference does not narrow the reference's declared
type.

Generated C++ accessors for generalized body attributes now return
`std::shared_ptr<Physics3D::Bodies::Body>`. Update code that calls rigid-specific
members to use a rigid specialization or a checked
`std::dynamic_pointer_cast<Physics3D::Bodies::RigidBody>`.

These changes require manual review of the model's intended body implementation;
they are not applied by `migration_tool.py`.
