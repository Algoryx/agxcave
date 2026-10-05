+++
from = "0.28.0"
to = "0.29.0"
+++

The standard OpenPLX bundles have breaking changes between version 0.28.0 and
0.29.0.
Update all `.openplx` files in the project taking into account the following
API updates:

The linear cylinder actuator family now lives under
`MachineModeling.Actuators.Linear.Cylinder.*`.

Examples:

`MachineModeling.Actuators.Linear.Cylinder`
-> `MachineModeling.Actuators.Linear.Cylinder.Base`

`MachineModeling.Actuators.Linear.CylinderPart`
-> `MachineModeling.Actuators.Linear.Cylinder.Part`

`MachineModeling.Actuators.Linear.CylinderBearings`
-> `MachineModeling.Actuators.Linear.Cylinder.WithBearings`

The cylinder-specific configuration traits now live alongside the cylinder
models instead of under the cylinder connection namespace.

Example:

`MachineModeling.Actuators.Linear.Connections.Cylinder.Configurations.RotationalLockConnector`
-> `MachineModeling.Actuators.Linear.Cylinder.Configurations.RotationalLockConnector`
