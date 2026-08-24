+++
from = "0.23.4"
to = "0.24.0"
+++

The standard OpenPLX bundles have breaking changes between version 0.23.4 and 0.24.0.
Update all `.openplx` files in the project taking into account the following API updates:

Vehicles bundle namespace updates:

Vehicles.Bulldozers -> Vehicles.Bulldozer
MachineModeling.Rippers -> Vehicles.Ripper

Relative namespace updates used within vehicle models:

Bulldozers -> Bulldozer
Rippers -> Ripper

Moved models and namespace roots:

MachineModeling.Rippers -> Vehicles.Ripper
DriveTrain.MechanicalDriveTrains.TwoWheelTemplate -> Vehicles.DriveTrain.TwoWheelDifferential
Vehicles.Bulldozers.Components.DriveTrains.DualTrack -> Vehicles.DriveTrain.DualTrackDifferential

Connector trait rename:

CoreConnectors -> BaseConnectors

Examples:

```openplx
with Vehicles.Rippers.Interfaces.Frame.CoreConnectors
```

becomes:

```openplx
with Vehicles.Ripper.Interfaces.Frame.BaseConnectors
```

and:

```openplx
drive_train is DriveTrain.MechanicalDriveTrains.TwoWheelTemplate
```

becomes:

```openplx
drive_train is Vehicles.DriveTrain.TwoWheelDifferential
```
