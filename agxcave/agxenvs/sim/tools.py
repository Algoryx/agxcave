# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

import agxPython, agxOSG

def root():
    return agxPython.getContext().environment.getSceneRoot()

def sim():
    return agxPython.getContext().environment.getSimulation()

def app() -> agxOSG.ExampleApplication:
    return agxPython.getContext().environment.getApplication()