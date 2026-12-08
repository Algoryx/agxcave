# Karam Daaboul | daaboul@fzi.de
# Inspired by IsaacLab: https://github.com/isaac-sim/IsaacLab

import agxPython


def root():
    return None


def sim():
    return agxPython.getContext().environment.getSimulation()


def app():
    return None
