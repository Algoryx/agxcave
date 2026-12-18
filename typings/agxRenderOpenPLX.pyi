from typing import Any

import agxOpenPLX
import agxSDK

def __getattr__(name: str) -> Any: ...
def loadOpenPlxFile(
    simulation: agxSDK.Simulation, path: str, optionalParameters: agxOpenPLX.OptParams = ..., /
) -> agxOpenPLX.LoadResult: ...
