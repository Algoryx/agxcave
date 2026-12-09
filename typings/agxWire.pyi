from __future__ import annotations

from typing import Any

import agxSDK

def __getattr__(name: str) -> Any: ...

class Wire(agxSDK.StepEventListener): ...
