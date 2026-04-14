from importlib.metadata import entry_points

from .excavator import *
from .forwarder import *
from .humanoid import *

# This discovers external "task providers".
# external task providers must make sure to add the source
# which register environments as an entry_point to agxcave.tasks
def _load_external_tasks():
    for ep in entry_points(group="agxcave.tasks"):
        ep.load()
_load_external_tasks()
