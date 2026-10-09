from importlib.metadata import entry_points

from .excavator import *
from .forwarder import *
from .manipulation import *
from .locomotion import *
from .registry import AGXCAVE_NAMESPACE, agxcave_task_id, get_registered_task_ids, iter_registered_task_specs
from .WARA import *


# This discovers external "task providers".
# external task providers must make sure to add the source
# which register environments as an entry_point to agxcave.tasks
def _load_external_tasks():
    for ep in entry_points(group="agxcave.tasks"):
        ep.load()


_load_external_tasks()
