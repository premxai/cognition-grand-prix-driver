import json
import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from participants.compact_gate_policy import BudgetedCompactGateDriver
from participants.waypoint_policy import WaypointConfig, WaypointDriver

_CONFIG = json.loads(os.environ.get("WAYPOINT_TUNE_CONFIG", "{}"))
if _CONFIG.pop("baseline", False):
    Drive = BudgetedCompactGateDriver
else:
    class Drive(WaypointDriver):
        def __init__(self):
            super().__init__(WaypointConfig(**_CONFIG))
