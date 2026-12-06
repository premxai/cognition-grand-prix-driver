"""Compact PPO driver with a camera-predicted speed-profile ceiling."""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from participants.waypoint_policy import WaypointDriver
from participants.worker_policy import Driver

Drive = WaypointDriver
drive = Driver()
