"""Default official entry point for the lightweight contestant starter."""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from participants.compact_gate_policy import CompactGateDriver
from participants.worker_policy import Driver

Drive = CompactGateDriver
drive = Driver()
