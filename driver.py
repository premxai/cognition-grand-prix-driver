"""Official entry point for the road geometry experiment."""

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from participants.worker_policy import Driver


class Drive(Driver):
    use_geometry_head = True


drive = Drive()
