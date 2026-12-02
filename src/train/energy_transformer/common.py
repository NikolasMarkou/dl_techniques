"""Shared plumbing for the two Energy Transformer trainers.

Deliberately SMALL (D-005). It holds only the two things both trainers genuinely share:

1. :func:`build_optimizer` — the ``learning_rate_schedule_builder`` / ``optimizer_builder``
   block. It is no longer WRITTEN here: it was promoted to :mod:`train.common.optimizer`
   (four packages consume it) and is RE-EXPORTED below, object identity intact. (The image
   data comes from ``train.common.image_streams`` and ``train.common.classification_data``.)
2. :class:`EnergyTraceCallback` — the out-of-graph energy-descent probe. WRITTEN in ``train.common.pretrain_run`` and RE-EXPORTED here.

There is NO shared config dataclass and NO shared ``train()`` orchestrator: each trainer owns
its own ``TrainingConfig``, ``parse_arguments()`` and ``config_from_args()`` so that an
argparse flag which never reaches the config is a LOCAL, greppable, testable defect rather
than an inherited one.
"""

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

# `build_optimizer` was PROMOTED the same way, to `train.common.optimizer` (4
# consuming packages, 9 call sites); re-exported here so every existing
# `train.energy_transformer.common` import path keeps resolving TO THE SAME
# OBJECT -- see that module's D-007 anchor, and beit's/dino's identity tests.
from train.common.optimizer import build_optimizer  # re-exported (D-007)
# `EnergyTraceCallback` moved to `train.common.pretrain_run` (plan 0cf2bb0d, Step 2: `train.api` and `train.common` import no
# legacy trainer); imported back, one direction, until this module is deleted. Both names resolve to the SAME object.
from train.common.pretrain_run import EnergyTraceCallback  # re-exported

# Same idiom as `train/graph_energy_transformer/common.py`: `__all__` is what marks
# the re-exported names above as USED (pyflakes does not honour a noqa comment).
__all__ = [
    "build_optimizer",
    "EnergyTraceCallback",
]
