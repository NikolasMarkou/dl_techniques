"""Shared plumbing for the three BEiT trainers.

Deliberately SMALL. It holds exactly two things, and one of them is not written here
at all:

1. :func:`build_optimizer` — RE-EXPORTED from ``train.common.optimizer``. The
   ``learning_rate_schedule_builder`` / ``optimizer_builder`` block. (The image data comes
   from ``train.common.image_streams`` and ``train.common.classification_data``.)
2. :func:`load_frozen_tokenizer` — the only genuinely BEiT-specific helper: load a saved
   VQ-VAE, freeze it, VERIFY its code grid, and hand back a callable that produces the
   MIM targets. It is WRITTEN in ``train.common.pretrain_run`` and RE-EXPORTED here.

There is NO shared config dataclass and NO shared ``train()`` orchestrator: each trainer
owns its own ``TrainingConfig``, ``parse_arguments()`` and ``config_from_args()`` so that
an argparse flag which never reaches the config is a LOCAL, greppable, testable defect
rather than an inherited one.
"""

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

# DECISION plan-2026-08-11T012340-f63796dc/D-008
# `build_optimizer` is IMPORTED, not re-implemented.
# WHAT NOT TO DO: do NOT copy the function's body into this file "so the BEiT package
# is self-contained". It is already optimizer-generic.
# The cross-package import is the house convention, not an exception: `train/dino/
# train_dino.py` imports it too, and `train/graph_energy_transformer/common.py:24`
# re-exports `build_optimizer` the same way. Its HOME is `train.common.optimizer`, not
# `train.energy_transformer.common` where it was originally written (four packages consume
# it); `train.energy_transformer.common` re-exports it and both paths resolve to the SAME
# OBJECT. See decisions.md D-008.
from train.common.optimizer import build_optimizer  # re-exported
# `load_frozen_tokenizer` moved to `train.common.pretrain_run` (plan 0cf2bb0d, Step 2: `train.api` and `train.common` import no
# legacy trainer); imported back, one direction, until this module is deleted. Both names resolve to the SAME objects.
from train.common.pretrain_run import load_frozen_tokenizer  # re-exported

__all__ = [
    "build_optimizer",
    "load_frozen_tokenizer",
]
