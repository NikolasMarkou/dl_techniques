"""TabFM (tabular foundation model, ``tabfm-1.0.0``) public API.

Re-exports the model class, its factory, the weight map and the two loaders of the
official checkpoints. The leaf import stays light: ``safetensors`` is imported inside
:func:`load_tabfm_safetensors`, only when a file is loaded.
"""

from .model import TabFM, create_tabfm
from .official_weights import (
    load_tabfm_safetensors,
    load_tabfm_state_dict,
    tabfm_weight_map,
)

__all__ = [
    'TabFM',
    'create_tabfm',
    'tabfm_weight_map',
    'load_tabfm_state_dict',
    'load_tabfm_safetensors',
]
