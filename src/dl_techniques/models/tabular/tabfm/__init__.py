"""TabFM (tabular foundation model, ``tabfm-1.0.0``) public API.

Re-exports the model class and its factory. The weight map and the checkpoint loader
live in ``dl_techniques.models.tabular.tabfm.official_weights`` and are imported from
there; importing this package does not import them.
"""

from .model import TabFM, create_tabfm

__all__ = [
    'TabFM',
    'create_tabfm',
]
