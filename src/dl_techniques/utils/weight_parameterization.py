"""Refuse a weights load across two parameterizations of the same weights.

A layer that can store a categorical weight either as softmax logits or as
square-root simplex coordinates has the same number of variables, of the same
shapes, in both modes. Keras 3 matches saved variables to a layer's variables by
position, so without a check a file saved in one mode loads into the other with no
message and yields a different distribution.

:class:`WeightParameterizationTag` closes that hole: a non-default mode writes one
extra entry, the tag, next to the layer's variables, and loading compares it with
the mode of the layer being loaded into.
"""

from typing import Any

import numpy as np

# ---------------------------------------------------------------------

#: Key of the tag inside a layer's variable store. Keras names variables "0", "1", ...
PARAMETERIZATION_TAG_KEY = "weight_parameterization"


class WeightParameterizationTag:
    """Mixin: tag a layer's saved variables with its non-default parameterization.

    Interface contract, for every class that uses it:

    - **Bases**: list it BEFORE ``keras.layers.Layer`` (and before any base that
      overrides ``save_own_variables`` or ``load_own_variables``). It reaches the
      real save and load through ``super()``.
    - **Attribute**: the class holds its parameterization as a ``str`` in the
      attribute named by ``parameterization_attribute``, set in ``__init__`` and
      constant afterwards. The default name is ``"parameterization"``; a class
      whose argument is called something else overrides the class attribute, e.g.
      ``parameterization_attribute = "selection_parameterization"``.
    - **Default**: ``default_parameterization`` (``"softmax"``) is the mode that
      writes no tag. Files of that mode are exactly the files the class wrote
      before it took the mixin, and such older files load into that mode.
    - **Scope**: only the variables the layer owns itself. A sublayer saves its
      own variables, so a sublayer with its own parameterization needs the mixin
      too, and a parent's tag says nothing about its children.
    - **Returns**: both methods return ``None``.
    - **Failure mode**: ``load_own_variables`` raises ``ValueError``, naming both
      parameterizations and before any variable is assigned, when the store's tag
      (or its absence) disagrees with the layer. ``keras.Model.load_weights`` and
      ``keras.saving.load_model`` re-raise it as their own ``ValueError`` with this
      message inside. ``load_weights(..., skip_mismatch=True)`` turns it into a
      warning and leaves the layer's weights as they were. A store with no entries
      at all is passed to Keras, whose own count error applies, unless this layer
      has just refused a file: Keras retries a failed sublayer under its other
      paths and reports the last error, so the refusal is raised again.

    Not covered, because these paths never call the two methods: ``set_weights``,
    direct ``variable.assign`` and the legacy ``.h5`` (non ``.weights.h5``) format.

    Not compared: the coordinate radius of a ``square_root`` layer. The tag names the
    parameterization only, so a file saved at one radius loads into a layer of
    another. The probabilities load unchanged, because they do not depend on the row
    norm. The rows keep the saved norm until the loading layer's constraint runs
    after the first optimizer step, so only the size of that step differs.

    A class needs nothing else: no registration, no ``get_config`` entry and no
    extra variable.
    """

    #: Name of the instance attribute that holds the parameterization.
    parameterization_attribute: str = "parameterization"
    #: The parameterization whose saved files carry no tag.
    default_parameterization: str = "softmax"

    def save_own_variables(self, store: Any) -> None:
        """Save the layer's variables, then the tag if the mode is not the default.

        :param store: The mutable mapping Keras passes for this layer.
        """
        super().save_own_variables(store)
        parameterization = getattr(self, self.parameterization_attribute)
        if parameterization != self.default_parameterization:
            # Bytes as uint8: h5py cannot store a numpy unicode array.
            store[PARAMETERIZATION_TAG_KEY] = np.frombuffer(parameterization.encode("utf-8"), dtype=np.uint8)

    def load_own_variables(self, store: Any) -> None:
        """Check the store's tag against the layer's mode, then load the variables.

        :param store: The mapping Keras passes for this layer.
        :raises ValueError: If the store was saved under another parameterization.
        """
        keys = list(store.keys())
        if not keys:
            # DECISION plan-2026-12-16T123229-904e59a9/D-015
            # Do NOT pass an empty store straight to Keras after a refusal. A sublayer that
            # raised is not marked visited, so Keras 3.8 retries it under its ``layers/...``
            # path, where nothing is saved, and reports only the LAST error: a count mismatch
            # that names neither parameterization. See decisions.md D-015.
            refusal = getattr(self, "_parameterization_refusal", None)
            if refusal is not None:
                raise ValueError(refusal)
            super().load_own_variables(store)
            return
        self._parameterization_refusal = None

        tagged = PARAMETERIZATION_TAG_KEY in keys
        if tagged:
            saved = np.asarray(store[PARAMETERIZATION_TAG_KEY]).tobytes().decode("utf-8")
        else:
            saved = self.default_parameterization
        own = getattr(self, self.parameterization_attribute)
        # DECISION plan-2026-12-16T123229-904e59a9/D-004
        # The comparison runs BEFORE any variable is assigned. Do NOT drop it because the
        # variable names differ between modes: Keras 3.8 matches saved variables by position
        # and never reads the names, so without this check logits load as coordinates (and
        # the reverse) silently. See decisions.md D-004.
        if saved != own:
            self._parameterization_refusal = (
                f"Layer '{getattr(self, 'name', type(self).__name__)}' ({type(self).__name__}) has "
                f"{self.parameterization_attribute}='{own}', but the weights being loaded were saved "
                f"with {self.parameterization_attribute}='{saved}'. The two parameterizations store "
                "different quantities in weights of the same shape, so they cannot be loaded into "
                f"each other. Build the layer with {self.parameterization_attribute}='{saved}' to "
                "read this file."
            )
            raise ValueError(self._parameterization_refusal)
        if tagged:
            store = {key: store[key] for key in keys if key != PARAMETERIZATION_TAG_KEY}
        super().load_own_variables(store)
