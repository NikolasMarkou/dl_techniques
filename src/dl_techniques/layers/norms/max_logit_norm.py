"""MaxLogit normalization for out-of-distribution detection.

The module holds three layers from "Decoupling MaxLogit for Out-of-Distribution
Detection":

* ``MaxLogitNorm`` divides the logits by their L2 norm. It is the only
  shape-preserving layer in the file.
* ``DecoupledMaxLogit`` splits the MaxLogit score into a cosine part and a
  magnitude part and returns both alongside their weighted sum.
* ``DMLPlus`` returns one of those two parts, chosen by ``component``, for use
  in a two-model ensemble.

Why the split helps. A logit vector carries two independent signals: its
direction, which says which class the sample resembles, and its length, which
says how strongly. Dividing by the L2 norm separates them. The direction part
becomes a unit vector whose largest entry is a cosine similarity, and the length
part becomes a single scalar per sample. An out-of-distribution sample can be
unusual in either signal, and keeping them apart lets a detector score each one.

**Shapes are not uniform across this module. Read the per-class diagrams.**
Measured on a ``(4, 16)`` input:

.. code-block:: text

    MaxLogitNorm()                 ->  one tensor    (4, 16)
    DecoupledMaxLogit()            ->  3-tuple       (4,), (4,), (4,)
    DMLPlus(component="focal")     ->  one tensor    (4,)
    DMLPlus(component="center")    ->  2-tuple       (4,), (4, 1)

Only ``MaxLogitNorm`` keeps the input shape. The other two reduce the normalized
axis away, and two of the four registry keys return a tuple rather than a
tensor, so a caller cannot swap one of these layers for another and cannot treat
them like the rest of the ``norms`` package.

References:
    - Zhang, Z., & Xiang, X. (2023). "Decoupling MaxLogit for
      Out-of-Distribution Detection". In Proceedings of the IEEE/CVF Conference
      on Computer Vision and Pattern Recognition (CVPR), pp. 3388-3397.
      doi:10.1109/CVPR52729.2023.00330
"""

import keras
from typing import Optional, Tuple, Dict, Any, Union, Literal

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger
from dl_techniques.layers.norms._masking import _FeatureAxisMaskingMixin
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.layers.norms._common import (
    canonical_axis, require_choice, require_positive, resolve_axes,
)
from dl_techniques.utils.dtype_policy import statistics_dtype

# ---------------------------------------------------------------------


def _reduced_shape(
        input_shape: Tuple[Optional[int], ...],
        axis: int,
) -> Tuple[Optional[int], ...]:
    """Return ``input_shape`` with ``axis`` removed.

    Shared by :class:`DecoupledMaxLogit` and :class:`DMLPlus`, whose
    ``compute_output_shape`` methods were two copies of this loop.

    :param input_shape: Shape tuple of the input tensor.
    :type input_shape: Tuple[Optional[int], ...]
    :param axis: The normalized axis.
    :type axis: int

    :return: The shape without the normalized axis.
    :rtype: Tuple[Optional[int], ...]
    """
    shape = list(input_shape)
    if axis == -1 or axis == len(shape) - 1:
        return tuple(shape[:-1])
    return tuple(shape[:axis] + shape[axis + 1:])


@register_dl_technique("dl_techniques.layers.norms.max_logit_norm")
class MaxLogitNorm(_FeatureAxisMaskingMixin, keras.layers.Layer):
    """Divide logits by their L2 norm along ``axis``.

    The layer computes ``inputs / sqrt(sum(inputs^2, axis) + epsilon)``. The
    reduction keeps its dimension, so the output has the same shape as the
    input, and each row has L2 norm ``1.0`` to float32 rounding while
    ``sum(inputs^2)`` is far above ``epsilon``. This is the only
    shape-preserving layer in this module.

    ``epsilon`` sits inside the square root, so an all-zero row does not divide
    by zero. On a zero input the norm is ``sqrt(epsilon)`` (``3.1623e-04`` at
    the default ``1e-7``) and the output is exactly ``0.0``.

    ``supports_masking`` holds only while ``axis`` is the feature axis: no
    cross-position leak at ``axis=-1``, a large one at ``axis=1``
    (``test_the_norms_propagate_masks.py``); ``_FeatureAxisMaskingMixin`` in
    ``_masking.py`` decides it.

    ``DecoupledMaxLogit`` and ``DMLPlus`` carry no such flag. They reduce the
    axis away, so the mask shape would no longer match the output shape, and
    both inherit the ``keras.layers.Layer`` default of ``False``.

    **Architecture Overview:**

    .. code-block:: text

                      inputs: x   (B, C)
                              │
                              ▼
        ┌─────────────────────────────────────────────┐
        │ squared = square(inputs)      (B, C)        │
        │ norm = sqrt(sum(squared, axis,              │
        │        keepdims=True) + eps)  (B, 1)        │
        └─────────────────────┬───────────────────────┘
                              │
                              ▼
        ┌─────────────────────────────────────────────┐
        │ output = inputs / norm        (B, C)        │
        └─────────────────────┬───────────────────────┘
                              │
                              ▼
              output: ONE tensor   (B, C)   SAME shape as x

    :param axis: Axis reduced by the L2 norm. Defaults to -1, the class axis.
    :type axis: int
    :param epsilon: Constant added inside the square root. Must be strictly
        positive. Defaults to 1e-7.
    :type epsilon: float
    :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
    :type kwargs: Any

    :ivar axis: The configured axis, stored exactly as passed.
    :vartype axis: int
    :ivar epsilon: The configured epsilon, stored exactly as passed.
    :vartype epsilon: float
    :ivar supports_masking: ``True`` only while ``axis`` names the trailing axis.
        A property of ``_FeatureAxisMaskingMixin``.
    :vartype supports_masking: bool

    :raises ValueError: If ``epsilon`` is not strictly positive. Measured:
        ``epsilon=0.0`` raises ``ValueError: epsilon must be positive, got 0.0``.

    Example:

    .. code-block:: python

        import keras
        from dl_techniques.layers.norms import MaxLogitNorm

        logits = keras.random.normal((4, 16))
        scores = MaxLogitNorm()(logits)
    """

    def __init__(
        self,
        axis: int = -1,
        epsilon: float = 1e-7,
        **kwargs: Any
    ) -> None:
        """Validate ``epsilon`` and store the configuration.

        The layer owns no weights, so nothing is created here or in ``build()``.

        :param axis: Axis reduced by the L2 norm.
        :type axis: int
        :param epsilon: Constant added inside the square root. Must be strictly
            positive.
        :type epsilon: float
        :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
        :type kwargs: Any

        :raises ValueError: If ``epsilon`` is not strictly positive.
        """
        super().__init__(**kwargs)

        # Validate inputs early
        self._validate_config(epsilon)

        # Store ALL configuration parameters - required for get_config()
        self.axis = canonical_axis(axis, allow_sequence=False)
        self.epsilon = epsilon

        logger.debug(f"Initialized MaxLogitNorm with axis={axis}, epsilon={epsilon}")

    def _validate_config(self, epsilon: float) -> None:
        """Reject a non-positive ``epsilon``.

        :param epsilon: Constant added inside the square root.
        :type epsilon: float

        :raises ValueError: If ``epsilon`` is not strictly positive.
        """
        require_positive("epsilon", epsilon)

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Check ``axis`` against the input rank. The layer owns no weights.

        ``super().build()`` lets ``_FeatureAxisMaskingMixin`` record the rank, and
        runs only on the first build, so ``supports_masking`` keeps that answer.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]
        """
        # Validation only: raises on an axis this input rank cannot have, and on
        # axis 0, the batch dimension (owner item O8).
        resolve_axes(
            self.axis,
            len(input_shape),
            owner=type(self).__name__,
            sort=False,
        )
        if self.built:
            return

        super().build(input_shape)

    def call(
        self,
        inputs: keras.KerasTensor,
        training: Optional[bool] = None
    ) -> keras.KerasTensor:
        """Return ``inputs`` divided by its L2 norm along ``axis``.

        :param inputs: Input logits tensor.
        :type inputs: keras.KerasTensor
        :param training: Unused. The layer behaves the same in both modes.
        :type training: Optional[bool]

        :return: A tensor of the same shape as ``inputs``, with unit L2 norm
            along ``axis``.
        :rtype: keras.KerasTensor
        """
        # Statistics dtype: the reduction must not run in the compute dtype. Under
        # mixed_float16 a 1000-class input at RMS 9 overflows sum(x**2) (fp16 max is
        # 65504), the norm becomes inf and the output collapses to exactly zero.
        out_dtype = inputs.dtype
        stat_dtype = statistics_dtype(out_dtype)
        x_stat = keras.ops.cast(inputs, stat_dtype)

        # Compute L2 norm with numerical stability
        squared = keras.ops.square(x_stat)
        norm = keras.ops.sqrt(
            keras.ops.sum(squared, axis=self.axis, keepdims=True) + self.epsilon
        )

        # L2 normalize
        return keras.ops.cast(x_stat / norm, out_dtype)

    def compute_output_shape(self, input_shape: Tuple[Optional[int], ...]) -> Tuple[Optional[int], ...]:
        """Return ``input_shape`` unchanged.

        The reduction uses ``keepdims=True``, so nothing collapses.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]

        :return: The same shape as the input.
        :rtype: Tuple[Optional[int], ...]
        """
        return input_shape

    def get_config(self) -> Dict[str, Any]:
        """Return the constructor configuration for serialization.

        :return: A dictionary carrying ``axis`` and ``epsilon`` on top of the
            base ``Layer`` config.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "axis": list(self.axis) if isinstance(self.axis, tuple) else self.axis,
            "epsilon": float(self.epsilon),
        })
        return config


@register_dl_technique("dl_techniques.layers.norms.max_logit_norm")
class DecoupledMaxLogit(keras.layers.Layer):
    """Split the MaxLogit score into a cosine part and a magnitude part.

    **This layer is NOT shape-preserving and it returns THREE tensors.** It
    reduces ``axis`` away and returns the tuple ``(output, max_cosine,
    max_norm)``. Measured on a ``(4, 16)`` input the three shapes are ``(4,)``,
    ``(4,)`` and ``(4,)``. Measured on a ``(2, 5, 16)`` input at the default
    ``axis=-1`` they are ``(2, 5)``, ``(2, 5)`` and ``(2, 5)``.

    The three tensors are:

    * ``max_cosine`` -- the largest entry of the unit-norm logit vector. It is
      the direction signal and lies in ``[-1, 1]``.
    * ``max_norm`` -- ``sqrt(sum(inputs ** 2, axis) + epsilon)``, the L2 norm
      with ``epsilon`` INSIDE the root. It is the magnitude signal. The ``max``
      in the code reduces an axis that ``keepdims=True`` already left at size 1,
      so it takes that quantity through unchanged. It equals ``||inputs||_2``
      only while ``||inputs||_2 ** 2 >> epsilon``: at unit scale the gap is
      below float32 resolution, and it grows as ``||inputs||_2 ** 2`` falls
      toward ``epsilon``, since ``sqrt(n ** 2 + epsilon) - n`` is about
      ``epsilon / (2 n)`` for ``n ** 2 >> epsilon``.
    * ``output`` -- exactly ``cosine_weight * max_cosine + max_norm``. ``cosine_weight``
      is the fixed weight on the cosine (direction) term.

    ``cosine_weight`` is a fixed hyperparameter, not a learned weight. The layer owns
    no weights at all.

    ``supports_masking`` stays at the ``keras.layers.Layer`` default of
    ``False``, since the reduced output no longer has a position axis for a mask
    to describe.

    **Architecture Overview:**

    .. code-block:: text

                            inputs: x   (B, C)
                                    │
                                    ▼
        ┌────────────────────────────────────────────────────────┐
        │ norm = sqrt(sum(square(inputs), axis,                  │
        │        keepdims=True) + eps)          (B, 1)           │
        └─────────────┬───────────────────────────┬──────────────┘
                      │                           │
                      ▼                           │
        ┌────────────────────────────┐            │
        │ normalized =               │            │
        │   inputs / norm    (B, C)  │            │
        └─────────────┬──────────────┘            │
                      │                           │
                      ▼                           ▼
        ┌────────────────────────────┐  ┌────────────────────────┐
        │ max_cosine =               │  │ max_norm =             │
        │   max(normalized,          │  │   max(norm,            │
        │       axis=axis)           │  │       axis=axis)       │
        └─────────────┬──────────────┘  └───────────┬────────────┘
                      │ (B,)                        │ (B,)
                      ▼                             ▼
        ┌────────────────────────────────────────────────────────┐
        │ output = cosine_weight * max_cosine + max_norm  (B,)   │
        └────────────────────────────────────────────────────────┘

        returns a 3-TUPLE, in this order:
          (output, max_cosine, max_norm)   shapes (B,) (B,) (B,)

    :param cosine_weight: Weight applied to ``max_cosine`` in the combined score. A
        fixed hyperparameter, not a learned weight. Must be strictly positive.
        Defaults to 1.0.
    :type cosine_weight: float
    :param axis: Axis reduced by the L2 norm and by both maxima. Defaults to -1.
    :type axis: int
    :param epsilon: Constant added inside the square root. Must be strictly
        positive. Defaults to 1e-7.
    :type epsilon: float
    :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
    :type kwargs: Any

    :ivar cosine_weight: The configured weight, stored exactly as passed.
    :vartype cosine_weight: float
    :ivar axis: The configured axis, stored exactly as passed.
    :vartype axis: int
    :ivar epsilon: The configured epsilon, stored exactly as passed.
    :vartype epsilon: float

    :raises ValueError: If ``cosine_weight`` is not strictly positive. Measured:
        ``cosine_weight=0.0`` raises ``ValueError: cosine_weight must be positive, got
        0.0``.
    :raises ValueError: If ``epsilon`` is not strictly positive.

    Example:

    .. code-block:: python

        import keras
        from dl_techniques.layers.norms import DecoupledMaxLogit

        logits = keras.random.normal((4, 16))
        combined, max_cosine, max_norm = DecoupledMaxLogit(cosine_weight=1.0)(logits)
    """

    def __init__(
        self,
        cosine_weight: float = 1.0,
        axis: int = -1,
        epsilon: float = 1e-7,
        **kwargs: Any
    ) -> None:
        """Validate ``cosine_weight`` and ``epsilon`` and store the configuration.

        :param cosine_weight: Weight applied to ``max_cosine``. A fixed
            hyperparameter, not a learned weight. Must be strictly positive.
        :type cosine_weight: float
        :param axis: Axis reduced by the L2 norm and by both maxima.
        :type axis: int
        :param epsilon: Constant added inside the square root. Must be strictly
            positive.
        :type epsilon: float
        :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
        :type kwargs: Any

        :raises ValueError: If ``cosine_weight`` is not strictly positive.
        :raises ValueError: If ``epsilon`` is not strictly positive.
        """
        super().__init__(**kwargs)

        # Validate inputs early
        self._validate_config(cosine_weight, epsilon)

        # Store ALL configuration parameters - required for get_config()
        self.cosine_weight = float(cosine_weight)
        self.axis = canonical_axis(axis, allow_sequence=False)
        self.epsilon = epsilon

        logger.debug(
            f"Initialized DecoupledMaxLogit with cosine_weight={cosine_weight}, "
            f"axis={axis}, epsilon={epsilon}"
        )

    def _validate_config(self, cosine_weight: float, epsilon: float) -> None:
        """Reject a non-positive ``cosine_weight`` or ``epsilon``.

        :param cosine_weight: Weight applied to ``max_cosine``.
        :type cosine_weight: float
        :param epsilon: Constant added inside the square root.
        :type epsilon: float

        :raises ValueError: If ``cosine_weight`` is not strictly positive.
        :raises ValueError: If ``epsilon`` is not strictly positive.
        """
        require_positive("cosine_weight", cosine_weight)
        require_positive("epsilon", epsilon)

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Resolve the normalization axis against the input rank.

        The layer owns no weights, so ``build`` exists only to refuse an axis
        that does not exist for this rank before the reduction reaches the
        backend.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]

        :raises ValueError: If ``axis`` is out of range for this rank or names
            the batch dimension (axis 0).
        """
        # Validation only: raises on an axis this input rank cannot have, and on
        # axis 0, the batch dimension (owner item O8).
        resolve_axes(
            self.axis,
            len(input_shape),
            owner=type(self).__name__,
            sort=False,
        )
        super().build(input_shape)

    def call(
        self,
        inputs: keras.KerasTensor,
        training: Optional[bool] = None
    ) -> Tuple[keras.KerasTensor, keras.KerasTensor, keras.KerasTensor]:
        """Return the combined score and both of its components.

        The reduced axis is removed from all three results, so this call changes
        the rank of its input.

        :param inputs: Input logits tensor.
        :type inputs: keras.KerasTensor
        :param training: Unused. The layer behaves the same in both modes.
        :type training: Optional[bool]

        :return: The 3-tuple ``(output, max_cosine, max_norm)``. All three drop
            ``axis``; on a ``(4, 16)`` input all three are ``(4,)``.
        :rtype: Tuple[keras.KerasTensor, keras.KerasTensor, keras.KerasTensor]
        """
        # Statistics dtype: see MaxLogitNorm.call for the fp16 overflow this avoids.
        out_dtype = inputs.dtype
        stat_dtype = statistics_dtype(out_dtype)
        x_stat = keras.ops.cast(inputs, stat_dtype)

        # Compute L2 norm with numerical stability
        squared = keras.ops.square(x_stat)
        norm = keras.ops.sqrt(
            keras.ops.sum(squared, axis=self.axis, keepdims=True) + self.epsilon
        )

        # Compute normalized features (cosine)
        normalized = x_stat / norm

        # Get maximum cosine similarity (remove keepdims for final output)
        max_cosine = keras.ops.max(normalized, axis=self.axis)

        # `norm` keeps the reduced axis at size 1, so dropping it is a squeeze,
        # not a max; the result has the same shape as `max_cosine` above.
        max_norm = keras.ops.squeeze(norm, axis=self.axis)

        # Combine with the fixed cosine weight (a hyperparameter, not a trained weight)
        output = self.cosine_weight * max_cosine + max_norm

        return (
            keras.ops.cast(output, out_dtype),
            keras.ops.cast(max_cosine, out_dtype),
            keras.ops.cast(max_norm, out_dtype),
        )

    def compute_output_shape(
            self,
            input_shape: Tuple[Optional[int], ...]
    ) -> Tuple[Tuple[Optional[int], ...], Tuple[Optional[int], ...], Tuple[Optional[int], ...]]:
        """Return the three output shapes, each with ``axis`` removed.

        Measured: ``(4, 16)`` gives ``((4,), (4,), (4,))``, and ``(2, 5, 16)``
        at ``axis=1`` gives ``((2, 16), (2, 16), (2, 16))``.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]

        :return: The shapes of ``(output, max_cosine, max_norm)``, which are
            always equal to each other.
        :rtype: Tuple[Tuple[Optional[int], ...], Tuple[Optional[int], ...], Tuple[Optional[int], ...]]
        """
        output_shape = _reduced_shape(input_shape, self.axis)

        # All three outputs have the same shape
        return (output_shape, output_shape, output_shape)

    def get_config(self) -> Dict[str, Any]:
        """Return the constructor configuration for serialization.

        :return: A dictionary carrying ``cosine_weight``, ``axis`` and ``epsilon`` on
            top of the base ``Layer`` config.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "cosine_weight": self.cosine_weight,
            "axis": list(self.axis) if isinstance(self.axis, tuple) else self.axis,
            "epsilon": float(self.epsilon),
        })
        return config


@register_dl_technique("dl_techniques.layers.norms.max_logit_norm")
class DMLPlus(keras.layers.Layer):
    """Return one half of the decoupled MaxLogit score, chosen by ``component``.

    DML+ trains two separate models, one for each half, and ensembles their
    scores. This layer is the head of one of them. ``component="focal"``
    returns the cosine half and ``component="center"`` returns the magnitude
    half.

    **The two settings return DIFFERENT things, with different arity.** Measured
    on a ``(4, 16)`` input:

    .. code-block:: text

        component="focal"     ->  ONE tensor    (4,)
        component="center"    ->  2-TUPLE       (4,)  and  (4, 1)

    ``"center"`` returns ``(max_norm, norm)``. The second element is the
    ``keepdims=True`` norm itself, kept so a caller can rescale the logits with
    the same factor the score came from; the reduced axis stays at size 1 rather
    than being removed. Measured on a ``(2, 5, 16)`` input at the default
    ``axis=-1``: ``(2, 5)`` and ``(2, 5, 1)``.

    Neither setting is shape-preserving. The outputs of this layer match
    ``DecoupledMaxLogit``'s components exactly: ``focal`` equals ``max_cosine``
    and ``center[0]`` equals ``max_norm``.

    ``normalized`` is computed only on the ``"focal"`` path. The ``"center"`` path
    reads ``norm`` alone, which is why the diagram forks at ``norm``.

    ``supports_masking`` stays at the ``keras.layers.Layer`` default of
    ``False``, since both settings drop the reduced axis.

    **Architecture Overview:**

    .. code-block:: text

                          inputs: x   (B, C)
                                  │
                                  ▼
        ┌─────────────────────────────────────────────────────┐
        │ norm = sqrt(sum(square(inputs), axis,               │
        │        keepdims=True) + eps)       (B, 1)           │
        └─────────────┬─────────────────────────┬─────────────┘
                      │ component               │ component
                      │   == "focal"            │   == "center"
                      ▼                         │
        ┌───────────────────────────┐           │
        │ normalized =              │           │
        │   inputs / norm  (B, C)   │           │
        └─────────────┬─────────────┘           │
                      │                         │
                      ▼                         ▼
        ┌───────────────────────────┐  ┌────────────────────────────┐
        │ max(normalized,           │  │ max_norm =                 │
        │     axis=axis)            │  │   squeeze(norm, axis=axis) │
        └─────────────┬─────────────┘  └─────────┬───────────┬──────┘
                      │ (B,)                     │ (B,)      │ (B, 1)
                      ▼                          ▼           ▼
        returns ONE tensor       returns a 2-TUPLE, in this order:
          (B,)                     (max_norm, norm)   (B,)  (B, 1)

    :param component: ``"focal"`` for the cosine half, ``"center"`` for the
        magnitude half. Required; there is no default, because the two settings
        return different things.
    :type component: Literal["focal", "center"]
    :param axis: Axis reduced by the L2 norm and by the maximum. Defaults to -1.
    :type axis: int
    :param epsilon: Constant added inside the square root. Must be strictly
        positive. Defaults to 1e-7.
    :type epsilon: float
    :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
    :type kwargs: Any

    :ivar component: The configured setting, stored exactly as passed.
    :vartype component: Literal["focal", "center"]
    :ivar axis: The configured axis, stored exactly as passed.
    :vartype axis: int
    :ivar epsilon: The configured epsilon, stored exactly as passed.
    :vartype epsilon: float

    :raises ValueError: If ``component`` is neither ``"focal"`` nor
        ``"center"``. Measured: ``component="bogus"`` raises ``ValueError:
        component must be 'focal' or 'center', got bogus``.
    :raises ValueError: If ``epsilon`` is not strictly positive.

    Example:

    .. code-block:: python

        import keras
        from dl_techniques.layers.norms import DMLPlus

        logits = keras.random.normal((4, 16))
        max_cosine = DMLPlus(component="focal")(logits)
        max_norm, norm = DMLPlus(component="center")(logits)
    """

    def __init__(
        self,
        component: Literal["focal", "center"],
        axis: int = -1,
        epsilon: float = 1e-7,
        **kwargs: Any
    ) -> None:
        """Validate ``component`` and ``epsilon`` and store the configuration.

        :param component: ``"focal"`` or ``"center"``.
        :type component: Literal["focal", "center"]
        :param axis: Axis reduced by the L2 norm and by the maximum.
        :type axis: int
        :param epsilon: Constant added inside the square root. Must be strictly
            positive.
        :type epsilon: float
        :param kwargs: Additional keyword arguments for ``keras.layers.Layer``.
        :type kwargs: Any

        :raises ValueError: If ``component`` is neither ``"focal"`` nor
            ``"center"``.
        :raises ValueError: If ``epsilon`` is not strictly positive.
        """
        super().__init__(**kwargs)

        # Validate inputs early
        self._validate_config(component, epsilon)

        # Store ALL configuration parameters - required for get_config()
        self.component = component
        self.axis = canonical_axis(axis, allow_sequence=False)
        self.epsilon = epsilon

        logger.debug(
            f"Initialized DMLPlus with component={component}, axis={axis}, epsilon={epsilon}"
        )

    def _validate_config(self, component: str, epsilon: float) -> None:
        """Reject an unknown ``component`` or a non-positive ``epsilon``.

        :param component: ``"focal"`` or ``"center"``.
        :type component: str
        :param epsilon: Constant added inside the square root.
        :type epsilon: float

        :raises TypeError: If ``component`` is not a str or ``epsilon`` is not a
            real number.
        :raises ValueError: If ``component`` is neither ``"focal"`` nor
            ``"center"``.
        :raises ValueError: If ``epsilon`` is not strictly positive.
        """
        require_choice("component", component, ("focal", "center"))
        require_positive("epsilon", epsilon)

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Resolve the normalization axis against the input rank.

        The layer owns no weights, so ``build`` exists only to refuse an axis
        that does not exist for this rank before the reduction reaches the
        backend.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]

        :raises ValueError: If ``axis`` is out of range for this rank or names
            the batch dimension (axis 0).
        """
        # Validation only: raises on an axis this input rank cannot have, and on
        # axis 0, the batch dimension (owner item O8).
        resolve_axes(
            self.axis,
            len(input_shape),
            owner=type(self).__name__,
            sort=False,
        )
        super().build(input_shape)

    def call(
        self,
        inputs: keras.KerasTensor,
        training: Optional[bool] = None
    ) -> Union[keras.KerasTensor, Tuple[keras.KerasTensor, keras.KerasTensor]]:
        """Return the half of the score named by ``component``.

        The two branches differ in arity, so a caller that unpacks the result
        must know which ``component`` it built.

        :param inputs: Input logits tensor.
        :type inputs: keras.KerasTensor
        :param training: Unused. The layer behaves the same in both modes.
        :type training: Optional[bool]

        :return: For ``"focal"``, one tensor with ``axis`` removed. For
            ``"center"``, the 2-tuple ``(max_norm, norm)``, where ``norm`` keeps
            the reduced axis at size 1.
        :rtype: Union[keras.KerasTensor, Tuple[keras.KerasTensor, keras.KerasTensor]]
        """
        # Statistics dtype: see MaxLogitNorm.call for the fp16 overflow this avoids.
        out_dtype = inputs.dtype
        stat_dtype = statistics_dtype(out_dtype)
        x_stat = keras.ops.cast(inputs, stat_dtype)

        # Compute L2 norm with numerical stability
        squared = keras.ops.square(x_stat)
        norm = keras.ops.sqrt(
            keras.ops.sum(squared, axis=self.axis, keepdims=True) + self.epsilon
        )

        if self.component == "focal":
            # Focal model returns MaxCosine. The normalized features are computed
            # HERE: the center branch never read them, so computing them above
            # wasted a division on every call.
            normalized = x_stat / norm
            return keras.ops.cast(keras.ops.max(normalized, axis=self.axis), out_dtype)

        # Center model returns MaxNorm and norm factor. `norm` keeps the reduced
        # axis at size 1, so dropping it is a squeeze, not a max.
        max_norm = keras.ops.squeeze(norm, axis=self.axis)
        return keras.ops.cast(max_norm, out_dtype), keras.ops.cast(norm, out_dtype)

    def compute_output_shape(
            self,
            input_shape: Tuple[Optional[int], ...]
    ) -> Union[Tuple[Optional[int], ...], Tuple[Tuple[Optional[int], ...], Tuple[Optional[int], ...]]]:
        """Return one shape for ``"focal"`` and a pair of shapes for ``"center"``.

        Measured on ``(4, 16)``: ``"focal"`` gives ``(4,)`` and ``"center"``
        gives ``((4,), (4, 1))``. Measured on ``(2, 5, 16)`` at ``axis=1``:
        ``(2, 16)`` and ``((2, 16), (2, 1, 16))``.

        :param input_shape: Shape tuple of the input tensor.
        :type input_shape: Tuple[Optional[int], ...]

        :return: The reduced shape, or the pair ``(reduced, norm_factor)``.
        :rtype: Union[Tuple[Optional[int], ...], Tuple[Tuple[Optional[int], ...], Tuple[Optional[int], ...]]]
        """
        reduced_shape = _reduced_shape(input_shape, self.axis)

        if self.component == "focal":
            return reduced_shape
        else:
            # Center model returns (max_norm, norm_factor). norm_factor is the
            # keepdims L2 norm: the reduced axis collapses to size 1 (it is NOT
            # removed), so the shape is input_shape with that axis set to 1.
            norm_factor_list = list(input_shape)
            reduce_axis = self.axis if self.axis != -1 else len(norm_factor_list) - 1
            norm_factor_list[reduce_axis] = 1
            return (reduced_shape, tuple(norm_factor_list))

    def get_config(self) -> Dict[str, Any]:
        """Return the constructor configuration for serialization.

        :return: A dictionary carrying ``component``, ``axis`` and ``epsilon``
            on top of the base ``Layer`` config.
        :rtype: Dict[str, Any]
        """
        config = super().get_config()
        config.update({
            "component": self.component,
            "axis": list(self.axis) if isinstance(self.axis, tuple) else self.axis,
            "epsilon": float(self.epsilon),
        })
        return config

# ---------------------------------------------------------------------
