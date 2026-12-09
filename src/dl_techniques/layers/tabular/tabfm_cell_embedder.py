"""``TabFMCellEmbedder`` -- the cell and label embedding of TabFM.

The cell embedder of Google Research's TabFM tabular foundation model
(``google-research/tabfm``, ``tabfm/src/pytorch/model.py``, ``CellEmbedder``,
spec Q9). It turns a table ``x [B, T, H]`` (``T`` rows, ``H`` padded feature
columns) and its labels ``y [B, T]`` into one ``E``-wide vector per cell,
``[B, T, H, E]``::

    x      = nan_to_num(x, nan=-100)                       # NaN cells become -100
    g[i]   = x[b, t, (h + 2**i - 1) % max(d[b], 1)]        # slot i, i < group_size
    f_i    = [sin(g[i] * bank[i]), cos(g[i] * bank[i])]    # Fourier features, float32
    cell   = sum_i  where(cat[i], W_cat f_i + b_cat, W f_i + b)
    cell  += y_embedding(y)            on the train rows (t < train_size) only
    cell   = 0                         on the padded columns (h >= d)

Four details are easy to get wrong and are pinned by tests against an independent
float64 NumPy transcription of the upstream forward:

* The grouping wraps over the ACTIVE column count ``max(d, 1)`` of every batch
  element, not over the padded width ``H``; the per-batch gather is done with ONE flat
  ``keras.ops.take`` over ``[B * H, T]`` rows (the probe of plan step 2 measured it
  bitwise equal to the loop and XLA-safe at a second ``(T, H)``).
* The biased linear is applied to every slot BEFORE the sum over slots, so the
  effective bias is ``group_size`` times the bias variable.
* ``cat_mask`` is grouped with the same wrap, and the categorical branch is chosen per
  SLOT: a slot is categorical iff the feature it gathered is categorical.
* The label embedding is added to the train rows only, to every column of the row, and
  the padded columns are zeroed AFTER that addition.

Weights: two Fourier banks (non-trainable, they are buffers upstream and come from the
checkpoint), the numeric and the categorical ``Dense`` and the label embedder: an
``Embedding`` (classification, ``7`` variables in all) or a ``1 -> 6 -> E`` MLP with the
tanh GELU (regression, ``10`` variables).

Interface contract (``call``):

* ``x``: ``[B, T, H]`` float, NaN allowed. ``y``: ``[B, T]`` float. ``train_size``: ``[B]``
  int, the first ``train_size[b]`` rows are train rows. ``cat_mask``: ``[B, H]`` bool,
  ``True`` for a categorical column. ``d``: ``[B]`` int, the number of active columns
  (``0 <= d <= H``).
* Returns ``[B, T, H, embed_dim]``; every column ``>= d[b]`` is exactly ``0.0``.
* A rank other than 3 for ``x`` raises ``ValueError`` at build. Classification labels are
  truncated to int and clamped into ``[0, max_classes - 1]`` (so ``-100`` is class 0, and
  is only ever used on a train row).

Licence note: the TabFM source code is Apache-2.0, the pretrained weights are published
under a separate non-commercial licence. This module carries no weights.

References:
    - Google Research, TabFM. https://github.com/google-research/tabfm
      (``tabfm/src/pytorch/model.py``, ``CellEmbedder``).
"""

import keras
from typing import Any, Dict, List, Optional, Tuple, Union

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.initializers.clone import clone_initializer
from dl_techniques.layers.activations.gelu_tanh import gelu_tanh
from dl_techniques.layers.ffn.factory import create_ffn_layer
from dl_techniques.utils.dtype_policy import statistics_dtype
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------

#: The value a NaN cell is replaced by before the embedding (``model.py:733``).
NAN_SENTINEL = -100.0
#: Hidden width of the regression label embedder ``1 -> 6 -> embed_dim`` (``model.py:369``).
REGRESSION_LABEL_HIDDEN = 6
#: The two tasks, as the model names them.
TASKS = ("classification", "regression")


def _require_positive_int(value: Any, name: str) -> None:
    """Raise ``ValueError`` unless ``value`` is an ``int`` (not a ``bool``) above zero."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer; got {value!r}")


@register_dl_technique("dl_techniques.layers.tabular.tabfm_cell_embedder")
class TabFMCellEmbedder(keras.layers.Layer):
    """
    Fourier cell embedding with feature grouping and a train-row label embedding.

    See the module docstring for the formulas and the four details the tests pin.

    Architecture:

    .. code-block:: text

        x [B,T,H] --nan_to_num(-100)--> flat take, offsets 2**i-1 --> g [B,T,H,G]
        g * bank_num / bank_cat  --> [sin, cos] --> in_linear / in_linear_cat
                                                       (per slot, bias per slot)
        where(grouped cat_mask, cat, num) --sum over G--> cell [B,T,H,E]
        cell + y_embedding(y)   (train rows t < train_size only)
        cell * (h < d)          (padded columns zeroed) --> [B,T,H,E]

    :param embed_dim: Width ``E`` of the embedding.
    :type embed_dim: int
    :param num_freq: Number of Fourier frequencies ``F`` per slot (upstream: 32); each
        slot contributes ``2 * F`` features.
    :type num_freq: int
    :param group_size: Number of grouped slots ``G`` per cell (upstream: 3), reading the
        features at offsets ``0, 1, 3, ..., 2**(G - 1) - 1``.
    :type group_size: int
    :param max_classes: Number of label classes of the classification embedding table
        (upstream: 10). Validated for both tasks, used by classification only.
    :type max_classes: int
    :param task: ``"classification"`` (label ``Embedding``) or ``"regression"`` (a
        ``1 -> 6 -> embed_dim`` MLP with the tanh GELU).
    :type task: str
    :param kernel_initializer: Initializer of every kernel and of the label table; each
        site receives its own clone.
    :type kernel_initializer: str or keras.initializers.Initializer
    :param bias_initializer: Initializer of every bias.
    :type bias_initializer: str or keras.initializers.Initializer
    :param kwargs: Additional ``keras.layers.Layer`` arguments.
    :type kwargs: Any

    :ivar fourier_frequencies: Non-trainable numeric bank ``(group_size, num_freq)``,
        created in ``build``; initialised ``N(0, 1)`` and overwritten by the checkpoint.
    :vartype fourier_frequencies: keras.Variable
    :ivar fourier_frequencies_cat: Non-trainable categorical bank, same shape and role.
    :vartype fourier_frequencies_cat: keras.Variable
    :ivar in_linear: Numeric ``Dense(embed_dim)`` over the ``2 * num_freq`` features of a slot.
    :ivar in_linear_cat: Categorical ``Dense(embed_dim)``, same input width.
    :ivar y_embedder_lookup: ``keras.layers.Embedding`` (classification) or the ``mlp``
        FFN layer (regression; ``fc1`` and ``fc2``).

    :raises ValueError: At construction, if ``task`` is not ``"classification"`` or
        ``"regression"``, if ``embed_dim``, ``num_freq`` or ``group_size`` is not a positive
        integer, or if ``max_classes`` is not an integer of at least 2. At build, if ``x``
        is not rank 3.
    """

    def __init__(
            self,
            embed_dim: int,
            num_freq: int,
            group_size: int,
            max_classes: int,
            task: str,
            kernel_initializer: Union[str, keras.initializers.Initializer] = 'glorot_uniform',
            bias_initializer: Union[str, keras.initializers.Initializer] = 'zeros',
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)

        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}; got {task!r}")
        _require_positive_int(embed_dim, "embed_dim")
        _require_positive_int(num_freq, "num_freq")
        _require_positive_int(group_size, "group_size")
        _require_positive_int(max_classes, "max_classes")
        if max_classes < 2:
            raise ValueError(f"max_classes must be at least 2; got {max_classes!r}")

        self.embed_dim = embed_dim
        self.num_freq = num_freq
        self.group_size = group_size
        self.max_classes = max_classes
        self.task = task
        self.kernel_initializer = keras.initializers.get(kernel_initializer)
        self.bias_initializer = keras.initializers.get(bias_initializer)

        # Sub-layers are created here with explicit names (the names are weight paths);
        # every site gets its own clone of the initializers (one shared instance would
        # replay one draw).
        self.in_linear = self._dense('in_linear')
        self.in_linear_cat = self._dense('in_linear_cat')
        if task == "classification":
            self.y_embedder_lookup = keras.layers.Embedding(
                max_classes, embed_dim,
                embeddings_initializer=clone_initializer(self.kernel_initializer),
                name='y_embedder_lookup')
        else:
            self.y_embedder_lookup = create_ffn_layer(
                'mlp', name='y_embedder_lookup', hidden_dim=REGRESSION_LABEL_HIDDEN,
                output_dim=embed_dim, activation=gelu_tanh, use_bias=True,
                kernel_initializer=clone_initializer(self.kernel_initializer),
                bias_initializer=clone_initializer(self.bias_initializer))

        self.fourier_frequencies = None  # created in build()
        self.fourier_frequencies_cat = None  # created in build()

    def _dense(self, name: str) -> keras.layers.Dense:
        """Create one biased ``Dense(embed_dim)`` with its own clone of both initializers."""
        return keras.layers.Dense(
            self.embed_dim,
            use_bias=True,
            kernel_initializer=clone_initializer(self.kernel_initializer),
            bias_initializer=clone_initializer(self.bias_initializer),
            name=name,
        )

    def build(self, input_shape: Tuple[Optional[int], ...]) -> None:
        """Create the two Fourier banks and build every sub-layer.

        :param input_shape: Shape of ``x``, ``(B, T, H)``.
        :type input_shape: tuple of (int or None)
        :raises ValueError: If ``x`` is not rank 3.
        """
        if self.built:
            return
        input_shape = tuple(input_shape)
        if len(input_shape) != 3:
            raise ValueError(
                f"TabFMCellEmbedder expects rank-3 x (B, T, H); got shape {input_shape}")

        # The banks are buffers upstream (non-trainable, read from the checkpoint). They
        # are filled by an INITIALIZER, never ``add_weight('zeros')`` followed by
        # ``.assign``: a symbolic build runs in a StatelessScope that discards the assign.
        # Two separate seedless instances, so the two banks are different draws.
        for name in ('fourier_frequencies', 'fourier_frequencies_cat'):
            setattr(self, name, self.add_weight(
                name=name,
                shape=(self.group_size, self.num_freq),
                initializer=keras.initializers.RandomNormal(mean=0.0, stddev=1.0),
                trainable=False,
            ))

        feature_shape = (None, None, None, self.group_size, 2 * self.num_freq)
        self.in_linear.build(feature_shape)
        self.in_linear_cat.build(feature_shape)
        if self.task == "classification":
            self.y_embedder_lookup.build((None, None))
        else:
            self.y_embedder_lookup.build((None, None, 1))
        super().build(input_shape)

    # -----------------------------------------------------------------
    # grouping
    # -----------------------------------------------------------------

    def _slot_rows(self, d: keras.KerasTensor, batch: Any, width: Any) -> List[keras.KerasTensor]:
        """Flat row index ``[B * H]`` into a ``[B * H, ...]`` table, one per slot.

        ``index[b * H + h] = b * H + (h + 2**i - 1) % max(d[b], 1)`` for slot ``i``.
        """
        safe_d = keras.ops.maximum(keras.ops.cast(d, 'int32'), 1)[:, None]
        columns = keras.ops.arange(width, dtype='int32')[None, :]
        base = keras.ops.arange(batch, dtype='int32')[:, None] * width
        return [
            keras.ops.reshape(keras.ops.mod(columns + (2 ** slot - 1), safe_d) + base, (-1,))
            for slot in range(self.group_size)
        ]

    # -----------------------------------------------------------------
    # forward
    # -----------------------------------------------------------------

    def call(
            self,
            x: keras.KerasTensor,
            y: keras.KerasTensor,
            train_size: keras.KerasTensor,
            cat_mask: keras.KerasTensor,
            d: keras.KerasTensor,
            training: Optional[bool] = None,
    ) -> keras.KerasTensor:
        """Embed the cells and add the label embedding of the train rows.

        :param x: ``(B, T, H)`` cells, NaN allowed.
        :type x: keras.KerasTensor
        :param y: ``(B, T)`` labels (any value on the test rows).
        :type y: keras.KerasTensor
        :param train_size: ``(B,)`` integer number of train rows per batch element.
        :type train_size: keras.KerasTensor
        :param cat_mask: ``(B, H)`` boolean, ``True`` for a categorical column.
        :type cat_mask: keras.KerasTensor
        :param d: ``(B,)`` integer number of active feature columns per batch element.
        :type d: keras.KerasTensor
        :param training: Unused (no dropout); accepted for the Keras call API.
        :type training: bool or None
        :return: ``(B, T, H, embed_dim)``, columns ``>= d`` exactly zero.
        :rtype: keras.KerasTensor
        """
        x = keras.ops.nan_to_num(x, nan=NAN_SENTINEL)
        shape = keras.ops.shape(x)
        batch, rows, width = shape[0], shape[1], shape[2]
        d = keras.ops.cast(d, 'int32')
        slot_rows = self._slot_rows(d, batch, width)

        # DECISION plan-2026-12-09T083124-23afd826/D-017: the per-batch grouping is ONE
        # flat ``keras.ops.take`` over ``[B * H, T]`` rows, each batch element wrapping
        # over its own ``max(d, 1)``. Do NOT use a per-element gather along an axis
        # (the repo bans it: it breaks XLA on GPU at a second shape) or a modulo by the
        # padded width ``H``: the wrap must be over the ACTIVE count, or a padded column
        # leaks into an active cell.
        flat_x = keras.ops.reshape(keras.ops.transpose(x, (0, 2, 1)), (-1, rows))  # [B*H, T]
        grouped = keras.ops.stack([
            keras.ops.transpose(
                keras.ops.reshape(keras.ops.take(flat_x, flat, axis=0), (-1, width, rows)),
                (0, 2, 1))
            for flat in slot_rows
        ], axis=-1)  # [B, T, H, G]
        flat_cat = keras.ops.reshape(keras.ops.cast(cat_mask, 'int32'), (-1,))  # [B*H]
        grouped_cat = keras.ops.cast(keras.ops.stack([
            keras.ops.reshape(keras.ops.take(flat_cat, flat, axis=0), (-1, width))
            for flat in slot_rows
        ], axis=-1), 'bool')  # [B, H, G]

        # Fourier features in float32 (the statistics dtype), cast back for the Dense.
        stat = statistics_dtype(x.dtype)
        angles_base = keras.ops.cast(grouped, stat)[..., None]  # [B, T, H, G, 1]

        def features(bank: keras.Variable) -> keras.KerasTensor:
            angles = angles_base * keras.ops.cast(bank, stat)  # [B, T, H, G, F]
            both = keras.ops.concatenate([keras.ops.sin(angles), keras.ops.cos(angles)], axis=-1)
            return keras.ops.cast(both, self.compute_dtype)

        numeric = self.in_linear(features(self.fourier_frequencies))  # [B, T, H, G, E]
        categorical = self.in_linear_cat(features(self.fourier_frequencies_cat))

        # DECISION plan-2026-12-09T083124-23afd826/D-017: the biased Dense runs on every
        # slot BEFORE the sum over slots, so its bias is counted ``group_size`` times
        # (3x at upstream width, model.py:397-401). Do NOT sum the features first and add
        # the bias once: that is a different function and every loaded checkpoint would
        # be off by (G - 1) * bias. The categorical branch is picked per SLOT from the
        # grouped cat_mask, never per column.
        cell = keras.ops.sum(
            keras.ops.where(grouped_cat[:, None, :, :, None], categorical, numeric), axis=-2)

        if self.task == "classification":
            ids = keras.ops.clip(keras.ops.cast(y, 'int32'), 0, self.max_classes - 1)
            label = self.y_embedder_lookup(ids)  # [B, T, E]
        else:
            label = self.y_embedder_lookup(keras.ops.cast(y, self.compute_dtype)[..., None])

        is_train = keras.ops.less(
            keras.ops.arange(rows, dtype='int32')[None, :],
            keras.ops.cast(train_size, 'int32')[:, None],
        )[:, :, None, None]
        cell = keras.ops.where(is_train, cell + label[:, :, None, :], cell)

        active = keras.ops.less(
            keras.ops.arange(width, dtype='int32')[None, :], d[:, None])[:, None, :, None]
        return keras.ops.where(active, cell, keras.ops.zeros_like(cell))

    def compute_output_shape(self, input_shape: Tuple[Optional[int], ...]) -> Tuple[Optional[int], ...]:
        """``(B, T, H)`` becomes ``(B, T, H, embed_dim)``.

        :param input_shape: Shape of ``x``.
        :type input_shape: tuple of (int or None)
        :return: The output shape.
        :rtype: tuple of (int or None)
        """
        return tuple(input_shape) + (self.embed_dim,)

    def get_config(self) -> Dict[str, Any]:
        """Return every constructor argument for serialization.

        :return: Layer configuration.
        :rtype: dict
        """
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_freq": self.num_freq,
            "group_size": self.group_size,
            "max_classes": self.max_classes,
            "task": self.task,
            "kernel_initializer": keras.initializers.serialize(self.kernel_initializer),
            "bias_initializer": keras.initializers.serialize(self.bias_initializer),
        })
        return config

# ---------------------------------------------------------------------
