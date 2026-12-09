"""
``TabFM``, the tabular foundation model of Google Research (``tabfm-1.0.0``), plus
the ``create_tabfm`` factory.

TabFM classifies or regresses the rows of a table in one forward pass, with no
gradient step per dataset. The labelled rows (the first ``train_size`` rows of the
table) and the rows to predict are fed together; the network reads the labelled
rows as in-context examples. It embeds every cell, lets the cells of one feature
column attend to each other over the rows, lets the cells of one row attend to each
other over the columns, collapses each row to a vector and finally lets the rows
attend to the labelled rows.

The stages, in the order ``call`` runs them (``E`` is ``embed_dim``, ``R`` is
``row_num_cls`` and ``icl_dim = E * R``)::

    cell_embedder    [B, T, H]       -> [B, T, H, E]    Fourier features of the grouped
                                                         cells, label added to train rows
    col_embedder     [B, T, H, E]    -> [B, T, H, E]    induced set attention over the rows
    cls_tokens       prepend R learned columns          -> [B, T, R + H, E]
    row_interactor   [B, T, R+H, E]  -> [B, T, R+H, E]  attention over the columns (RoPE)
    col_embedder_2   [B, T, R+H, E]  -> [B, T, R+H, E]  the column stage again, CLS included
    row_interactor_2 [B, T, R+H, E]  -> [B, T, E * R]   attention over the columns, CLS read
    icl              [B, T, E * R]   -> [B, T, icl_dim] label added to train rows, attention
                                                         whose keys are the train rows only
    icl_ln, icl_decoder              -> [B, T, max_classes] or [B, T, 1]

The model takes ONE dict input::

    {"x": [B, T, H] float (NaN allowed), "y": [B, T] float or int,
     "train_size": [B] int, "cat_mask": [B, H] bool, "d": [B] int}

The first ``train_size[b]`` rows of batch element ``b`` are labelled (``y`` is their
class id in ``[0, max_classes)`` for ``task='classification'`` or their target for
``task='regression'``); every other row is a test row and its ``y`` is ignored (use
``-100``; it must be finite). ``d[b]`` is the number of real feature columns, the
columns from ``d[b]`` on are padding and never change another cell's output.
``cat_mask[b, h]`` is ``True`` for a categorical column (an ordinal code in ``x``).
Preprocessing (imputation, ordinal encoding, power transforms, ensembling over
feature shuffles) is NOT part of this model; it expects the table the upstream
sklearn wrapper would hand to the network.

The output is the pre-softmax LOGITS ``[B, T, max_classes]`` (classification, the
unused classes included) or the prediction ``[B, T, 1]`` (regression). With
``include_top=False`` the model returns the normed in-context representation
``[B, T, icl_dim]`` instead and has no decoder. Every sub-layer is created in
``__init__`` under the explicit name that appears in its weight path, and the
weights pair one to one with the tensors of the official PyTorch checkpoints (the
map is ``official_weights.tabfm_weight_map``). ``train_size = 0`` is outside the
contract: the repo's attention helper then returns finite values, where upstream
behaviour is not pinned by its source.

No pretrained weights ship with this package: the weights are published under a
non-commercial licence that forbids distributing a derivative, so a converted file
may not be shared. ``pretrained=True`` raises ``NotImplementedError``; a user who
accepted the licence loads their own download with ``load_tabfm_safetensors``.

References:
    - Google Research, TabFM. (https://github.com/google-research/tabfm)
    - Official PyTorch weights and licence for ``tabfm-1.0.0``.
      (https://huggingface.co/google/tabfm-1.0.0-pytorch)
    - Lee et al., 2019. Set Transformer: A Framework for Attention-based
      Permutation-Invariant Neural Networks. (https://arxiv.org/abs/1810.00825)
    - Su et al., 2021. RoFormer: Enhanced Transformer with Rotary Position
      Embedding. (https://arxiv.org/abs/2104.09864)
"""

import copy
import keras
from typing import Any, Dict, List, Optional, Union

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.initializers.clone import clone_initializer, initializer_spec
from dl_techniques.layers.activations.gelu_tanh import gelu_tanh
from dl_techniques.layers.attention.common import validate_head_divisibility
from dl_techniques.layers.embedding.register_tokens import RegisterTokens
from dl_techniques.layers.ffn.factory import create_ffn_layer
from dl_techniques.layers.norms.factory import create_normalization_layer
from dl_techniques.layers.tabular.tabfm_attention_block import TabFMAttentionBlock
from dl_techniques.layers.tabular.tabfm_cell_embedder import TASKS, TabFMCellEmbedder
from dl_techniques.layers.tabular.tabfm_column_stage import TabFMColumnStage
from dl_techniques.layers.tabular.tabfm_row_stage import TabFMRowStage
from dl_techniques.utils.keras_registration import register_dl_technique
from dl_techniques.utils.model_build import coerce_include_top, materialize_sublayers

# ---------------------------------------------------------------------

#: The five keys of the model's dict input, in the order the stages consume them.
INPUT_KEYS = ("x", "y", "train_size", "cat_mask", "d")

#: Constructor arguments that must be positive integers.
_POSITIVE_INT_ARGUMENTS = (
    "embed_dim", "col_num_blocks", "col_nhead", "col_num_inds", "row_num_blocks",
    "row_nhead", "row_num_cls", "icl_num_blocks", "icl_nhead", "ff_factor",
    "num_freq", "feature_group_size",
)


def _require_positive_int(value: Any, name: str) -> None:
    """Raise ``ValueError`` unless ``value`` is an ``int`` (not a ``bool``) above zero."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer; got {value!r}")


# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.models.tabfm.model")
class TabFM(keras.Model):
    """
    TabFM tabular foundation model, weight-compatible with the official checkpoints.

    Embeds a table of ``T`` rows by ``H`` columns, mixes it over the rows and over
    the columns, and predicts every row from the labelled rows (see the module
    docstring for the stages and the input contract).

    Architecture:

    .. code-block:: text

        {x, y, train_size, cat_mask, d}
                       |
            cell_embedder  -> [B, T, H, E]
                       |
            col_embedder   (induced set attention over the rows, train rows are the keys)
                       |
            cls_tokens     (R learned columns, FIRST)  -> [B, T, R+H, E]
                       |
            row_interactor (attention over the columns, RoPE, padded columns masked)
                       |
            col_embedder_2 (same stage, own weights)
                       |
            row_interactor_2 (CLS columns only) -> reps [B, T, E*R]
                       |
            + y_encoder(y) on train rows -> icl_block_0 .. icl_block_{N-1}
                       |                    (keys: train rows only)
            icl_ln -> icl_decoder -> [B, T, max_classes] | [B, T, 1]

    :param embed_dim: Cell embedding width ``E``.
    :type embed_dim: int
    :param col_num_blocks: Induced blocks per column stage.
    :type col_num_blocks: int
    :param col_nhead: Attention heads of the column stages; ``embed_dim`` must divide by it.
    :type col_nhead: int
    :param col_num_inds: Inducing points per induced block.
    :type col_num_inds: int
    :param row_num_blocks: Attention blocks per row stage.
    :type row_num_blocks: int
    :param row_nhead: Attention heads of the row stages; ``embed_dim // row_nhead`` must be even.
    :type row_nhead: int
    :param row_num_cls: Number of CLS columns ``R``; the in-context width is ``embed_dim * R``.
    :type row_num_cls: int
    :param icl_num_blocks: Attention blocks of the in-context stage.
    :type icl_num_blocks: int
    :param icl_nhead: Attention heads of the in-context stage; ``embed_dim * row_num_cls``
        must divide by it.
    :type icl_nhead: int
    :param ff_factor: Feed-forward width as a multiple of the stage width.
    :type ff_factor: int
    :param num_freq: Fourier frequencies per grouped slot of the cell embedder.
    :type num_freq: int
    :param feature_group_size: Slots per cell (each reads another column).
    :type feature_group_size: int
    :param max_classes: Width of the label table, the one-hot and the classification output.
    :type max_classes: int
    :param row_rope_base: Base of the rotary frequency formula the row stages start from
        (the official checkpoint's own frequencies replace the values on load).
    :type row_rope_base: float
    :param decoder_hidden: Hidden width of the decoder and of the regression label
        encoder; ``None`` means ``2 * embed_dim * row_num_cls`` and is stored resolved.
    :type decoder_hidden: int or None
    :param task: ``'classification'`` or ``'regression'``.
    :type task: str
    :param include_top: ``False`` drops the decoder and returns the normed in-context
        representation ``[B, T, embed_dim * row_num_cls]``.
    :type include_top: bool
    :param norm_epsilon: Epsilon of every RMSNorm (upstream: ``1e-6``).
    :type norm_epsilon: float
    :param kernel_initializer: Initializer of every kernel; each site resolves its own
        independent instance from the stored spec.
    :type kernel_initializer: str or dict or keras.initializers.Initializer
    :param bias_initializer: Initializer of every bias.
    :type bias_initializer: str or dict or keras.initializers.Initializer
    :param name: Model name.
    :type name: str or None
    :param kwargs: Additional ``keras.Model`` arguments.
    :type kwargs: Any

    :ivar cell_embedder: ``TabFMCellEmbedder``.
    :ivar col_embedder: ``TabFMColumnStage`` before the CLS columns.
    :ivar cls_tokens: ``RegisterTokens`` bank of ``row_num_cls`` CLS columns.
    :ivar row_interactor: ``TabFMRowStage`` with the full output.
    :ivar col_embedder_2: ``TabFMColumnStage`` over the CLS and feature columns.
    :ivar row_interactor_2: ``TabFMRowStage`` with the CLS-only output.
    :ivar icl_y_encoder: ``Dense`` on the one-hot label (classification) or the
        ``mlp`` feed-forward on the scalar target (regression).
    :ivar icl_blocks: Flat list of ``TabFMAttentionBlock``.
    :ivar icl_ln: RMSNorm of the in-context representation.
    :ivar icl_decoder: ``mlp`` feed-forward to the output width, ``None`` when
        ``include_top`` is ``False``.

    :raises ValueError: If an integer argument is not a positive integer, ``max_classes``
        is below 2, ``decoder_hidden`` is neither ``None`` nor a positive integer, a head
        count does not divide its width, the row head width is odd, ``row_rope_base`` or
        ``norm_epsilon`` is not positive, or ``task`` is unknown.
    :raises TypeError: If ``include_top`` is not a bool.

    Example::

        model = TabFM.from_variant("tiny", task="classification")
        logits = model({"x": x, "y": y, "train_size": train_size,
                        "cat_mask": cat_mask, "d": d})
    """

    # The two sizes this port ships: ``tiny`` is the size the tests build, ``v1_0_0``
    # is the released checkpoint (1.6 B parameters, never built by a test).
    MODEL_VARIANTS = {
        "tiny": {
            "embed_dim": 8,
            "col_num_blocks": 2, "col_nhead": 2, "col_num_inds": 4,
            "row_num_blocks": 2, "row_nhead": 2, "row_num_cls": 2,
            "icl_num_blocks": 2, "icl_nhead": 2,
            "ff_factor": 4, "num_freq": 4, "feature_group_size": 3, "max_classes": 10,
            "description": "Test-sized TabFM (8-wide, 2 in-context blocks), no released weights",
        },
        "v1_0_0": {
            "embed_dim": 256,
            "col_num_blocks": 3, "col_nhead": 4, "col_num_inds": 256,
            "row_num_blocks": 3, "row_nhead": 8, "row_num_cls": 8,
            "icl_num_blocks": 24, "icl_nhead": 8,
            "ff_factor": 4, "num_freq": 32, "feature_group_size": 3, "max_classes": 10,
            "description": "The released tabfm-1.0.0 size: 256-wide, 24 in-context blocks, "
                           "about 1.6 billion parameters",
        },
    }

    def __init__(
            self,
            embed_dim: int,
            col_num_blocks: int,
            col_nhead: int,
            col_num_inds: int,
            row_num_blocks: int,
            row_nhead: int,
            row_num_cls: int,
            icl_num_blocks: int,
            icl_nhead: int,
            ff_factor: int,
            num_freq: int,
            feature_group_size: int,
            max_classes: int,
            row_rope_base: float = 100000.0,
            decoder_hidden: Optional[int] = None,
            task: str = "classification",
            include_top: bool = True,
            norm_epsilon: float = 1e-6,
            kernel_initializer: Union[str, dict, keras.initializers.Initializer] = "glorot_uniform",
            bias_initializer: Union[str, dict, keras.initializers.Initializer] = "zeros",
            name: Optional[str] = "tabfm",
            **kwargs: Any
    ) -> None:
        super().__init__(name=name, **kwargs)

        arguments = dict(
            embed_dim=embed_dim, col_num_blocks=col_num_blocks, col_nhead=col_nhead,
            col_num_inds=col_num_inds, row_num_blocks=row_num_blocks, row_nhead=row_nhead,
            row_num_cls=row_num_cls, icl_num_blocks=icl_num_blocks, icl_nhead=icl_nhead,
            ff_factor=ff_factor, num_freq=num_freq, feature_group_size=feature_group_size,
        )
        for argument in _POSITIVE_INT_ARGUMENTS:
            _require_positive_int(arguments[argument], argument)
        _require_positive_int(max_classes, "max_classes")
        if max_classes < 2:
            raise ValueError(f"max_classes must be at least 2; got {max_classes!r}")
        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}; got {task!r}")
        if row_rope_base <= 0:
            raise ValueError(f"row_rope_base must be positive; got {row_rope_base!r}")
        if norm_epsilon <= 0:
            raise ValueError(f"norm_epsilon must be positive; got {norm_epsilon!r}")
        self.include_top = coerce_include_top(include_top)

        icl_dim = embed_dim * row_num_cls
        validate_head_divisibility(embed_dim, col_nhead, dim_name="embed_dim", num_heads_name="col_nhead")
        validate_head_divisibility(embed_dim, row_nhead, dim_name="embed_dim", num_heads_name="row_nhead")
        validate_head_divisibility(icl_dim, icl_nhead, dim_name="embed_dim * row_num_cls",
                                   num_heads_name="icl_nhead")
        if (embed_dim // row_nhead) % 2 != 0:
            raise ValueError(
                f"rotary embedding needs an even head width; got embed_dim={embed_dim}, "
                f"row_nhead={row_nhead} (head width {embed_dim // row_nhead})")
        if decoder_hidden is not None:
            _require_positive_int(decoder_hidden, "decoder_hidden")

        self.embed_dim = embed_dim
        self.col_num_blocks = col_num_blocks
        self.col_nhead = col_nhead
        self.col_num_inds = col_num_inds
        self.row_num_blocks = row_num_blocks
        self.row_nhead = row_nhead
        self.row_num_cls = row_num_cls
        self.icl_num_blocks = icl_num_blocks
        self.icl_nhead = icl_nhead
        self.ff_factor = ff_factor
        self.num_freq = num_freq
        self.feature_group_size = feature_group_size
        self.max_classes = max_classes
        self.row_rope_base = row_rope_base
        self.icl_dim = icl_dim
        # DECISION plan-2026-12-09T083124-23afd826/D-018: ``decoder_hidden`` is stored
        # RESOLVED (``None`` -> ``2 * icl_dim``, upstream ``model.py:716``). Do NOT keep
        # the caller's ``None`` and resolve at use: ``get_config`` would then write a
        # ``None`` that every consumer must re-derive, while the resolved width is the
        # number that fixes the head's weight shapes (it is what the checkpoint holds).
        self.decoder_hidden = int(decoder_hidden) if decoder_hidden is not None else icl_dim * 2
        self.task = task
        self.norm_epsilon = norm_epsilon
        # Stored as a spec (a name or a dict), never as an instance: every site resolves
        # its own independent initializer from it, and the spec is JSON-safe.
        self.kernel_initializer = initializer_spec(kernel_initializer)
        self.bias_initializer = initializer_spec(bias_initializer)

        # Every sub-layer is created here, under the name that is its weight path.
        ff_dim = embed_dim * ff_factor
        self.cell_embedder = TabFMCellEmbedder(
            embed_dim, num_freq, feature_group_size, max_classes, task,
            kernel_initializer=self.kernel_initializer, bias_initializer=self.bias_initializer,
            name="cell_embedder")
        self.col_embedder = self._column_stage(ff_dim, "col_embedder")
        self.cls_tokens = RegisterTokens(row_num_cls, embed_dim, name="cls_tokens")
        self.row_interactor = self._row_stage(ff_dim, True, "row_interactor")
        self.col_embedder_2 = self._column_stage(ff_dim, "col_embedder_2")
        self.row_interactor_2 = self._row_stage(ff_dim, False, "row_interactor_2")

        if task == "classification":
            self.icl_y_encoder = keras.layers.Dense(
                icl_dim, use_bias=True,
                kernel_initializer=clone_initializer(self.kernel_initializer),
                bias_initializer=clone_initializer(self.bias_initializer),
                name="icl_y_encoder")
        else:
            self.icl_y_encoder = self._mlp(self.decoder_hidden, icl_dim, "icl_y_encoder")

        # DECISION plan-2026-12-09T083124-23afd826/D-018: a FLAT list of blocks, each
        # named ``icl_block_<i>``. Do NOT group the blocks into a nested list or a
        # sub-model: a list of lists of layers loses its weights on save/load (the
        # nested-list trap in MEMORY.md), and the flat list is what the weight map walks.
        self.icl_blocks: List[TabFMAttentionBlock] = [
            TabFMAttentionBlock(
                icl_dim, icl_nhead, icl_dim * ff_factor,
                norm_epsilon=norm_epsilon,
                kernel_initializer=clone_initializer(self.kernel_initializer),
                bias_initializer=clone_initializer(self.bias_initializer),
                name=f"icl_block_{index}")
            for index in range(icl_num_blocks)
        ]
        self.icl_ln = create_normalization_layer("rms_norm", name="icl_ln", epsilon=norm_epsilon)
        self.icl_decoder = None
        if self.include_top:
            output_dim = max_classes if task == "classification" else 1
            self.icl_decoder = self._mlp(self.decoder_hidden, output_dim, "icl_decoder")

    # -----------------------------------------------------------------
    # construction helpers
    # -----------------------------------------------------------------

    def _column_stage(self, ff_dim: int, name: str) -> TabFMColumnStage:
        """Create one column stage with this model's widths and initializer specs."""
        return TabFMColumnStage(
            self.embed_dim, self.col_num_blocks, self.col_nhead, ff_dim, self.col_num_inds,
            norm_epsilon=self.norm_epsilon,
            kernel_initializer=self.kernel_initializer, bias_initializer=self.bias_initializer,
            name=name)

    def _row_stage(self, ff_dim: int, output_full: bool, name: str) -> TabFMRowStage:
        """Create one row stage with this model's widths and initializer specs."""
        return TabFMRowStage(
            self.embed_dim, self.row_num_blocks, self.row_nhead, ff_dim, self.row_num_cls,
            output_full, rope_base=self.row_rope_base, norm_epsilon=self.norm_epsilon,
            kernel_initializer=self.kernel_initializer, bias_initializer=self.bias_initializer,
            name=name)

    def _mlp(self, hidden_dim: int, output_dim: int, name: str) -> keras.layers.Layer:
        """Create a ``Linear -> tanh GELU -> Linear`` head (``fc1``, ``fc2``) with biases."""
        return create_ffn_layer(
            "mlp", name=name, hidden_dim=hidden_dim, output_dim=output_dim,
            activation=gelu_tanh, use_bias=True,
            kernel_initializer=clone_initializer(self.kernel_initializer),
            bias_initializer=clone_initializer(self.bias_initializer))

    # -----------------------------------------------------------------
    # build and forward
    # -----------------------------------------------------------------

    def build(self, input_shape: Any) -> None:
        """Materialize every sub-layer by tracing ``call`` on symbolic inputs.

        Without this method an explicit ``model.build(shape)`` (and the ``.keras``
        ``build_from_config`` step) would mark the model built while every sub-layer is
        still unbuilt. The trace cannot drift from ``call``.

        :param input_shape: A dict of shapes with the keys :data:`INPUT_KEYS`.
        :type input_shape: dict
        """
        if self.built:
            return
        materialize_sublayers(self, input_shape)
        super().build(input_shape)

    def call(self, inputs: Dict[str, Any], training: Optional[bool] = None) -> keras.KerasTensor:
        """Run the stages on one table (or a batch of tables).

        :param inputs: Dict with ``x [B, T, H]``, ``y [B, T]``, ``train_size [B]``,
            ``cat_mask [B, H]`` and ``d [B]`` (see the module docstring).
        :type inputs: dict
        :param training: Unused (the network has no dropout); accepted for the Keras call API.
        :type training: bool or None
        :raises ValueError: If ``inputs`` is not a dict holding exactly the keys :data:`INPUT_KEYS`.
        :return: Logits ``[B, T, max_classes]`` (classification) or ``[B, T, 1]``
            (regression); ``[B, T, embed_dim * row_num_cls]`` when ``include_top`` is ``False``.
        :rtype: keras.KerasTensor
        """
        if not isinstance(inputs, dict) or set(inputs) != set(INPUT_KEYS):
            got = sorted(inputs) if isinstance(inputs, dict) else type(inputs).__name__
            raise ValueError(
                f"TabFM takes a dict with the keys {list(INPUT_KEYS)}; got {got}")
        x, y, train_size, cat_mask, d = (inputs[key] for key in INPUT_KEYS)

        cells = self.cell_embedder(x, y, train_size, cat_mask, d)
        cells = self.col_embedder(cells, train_size)

        # The CLS columns go FIRST (positions 0..R-1 of the row stage). RegisterTokens
        # reads only the batch size of a rank-3 reference, so the folded cells serve.
        shape = keras.ops.shape(cells)
        batch, rows, cols = shape[0], shape[1], shape[2]
        folded = keras.ops.reshape(cells, (-1, cols, self.embed_dim))
        cls = keras.ops.reshape(
            self.cls_tokens(folded), (batch, rows, self.row_num_cls, self.embed_dim))
        cells = keras.ops.concatenate([keras.ops.cast(cls, cells.dtype), cells], axis=2)

        cells = self.row_interactor(cells, d)
        cells = self.col_embedder_2(cells, train_size)
        reps = self.row_interactor_2(cells, d)
        return self._in_context(reps, y, train_size)

    def _in_context(
            self, reps: keras.KerasTensor, y: keras.KerasTensor, train_size: keras.KerasTensor
    ) -> keras.KerasTensor:
        """In-context stage: add the label to the train rows, attend over the train rows."""
        # Row positions from ``y`` itself rather than ``arange(T)``: ``T`` is ``None`` in
        # the symbolic trace of ``build`` and of a functional graph, and ``arange(None)``
        # fails there.
        positions = keras.ops.cumsum(keras.ops.ones_like(y, dtype="int32"), axis=1) - 1
        is_train = keras.ops.less(
            positions, keras.ops.cast(train_size, "int32")[:, None])  # [B, T]

        # DECISION plan-2026-12-09T083124-23afd826/D-018: the one-hot is the plain
        # ``one_hot`` of the truncated integer id. An id outside ``[0, max_classes)``
        # (-100 on test rows, a stray class) gives an all-zero row, which is exactly the
        # upstream recipe ``where(in range, id, max_classes) -> one_hot(max_classes + 1)
        # [..., :max_classes]`` (measured equal in D-010). Do NOT add that detour, and do
        # NOT clip the id: upstream clips only in the cell embedder, not here. The label
        # is added to TRAIN rows by multiplying with the mask (upstream ``model.py:672``),
        # so a finite test-row label is required but its value never matters.
        if self.task == "classification":
            one_hot = keras.ops.one_hot(
                keras.ops.cast(y, "int32"), self.max_classes, dtype=self.compute_dtype)
            label = self.icl_y_encoder(one_hot)
        else:
            label = self.icl_y_encoder(keras.ops.cast(y, self.compute_dtype)[..., None])
        hidden = reps + label * keras.ops.cast(is_train, label.dtype)[..., None]

        # Keys are the train rows only, for train AND test queries; bidirectional, no RoPE.
        key_keep = is_train[:, None, None, :]
        for block in self.icl_blocks:
            hidden = block(hidden, key_keep=key_keep)
        hidden = self.icl_ln(hidden)
        if self.icl_decoder is None:
            return hidden
        return self.icl_decoder(hidden)

    # -----------------------------------------------------------------
    # variants and serialization
    # -----------------------------------------------------------------

    @classmethod
    def from_variant(
            cls,
            variant: str,
            task: str = "classification",
            pretrained: bool = False,
            **kwargs: Any
    ) -> "TabFM":
        """Create a model from a preset in :attr:`MODEL_VARIANTS`.

        :param variant: ``"tiny"`` or ``"v1_0_0"``.
        :type variant: str
        :param task: ``"classification"`` or ``"regression"``.
        :type task: str
        :param pretrained: Must be ``False``. ``True`` raises ``NotImplementedError``: the
            official weights cannot be distributed with this package.
        :type pretrained: bool
        :param kwargs: Constructor arguments; they override the preset's fields.
        :return: A configured model (unbuilt).
        :rtype: TabFM
        :raises NotImplementedError: If ``pretrained`` is true; nothing is built first.
        :raises ValueError: If ``variant`` is not recognized.
        """
        # DECISION plan-2026-12-09T083124-23afd826/D-018: ``pretrained`` raises BEFORE any
        # model is built and never returns a randomly initialized model. The weights are
        # published under a non-commercial licence that forbids distributing a Derivative,
        # and a converted file is one, so this package ships none. Do NOT add a download,
        # a bundled converted file or a warn-and-continue branch: the user loads their own
        # download into the model this function returns, with ``load_tabfm_safetensors``.
        if pretrained:
            raise NotImplementedError(
                "No TabFM weights ship with dl_techniques: the official weights are "
                "non-commercial and may not be redistributed, a converted file included. "
                "Build the model with pretrained=False and load your own download with "
                "dl_techniques.models.tabular.tabfm.official_weights.load_tabfm_safetensors "
                "(see the README of this package).")
        if variant not in cls.MODEL_VARIANTS:
            raise ValueError(
                f"Unknown variant '{variant}'. Available variants: "
                f"{list(cls.MODEL_VARIANTS.keys())}")
        # Copy the preset, drop the metadata, then ``update(kwargs)``: splatting preset
        # fields next to ``**kwargs`` raises on every override, and skipping the copy
        # would poison the shared MODEL_VARIANTS table.
        config = copy.deepcopy(cls.MODEL_VARIANTS[variant])
        config.pop("description", None)
        config.update(kwargs)
        return cls(task=task, **config)

    def get_config(self) -> Dict[str, Any]:
        """Return every constructor argument for serialization.

        :return: Model configuration; ``decoder_hidden`` is written resolved and the
            initializers as specs.
        :rtype: dict
        """
        config = {
            "embed_dim": self.embed_dim,
            "col_num_blocks": self.col_num_blocks,
            "col_nhead": self.col_nhead,
            "col_num_inds": self.col_num_inds,
            "row_num_blocks": self.row_num_blocks,
            "row_nhead": self.row_nhead,
            "row_num_cls": self.row_num_cls,
            "icl_num_blocks": self.icl_num_blocks,
            "icl_nhead": self.icl_nhead,
            "ff_factor": self.ff_factor,
            "num_freq": self.num_freq,
            "feature_group_size": self.feature_group_size,
            "max_classes": self.max_classes,
            "row_rope_base": self.row_rope_base,
            "decoder_hidden": self.decoder_hidden,
            "task": self.task,
            "include_top": self.include_top,
            "norm_epsilon": self.norm_epsilon,
            "kernel_initializer": self.kernel_initializer,
            "bias_initializer": self.bias_initializer,
        }
        return {**super().get_config(), **config}


# ---------------------------------------------------------------------


def create_tabfm(
        variant: str = "v1_0_0",
        task: str = "classification",
        pretrained: bool = False,
        **kwargs: Any
) -> TabFM:
    """Create a TabFM model from a named variant.

    :param variant: ``"v1_0_0"`` (the released checkpoint size, the default) or ``"tiny"``.
    :type variant: str
    :param task: ``"classification"`` or ``"regression"``.
    :type task: str
    :param pretrained: Must be ``False``. ``True`` raises ``NotImplementedError``: the
        official weights cannot be distributed with this package.
    :type pretrained: bool
    :param kwargs: Passthrough to :meth:`TabFM.from_variant`, e.g. ``include_top``.
    :return: A configured, unbuilt ``TabFM``.
    :rtype: TabFM
    :raises NotImplementedError: If ``pretrained`` is true; nothing is built first.

    Example::

        model = create_tabfm("tiny", task="regression")
    """
    return TabFM.from_variant(variant, task=task, pretrained=pretrained, **kwargs)


# ---------------------------------------------------------------------
