"""Scalable-Softmax counts the kept keys of a row, not the padded key length.

``ScalableSoftmax`` multiplies the logits by ``s * log(n)``. Called without a
``logit_mask`` it reads ``n`` from the size of the key axis, so inside an
attention layer a padded batch changed the output of the rows that carry no
padding at all: the same sequence gave a different answer alone and next to a
longer one, and every causal row used ``n = K`` where it has ``i + 1`` keys.

Each covered layer now hands ``ssmax_logit_mask`` (``attention/common.py``) the
``keep`` it gave ``apply_attention_mask``, and the helper returns the RESCUED
keep (a row that keeps nothing keeps everything) for the SSMax strategy and
``None`` for any other. The claim, measured here layer by layer:

* the kept rows of a padded sequence in a batch equal the same sequence run
  alone, for a key-padding keep mask and for a causal keep mask combined with it;
* a layer using ``probability_type="softmax"`` already satisfied that before this
  change, so the softmax arm is the control that the comparison reads the right
  rows (a layer where it fails is not testable by this method).

Not covered, each with the reason measured when the step ran:

* ``area``: ``AreaAttention`` splits the key axis into areas of equal length, so
  the padded length changes the grouping, not only ``n`` (the softmax arm already
  differs between the alone run and the padded run).
* ``rpc``: the robust principal component decomposition runs over the whole
  ``(L, L)`` score matrix including the masked block, so the padded length changes
  the low-rank part (the softmax arm differs).
* ``non_local`` (additive mask, no keep tensor), ``anchor``, ``shared_weights_cross``
  and ``mobile_mqa`` (no mask is read), the second ``rpc`` call, and the routing
  and aggregation sites of ``capsule_routing`` (no mask applied there).

The module name is the claim: it spans many attention layers and belongs to none
of their files.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple

import keras
import numpy as np
import pytest

from dl_techniques.layers.attention.area_attention import AreaAttention
from dl_techniques.layers.attention.capsule_routing_attention import (
    CapsuleRoutingSelfAttention,
)
from dl_techniques.layers.attention.differential_attention import (
    DifferentialMultiHeadAttention,
)
from dl_techniques.layers.attention.gated_attention import GatedAttention
from dl_techniques.layers.attention.group_query_attention import GroupedQueryAttention
from dl_techniques.layers.attention.grouped_differential_attention import (
    GroupedDifferentialAttention,
)
from dl_techniques.layers.attention.hopfield_attention import HopfieldAttention
from dl_techniques.layers.attention.lighthouse_attention import LighthouseAttention
from dl_techniques.layers.attention.multi_head_attention import MultiHeadAttention
from dl_techniques.layers.attention.multi_head_cross_attention import (
    MultiHeadCrossAttention,
)
from dl_techniques.layers.attention.multi_head_latent_attention import (
    MultiHeadLatentAttention,
)
from dl_techniques.layers.attention.perceiver_attention import PerceiverAttention
from dl_techniques.layers.attention.single_window_attention import (
    SingleWindowAttention,
)
from dl_techniques.layers.attention.window_attention import WindowAttention

# ---------------------------------------------------------------------

DIM = 32
HEADS = 4
SHORT = 6   # the sequence that is run alone, and the kept part of the padded one
LONG = 10   # the padded length
LATENTS = 3  # queries of the perceiver subject

SSMAX = "scalable_softmax"
SOFTMAX = "softmax"

# float32 reassociation between a (1, 6) and a (2, 10) matmul is far below this;
# the SSMax arm at the parent differs by about 1e-1.
ATOL = 1e-5

# ---------------------------------------------------------------------


class Subject:
    """One covered layer: how to build it and how to drive it with a mask.

    :param name: Test id.
    :param build: ``probability_type -> layer``.
    :param run: ``(layer, x, mask) -> output``; ``mask`` is ``None`` or the
        subject's own mask for the requested kind.
    :param padding_mask: ``(B, L) keep -> mask`` in the rank this layer reads as
        a key-padding mask.
    :param causal_mask: ``(B, L, L) keep -> mask`` or ``None`` when the layer has no
        per-query mask.
    :param rows: ``(output, n) -> rows`` that are compared; the first ``n`` token
        rows unless the output rows are not tokens.
    """

    def __init__(
            self,
            name: str,
            build: Callable[[str], keras.layers.Layer],
            run: Callable[[keras.layers.Layer, np.ndarray, Optional[np.ndarray]], Any],
            padding_mask: Callable[[np.ndarray], np.ndarray] = lambda keep: keep,
            causal_mask: Optional[Callable[[np.ndarray], np.ndarray]] = lambda keep3: keep3,
            rows: Callable[[np.ndarray, int], np.ndarray] = lambda out, n: out[:, :n],
    ) -> None:
        self.name = name
        self.build = build
        self.run = run
        self.padding_mask = padding_mask
        self.causal_mask = causal_mask
        self.rows = rows

    def __repr__(self) -> str:
        return self.name


def _self_attention(layer: keras.layers.Layer, x: np.ndarray, mask: Any) -> Any:
    return layer(x, attention_mask=mask)


def _latents(batch: int) -> np.ndarray:
    rng = np.random.RandomState(7)
    return np.tile(rng.normal(size=(1, LATENTS, DIM)).astype("float32"), (batch, 1, 1))


def _perceiver(layer: keras.layers.Layer, x: np.ndarray, mask: Any) -> Any:
    return layer(_latents(x.shape[0]), x, attention_mask=mask)


def _pad_rows_as_a_matrix(keep: np.ndarray) -> np.ndarray:
    """``(B, L)`` key padding spelled as the ``(B, L, L)`` mask a layer reads."""
    return np.repeat(keep[:, None, :], keep.shape[1], axis=1)


SUBJECTS: List[Subject] = [
    Subject(
        "multi_head_cross",
        lambda pt: MultiHeadCrossAttention(dim=DIM, num_heads=HEADS, probability_type=pt),
        _self_attention,
    ),
    Subject(
        "multi_head",
        lambda pt: MultiHeadAttention(dim=DIM, num_heads=HEADS, probability_type=pt),
        _self_attention,
    ),
    Subject(
        "perceiver",
        lambda pt: PerceiverAttention(dim=DIM, num_heads=HEADS, probability_type=pt),
        _perceiver,
        causal_mask=None,
        rows=lambda out, n: out,
    ),
    Subject(
        "differential",
        lambda pt: DifferentialMultiHeadAttention(
            dim=DIM, num_heads=HEADS, head_dim=DIM // HEADS, probability_type=pt
        ),
        _self_attention,
    ),
    Subject(
        "grouped_differential",
        lambda pt: GroupedDifferentialAttention(
            dim=DIM, num_heads=HEADS, head_dim=DIM // HEADS, group_ratio=1,
            probability_type=pt,
        ),
        _self_attention,
    ),
    Subject(
        "group_query",
        lambda pt: GroupedQueryAttention(
            dim=DIM, num_heads=HEADS, num_kv_heads=2, max_seq_len=64, probability_type=pt
        ),
        _self_attention,
    ),
    Subject(
        "multi_head_latent",
        lambda pt: MultiHeadLatentAttention(
            dim=DIM, num_heads=HEADS, kv_latent_dim=8, qk_nope_head_dim=8,
            qk_rope_head_dim=8, v_head_dim=8, max_seq_len=64, probability_type=pt,
        ),
        _self_attention,
    ),
    Subject(
        "gated",
        lambda pt: GatedAttention(
            dim=DIM, num_heads=HEADS, max_seq_len=64, probability_type=pt
        ),
        _self_attention,
    ),
    Subject(
        "hopfield",
        lambda pt: HopfieldAttention(
            num_heads=HEADS, key_dim=DIM // HEADS, update_steps_max=1,
            probability_type=pt,
        ),
        _self_attention,
        # HopfieldAttention expands only a rank-3 mask to the head axis, so a
        # key-padding mask is spelled as the (B, L, L) matrix.
        padding_mask=_pad_rows_as_a_matrix,
    ),
    Subject(
        "single_window",
        lambda pt: SingleWindowAttention(
            dim=DIM, window_size=4, num_heads=HEADS, use_relative_position_bias=False,
            probability_type=pt,
        ),
        lambda layer, x, mask: layer(x, attention_mask=mask, pad_to_window=False),
    ),
    Subject(
        "window_band",
        lambda pt: WindowAttention(
            dim=DIM, window_size=2, num_heads=HEADS, partition_mode="band",
            use_relative_position_bias=False, probability_type=pt,
        ),
        _self_attention,
    ),
    Subject(
        # The first site only: vertical and horizontal routing add terms computed
        # over every token, hidden padding included, so with either on the softmax
        # arm already differs by 2e-2 to 2e-1 and the comparison would not read n.
        "capsule_routing",
        lambda pt: CapsuleRoutingSelfAttention(
            num_heads=HEADS, key_dim=DIM // HEADS, value_dim=DIM // HEADS,
            use_vertical_routing=False, use_horizontal_routing=False,
            probability_type=pt,
        ),
        _self_attention,
    ),
    Subject(
        # The attention core of the layer. The full layer puts qk_conv, v_conv and
        # pe_conv (ConvBlocks over the spatial map) around it, so a position reads
        # its hidden neighbours and the softmax arm differs by 1.4 for the whole
        # layer; the core is where `keep` meets the probability layer.
        "area_core",
        lambda pt: _built_area(pt),
        lambda layer, x, keep: layer._compute_attention(
            x[:, None], x[:, None], x[:, None], keep=keep
        ),
        padding_mask=lambda keep: keep[:, None, None, None, :],
        causal_mask=None,
        rows=lambda out, n: out[:, 0, :n],
    ),
]


def _built_area(probability_type: str) -> AreaAttention:
    layer = AreaAttention(
        dim=DIM, num_heads=HEADS, area=1, probability_type=probability_type
    )
    layer.build((None, 1, LONG, DIM))
    return layer

KINDS = ("padding", "causal")


def _numeric(output: Any) -> np.ndarray:
    return np.asarray(keras.ops.convert_to_numpy(output), dtype="float64")


def _alone_and_padded(
        subject: Subject, probability_type: str, kind: str
) -> Tuple[np.ndarray, np.ndarray]:
    """The same sequence run alone and as the padded row of a batch of two.

    The batch holds a fully kept sequence of length ``LONG`` and the sequence of
    length ``SHORT`` followed by ``LONG - SHORT`` positions of other content hidden
    by the keep mask. One layer instance serves both runs, so the weights are the
    same, and its outputs are cut to the rows of the short sequence.
    """
    keras.utils.set_random_seed(0)
    rng = np.random.RandomState(1)
    layer = subject.build(probability_type)

    short = rng.normal(size=(1, SHORT, DIM)).astype("float32")
    other = rng.normal(size=(1, LONG, DIM)).astype("float32")
    hidden = rng.normal(size=(1, LONG - SHORT, DIM)).astype("float32")
    batch = np.concatenate([other, np.concatenate([short, hidden], axis=1)], axis=0)

    keep = np.ones((2, LONG), dtype="float32")
    keep[1, SHORT:] = 0.0
    keep_short = np.ones((1, SHORT), dtype="float32")

    if kind == "padding":
        mask_batch = subject.padding_mask(keep)
        mask_alone = None
    else:
        def causal(k: np.ndarray) -> np.ndarray:
            length = k.shape[1]
            lower = np.tril(np.ones((length, length), dtype="float32"))
            return lower[None, :, :] * k[:, None, :]

        mask_batch = subject.causal_mask(causal(keep))
        mask_alone = subject.causal_mask(causal(keep_short))

    alone = _numeric(subject.run(layer, short, mask_alone))
    padded = _numeric(subject.run(layer, batch, mask_batch))
    return subject.rows(alone, SHORT)[0], subject.rows(padded, SHORT)[1]


def _cases() -> List[Any]:
    params = []
    for subject in SUBJECTS:
        for kind in KINDS:
            if kind == "causal" and subject.causal_mask is None:
                continue
            params.append(pytest.param(subject, kind, id=f"{subject.name}-{kind}"))
    return params


# ---------------------------------------------------------------------


class TestTheKeptRowsDoNotDependOnThePaddedLength:

    @pytest.mark.parametrize("subject,kind", _cases())
    def test_the_softmax_control_arm_reads_the_right_rows(
            self, subject: Subject, kind: str
    ) -> None:
        """With softmax the padded row equals the sequence alone, before and after."""
        alone, padded = _alone_and_padded(subject, SOFTMAX, kind)
        assert alone.shape == padded.shape
        np.testing.assert_allclose(padded, alone, rtol=0, atol=ATOL)

    @pytest.mark.parametrize("subject,kind", _cases())
    def test_ssmax_counts_the_kept_keys_and_not_the_padded_length(
            self, subject: Subject, kind: str
    ) -> None:
        """With SSMax the padded row equals the sequence alone (RED at the parent)."""
        alone, padded = _alone_and_padded(subject, SSMAX, kind)
        np.testing.assert_allclose(padded, alone, rtol=0, atol=ATOL)

    @pytest.mark.parametrize("subject", [s for s in SUBJECTS if s.name != "perceiver"],
                             ids=lambda s: s.name)
    def test_ssmax_still_differs_from_softmax(self, subject: Subject) -> None:
        """The SSMax arm is not vacuous: its output is not the softmax output."""
        _, ssmax = _alone_and_padded(subject, SSMAX, "padding")
        _, softmax = _alone_and_padded(subject, SOFTMAX, "padding")
        assert np.max(np.abs(ssmax - softmax)) > 1e-4


# ---------------------------------------------------------------------


class TestAFullyMaskedRowKeepsEveryKey:
    """A mask that keeps nothing is rescued to keep everything, and ``n`` follows.

    ``apply_attention_mask`` biases nothing for such a row, so its softmax spreads
    over every key. Handing the ORIGINAL keep to the probability layer would give the
    row ``n = 0``, clamped to ``min_length``; the rescued keep gives it ``n = K``, so
    the row must equal the unmasked run. This holds before the change too (both used
    ``n = K``); it fails if a site passes the raw keep instead of the rescued one.
    """

    # window_band has no run to compare against: its "no mask" run still keeps the
    # band, while an all-zero key mask is rescued to FULL attention (the keep it is
    # intersected with is empty), so the two runs differ for a reason that is not n.
    @pytest.mark.parametrize(
        "subject",
        [s for s in SUBJECTS if s.name not in ("perceiver", "window_band")],
        ids=lambda s: s.name,
    )
    def test_an_all_zero_keep_equals_no_mask(self, subject: Subject) -> None:
        keras.utils.set_random_seed(0)
        rng = np.random.RandomState(2)
        layer = subject.build(SSMAX)
        x = rng.normal(size=(2, LONG, DIM)).astype("float32")
        dead = subject.padding_mask(np.zeros((2, LONG), dtype="float32"))
        masked = _numeric(subject.run(layer, x, dead))
        unmasked = _numeric(subject.run(layer, x, None))
        np.testing.assert_allclose(masked, unmasked, rtol=0, atol=ATOL)

    def test_an_all_zero_keep_equals_no_mask_for_the_perceiver(self) -> None:
        subject = next(s for s in SUBJECTS if s.name == "perceiver")
        keras.utils.set_random_seed(0)
        layer = subject.build(SSMAX)
        x = np.random.RandomState(2).normal(size=(2, LONG, DIM)).astype("float32")
        masked = _numeric(subject.run(layer, x, np.zeros((2, LONG), dtype="float32")))
        unmasked = _numeric(subject.run(layer, x, None))
        np.testing.assert_allclose(masked, unmasked, rtol=0, atol=ATOL)


# ---------------------------------------------------------------------


class TestLighthouseCausalRowsUseTheirOwnPrefix:
    """``lighthouse`` has no padding mask; its local causal keep gives row ``i`` n = i + 1.

    ``full_attention=True`` runs plain causal attention through ``_causal_sdpa``, the
    function the pyramid path shares. Appending future tokens must not change an
    earlier row, which under SSMax holds only if ``n`` is ``i + 1`` and not ``N``.
    """

    @staticmethod
    def _prefix_and_full(probability_type: str) -> Tuple[np.ndarray, np.ndarray]:
        keras.utils.set_random_seed(0)
        rng = np.random.RandomState(3)
        prefix_len, full_len = 8, 16

        def make() -> LighthouseAttention:
            return LighthouseAttention(
                dim=DIM, num_heads=HEADS, num_levels=2, pooling_factor=2, top_k=4,
                full_attention=True, probability_type=probability_type,
            )

        full_layer = make()
        x = rng.normal(size=(1, full_len, DIM)).astype("float32")
        full = _numeric(full_layer(x))
        prefix_layer = make()
        prefix_layer.build((None, prefix_len, DIM))
        prefix_layer.set_weights(full_layer.get_weights())
        prefix = _numeric(prefix_layer(x[:, :prefix_len]))
        return prefix[0], full[0, :prefix_len]

    def test_the_softmax_control_arm(self) -> None:
        prefix, full = self._prefix_and_full(SOFTMAX)
        np.testing.assert_allclose(full, prefix, rtol=0, atol=ATOL)

    def test_ssmax_row_i_does_not_see_the_length_of_the_sequence(self) -> None:
        prefix, full = self._prefix_and_full(SSMAX)
        np.testing.assert_allclose(full, prefix, rtol=0, atol=ATOL)
