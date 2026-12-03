"""Deep supervision must actually supervise something the main head does not.

Guard for the plan-2026-08-17T183311-79c63e38 step-7 defect. `ResNet` built its
supervision heads over ``range(1, len(blocks_per_stage))``, while ``call``
appends one entry to ``stage_features`` per stage — so the head at
``stage_idx == len - 1`` read the **exact tensor** ``self.gap`` /
``self.classifier`` consume for ``final_output``. That head was a second,
redundant classifier on the main objective, and stage 0 — the only stage for
which deep supervision shortens the backpropagation path at all — was never
supervised.

The property under test is a GRADIENT property, not a shape or count one: an
auxiliary head that reads the post-final-stage tensor has a nonzero gradient with
respect to the last stage's weights. A head reading an earlier stage has exactly
zero. `tests/test_models/test_resnet/` contained no occurrence of
``deep_supervision`` before this file.
"""

import keras
import numpy as np
import pytest
import tensorflow as tf

from dl_techniques.models.vision.resnet.model import ResNet
from dl_techniques.optimization.deep_supervision import schedule_builder
from tests.numerics import reassociation_atol


BLOCKS = [1, 1, 1, 1]
# 64 at stage 0 is the shipped width of every ResNet variant. It is NOT a dodge
# any more: this comment used to say a narrower stage 0 under
# ``block_type="basic"`` was a pre-existing defect "dodged here, not fixed", and
# that reading is stale. D-041 (plan-2026-08-19T163559-499b6f0e) made the stem
# width follow ``filters_per_stage[0]``, and the full 2x5x2 grid -- widths
# [8, 16, 32, 64, 128] x deep supervision on/off x both ``stem_type`` values --
# was re-measured OK in all 20 cells. The deep-supervised half of that grid is
# pinned by ``test_basic_blocks_with_deep_supervision.py`` and the base case by
# ``test_basic_blocks_work_at_any_stage0_width.py``. 64 stays here only because
# this file is about the GRADIENT property below, not about widths.
FILTERS = [64, 128, 256, 512]
INPUT_SHAPE = (32, 32, 3)
NUM_CLASSES = 5


def _model(**kwargs) -> ResNet:
    """A ResNet that has already been called once.

    The blocks are subclassed layers built lazily inside ``call``, so
    ``block.trainable_weights`` is EMPTY until a forward pass has happened --
    collecting weights from a fresh instance makes every gradient probe below
    vacuously pass (measured: the anti-vacuity assertion fired first).
    """
    model = ResNet(
        num_classes=NUM_CLASSES,
        blocks_per_stage=list(BLOCKS),
        filters_per_stage=list(FILTERS),
        block_type="basic",
        enable_deep_supervision=True,
        input_shape=INPUT_SHAPE,
        **kwargs,
    )
    model(tf.zeros((1,) + INPUT_SHAPE), training=False)
    return model


def _last_stage_weights(model: ResNet):
    """Every trainable weight belonging to the final stage's blocks."""
    weights = []
    for block in model.stages[-1]:
        weights.extend(block.trainable_weights)
    assert weights, "final stage has no trainable weights; the probe is vacuous"
    return weights


def _first_stage_weights(model: ResNet):
    weights = []
    for block in model.stages[0]:
        weights.extend(block.trainable_weights)
    assert weights, "first stage has no trainable weights; the probe is vacuous"
    return weights


class TestSupervisionHeadsDoNotDuplicateTheMainHead:

    def test_no_supervision_head_reads_the_final_stage_tensor(self):
        """The gradient of every auxiliary output w.r.t. the LAST stage's
        weights must be exactly zero. Before the fix, the stage-4 head made one
        of them nonzero — it consumed the same tensor as the main head."""
        model = _model()
        x = tf.constant(np.random.rand(2, *INPUT_SHAPE).astype("float32"))
        last_weights = _last_stage_weights(model)

        with tf.GradientTape(persistent=True) as tape:
            outputs = model(x, training=False)
            aux_losses = [tf.reduce_sum(o) for o in outputs[1:]]

        assert len(aux_losses) >= 1
        for idx, loss in enumerate(aux_losses):
            grads = tape.gradient(loss, last_weights)
            total = sum(
                0.0 if g is None else float(np.abs(keras.ops.convert_to_numpy(g)).sum())
                for g in grads
            )
            assert total == 0.0, (
                f"supervision output {idx + 1} has gradient {total} into the "
                f"final stage: it is reading the same tensor as the main head"
            )
        del tape

    def test_the_main_head_does_depend_on_the_final_stage(self):
        """Anti-vacuity for the assertion above: the zero is a property of the
        auxiliary heads, not of the probe.

        The claim is made on the LOSS, which is what training actually
        differentiates: ``from_logits=True`` cross-entropy against a one-hot
        target. Every output in the list is logits (plan
        plan-2026-10-14T062616-81938e81, D-002). Between the factory-head
        migration and that plan the outputs were softmax probabilities, and a
        ``tf.reduce_sum`` probe over a probability row is the CONSTANT 1.0 with
        an identically zero gradient -- which is why this file never went back
        to ``reduce_sum`` for its positive claims.
        """
        model = _model()
        x = tf.constant(np.random.rand(2, *INPUT_SHAPE).astype("float32"))
        last_weights = _last_stage_weights(model)
        labels = tf.one_hot([0, 1], NUM_CLASSES)

        with tf.GradientTape() as tape:
            logits = model(x, training=False)[0]
            loss = tf.reduce_mean(
                keras.losses.categorical_crossentropy(labels, logits, from_logits=True)
            )
        grads = tape.gradient(loss, last_weights)
        total = sum(
            0.0 if g is None else float(np.abs(keras.ops.convert_to_numpy(g)).sum())
            for g in grads
        )
        assert total > 0.0

    def test_the_shallowest_stage_is_supervised(self):
        """Stage 0 must carry a head: it is the only stage for which deep
        supervision shortens the backprop path. The last auxiliary output (the
        list is reversed, deepest first) must reach stage 0's weights.

        ``from_logits=True`` cross-entropy, the training loss, for the reason
        spelled out in `test_the_main_head_does_depend_on_the_final_stage`.
        """
        model = _model()
        assert 0 in [h["stage_idx"] for h in model.supervision_heads]

        x = tf.constant(np.random.rand(2, *INPUT_SHAPE).astype("float32"))
        first_weights = _first_stage_weights(model)
        labels = tf.one_hot([0, 1], NUM_CLASSES)
        with tf.GradientTape() as tape:
            shallowest_aux = model(x, training=False)[-1]
            loss = tf.reduce_mean(
                keras.losses.categorical_crossentropy(
                    labels, shallowest_aux, from_logits=True)
            )
        grads = tape.gradient(loss, first_weights)
        total = sum(
            0.0 if g is None else float(np.abs(keras.ops.convert_to_numpy(g)).sum())
            for g in grads
        )
        assert total > 0.0

    def test_the_shallowest_head_ignores_every_deeper_stage(self):
        """The stage-0 head must not depend on stages 1..3 — otherwise it is not
        a shallow supervision signal at all.

        Cross-entropy, for the same reason as its two siblings: this asserts a
        ZERO, so a vacuous probe would satisfy it. Under the former softmax
        head a `reduce_sum` probe was the constant 1.0 and reported zero here no
        matter what the graph looked like. The
        cross-entropy probe is the one that has a nonzero gradient for the
        stage-0 weights (see
        `test_the_shallowest_stage_is_supervised`), so a zero against the
        deeper stages is now a real isolation result.
        """
        model = _model()
        x = tf.constant(np.random.rand(2, *INPUT_SHAPE).astype("float32"))
        deeper = []
        for stage in model.stages[1:]:
            for block in stage:
                deeper.extend(block.trainable_weights)
        assert deeper, "no deeper-stage weights to probe; the zero is vacuous"
        labels = tf.one_hot([0, 1], NUM_CLASSES)

        with tf.GradientTape() as tape:
            shallowest_aux = model(x, training=False)[-1]
            loss = tf.reduce_mean(
                keras.losses.categorical_crossentropy(
                    labels, shallowest_aux, from_logits=True)
            )
        grads = tape.gradient(loss, deeper)
        total = sum(
            0.0 if g is None else float(np.abs(keras.ops.convert_to_numpy(g)).sum())
            for g in grads
        )
        assert total == 0.0

    @pytest.mark.parametrize("blocks", [[1, 1], [1, 1, 1], [1, 1, 1, 1]])
    def test_head_count_is_stages_minus_one(self, blocks):
        model = ResNet(
            num_classes=NUM_CLASSES,
            blocks_per_stage=list(blocks),
            filters_per_stage=[64 * 2 ** i for i in range(len(blocks))],
            block_type="basic",
            enable_deep_supervision=True,
            input_shape=INPUT_SHAPE,
        )
        assert len(model.supervision_heads) == len(blocks) - 1
        assert [h["stage_idx"] for h in model.supervision_heads] == list(
            range(len(blocks) - 1)
        )

    def test_documented_output_order_is_deepest_supervision_first(self):
        """The docstrings promise ``[final, stage3, stage2, stage1]``; the layer
        names must actually come out in that order.

        Each supervision head is named ``supervision_head_{stage_idx}``, a
        deterministic name the model sets for by-name weight transfer. With 4
        stages (0,1,2,3), supervision heads are created for stages 0,1,2
        (stage 3 is handled by the main head). Reversed order should be [2,1,0]."""
        model = _model()
        reversed_heads = list(reversed(model.supervision_heads))
        stage_indices = [h["stage_idx"] for h in reversed_heads]
        assert stage_indices == [2, 1, 0], (
            f"supervision heads in reversed order should be stages 2,1,0 "
            f"but got {stage_indices}"
        )
        assert [h["head"].name for h in reversed_heads] == [
            "supervision_head_2", "supervision_head_1", "supervision_head_0"
        ]

    def test_every_output_in_the_list_is_logits(self):
        """Main and supervision heads all emit logits, not probabilities.

        A softmax row sums to 1 within ``reassociation_atol([NUM_CLASSES], 1,
        1.0)``; each output must have a row outside that bound, and its own
        softmax must sum to 1 inside it.
        """
        model = _model()
        x = tf.constant(
            np.random.default_rng(7).standard_normal((3, *INPUT_SHAPE)).astype("float32"))
        outputs = model(x, training=False)
        assert len(outputs) == len(BLOCKS)
        atol = reassociation_atol([NUM_CLASSES], 1, 1.0)
        for idx, out in enumerate(outputs):
            assert tuple(out.shape) == (3, NUM_CLASSES)
            rows = keras.ops.convert_to_numpy(keras.ops.sum(out, axis=-1))
            assert np.any(np.abs(rows - 1.0) > atol), (
                f"output {idx}: every row sums to 1 within {atol:.2e}: {rows}")
            probs = keras.ops.convert_to_numpy(keras.ops.softmax(out, axis=-1))
            np.testing.assert_allclose(probs.sum(axis=-1), 1.0, rtol=0, atol=atol)

    def test_output_count_matches_the_schedule_width_the_trainer_builds(self):
        """`src/train/resnet/train_resnet.py` (deleted, plan 0cf2bb0d) derived ``num_outputs`` from
        ``len(model.output)`` and hands it to ``schedule_builder(...,
        invert_order=True)``, which SIZES its per-epoch weight array from it.
        its `DeepSupervisionWeightScheduler` was deleted with it (plan 0cf2bb0d); this pins
        the coupling of the model's outputs to the width of any such schedule."""
        model = _model()
        x = tf.constant(np.random.rand(2, *INPUT_SHAPE).astype("float32"))
        num_outputs = len(model(x, training=False))
        assert num_outputs == len(BLOCKS)  # 1 main + (len - 1) supervision

        scheduler = schedule_builder(
            {"type": "step_wise", "config": {}}, num_outputs, invert_order=True
        )
        for progress in (0.0, 0.5, 1.0):
            weights = scheduler(progress)
            assert weights.shape == (num_outputs,)
            np.testing.assert_allclose(weights.sum(), 1.0, rtol=1e-5, atol=1e-5)
