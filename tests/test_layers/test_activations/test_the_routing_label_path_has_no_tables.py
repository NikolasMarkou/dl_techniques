"""
The routing layer derives each leaf's path from the integer label, with no ``(d, N)`` table.

Review finding 2 of the activations plan: ``label_log_prob`` is documented as the O(d) path
"for a cross-entropy at a large output_dim", yet it embedded the transposed ``(d, N)``
float32 tables as graph constants (160 MB at N = 1e6, 9.1 s to trace). The bit of level
``k`` of a label ``l`` is ``(l >> (d-1-k)) & 1`` and its node is live when the first leaf of
the node's right half, ``((l >> (d-k)) << (d-k)) + (1 << (d-1-k))``, is below ``N``: both are
arithmetic on the label, so nothing of size ``N`` is needed. ``call`` and ``log_prob`` need
all ``N`` leaves, but they build their 0/1 tables in the graph from ``arange(N)`` by the same
arithmetic instead of embedding them, which this file measures through the traced graph.

Every assertion on the graph reads the ``GraphDef`` of a ``tf.function`` concrete function,
so it counts what a trace really embeds and not what a Python attribute holds.
"""

import time

import keras
import numpy as np
import pytest
import tensorflow as tf

from dl_techniques.layers.activations import routing_probabilities as routing_module
from dl_techniques.layers.activations.common import ActivationArgumentError
from dl_techniques.layers.activations.routing_probabilities import RoutingProbabilitiesLayer

from .test_routing_probabilities import _decision_logits_numpy, _trainable_layer_with_weights
from .test_the_dtype_floor_never_narrows import path_product_oracle

#: A constant above this many bytes is a table, not a scalar or a small index vector. The
#: layer's own small constants (the level shifts of a depth of at most 30) are far below it.
_CONSTANT_BYTE_LIMIT = 4096
_BIG_N = 1_000_000


def _largest_constant_bytes(concrete: "tf.types.experimental.ConcreteFunction") -> int:
    """The size in bytes of the largest ``Const`` in a concrete function and its callees."""
    graph_def = concrete.graph.as_graph_def()
    nodes = list(graph_def.node)
    for function in graph_def.library.function:
        nodes.extend(function.node_def)
    sizes = [
        tf.make_ndarray(node.attr["value"].tensor).nbytes
        for node in nodes
        if node.op == "Const"
    ]
    return max(sizes, default=0)


def _concrete(layer: RoutingProbabilitiesLayer, method: str, batch: int = 4):
    """Trace the named method; return ``(concrete function, args, trace seconds, trace+run seconds)``.

    The first run is timed because the ``(d, N)`` constants cost most of their time when the
    runtime folds and copies them (7.9 s of the 9.5 s of ``call`` at N = 1e6, measured), not
    when Python builds the graph.
    """
    input_dim = layer.kernel.shape[0]
    specs = [tf.TensorSpec((batch, input_dim), tf.float32)]
    args = [tf.zeros((batch, input_dim))]
    if method == "label_log_prob":
        specs.append(tf.TensorSpec((batch,), tf.int32))
        args.append(tf.constant([0, 1, 2, 3], tf.int32))
        function = tf.function(lambda x, labels: layer.label_log_prob(x, labels))
    else:
        function = tf.function(lambda x: getattr(layer, method)(x))
    start = time.perf_counter()
    concrete = function.get_concrete_function(*specs)
    traced = time.perf_counter() - start
    concrete(*args)
    return concrete, traced, time.perf_counter() - start


class TestTheGraphEmbedsNoTable:
    """No method of the layer puts an ``(d, N)`` table into the graph at ``N = 1e6``."""

    @pytest.mark.parametrize("method", ["label_log_prob", "call", "log_prob"])
    def test_no_constant_larger_than_a_few_kilobytes(self, method: str) -> None:
        layer = RoutingProbabilitiesLayer(output_dim=_BIG_N, mode="trainable")
        layer.build((None, 32))

        concrete, _, _ = _concrete(layer, method)

        assert _largest_constant_bytes(concrete) < _CONSTANT_BYTE_LIMIT, (
            f"{method} at N={_BIG_N} embeds a {_largest_constant_bytes(concrete)} byte constant"
        )

    def test_label_log_prob_traces_and_runs_in_under_two_seconds_at_a_million_classes(self) -> None:
        """RED at the parent: 9.1 s (review probe) because the tables were folded into the graph."""
        layer = RoutingProbabilitiesLayer(output_dim=_BIG_N, mode="trainable")
        layer.build((None, 32))

        _, traced, total = _concrete(layer, "label_log_prob")

        assert traced < 2.0 and total < 2.0, (
            f"label_log_prob at N={_BIG_N}: trace {traced:.2f} s, trace and first run {total:.2f} s"
        )

    @pytest.mark.parametrize("method", ["call", "log_prob"])
    def test_the_full_leaf_path_traces_and_runs_in_under_five_seconds(self, method: str) -> None:
        """RED at the parent: 9.5 s for ``call`` (1.6 s trace, 7.9 s first run); 0.9 s now.

        These two are O(N) per row by definition, so the bound is not 2 s: it is half of the
        measured parent time, with 5x slack over the measured 0.9 s of the in-graph tables.
        """
        layer = RoutingProbabilitiesLayer(output_dim=_BIG_N, mode="trainable")
        layer.build((None, 32))

        _, traced, total = _concrete(layer, method)

        assert total < 5.0, (
            f"{method} at N={_BIG_N}: trace {traced:.2f} s, trace and first run {total:.2f} s"
        )


class TestTheLabelPathIsTheTree:
    """The arithmetic reproduces the path product of the definition, for every label."""

    @pytest.mark.parametrize("output_dim", [2, 3, 5, 6, 7, 9, 10, 17, 33, 100, 1000])
    def test_every_label_equals_the_log_of_the_float64_path_product(self, output_dim) -> None:
        layer = _trainable_layer_with_weights(output_dim, 16, seed=output_dim)
        x = np.random.default_rng(output_dim).standard_normal((4, 16)).astype("float32")
        oracle = np.log(path_product_oracle(_decision_logits_numpy(layer, x), output_dim))

        got = np.stack(
            [
                layer.label_log_prob(x, np.full((4,), label, dtype="int32")).numpy()
                for label in range(output_dim)
            ],
            axis=1,
        )

        np.testing.assert_allclose(got, oracle, atol=2e-5, rtol=0.0)

    def test_the_in_graph_tables_are_the_hand_derived_ones(self) -> None:
        """N=3, d=2: leaf 2 goes right at level 0 and is forced left at level 1."""
        pos, neg = (keras.ops.convert_to_numpy(t) for t in routing_module._routing_tables(3))
        np.testing.assert_array_equal(pos, [[0, 0, 1], [0, 1, 0]])
        np.testing.assert_array_equal(neg, [[1, 1, 0], [1, 0, 0]])
        assert pos.dtype == np.float32 and neg.dtype == np.float32

    @pytest.mark.parametrize("output_dim", [2, 3, 5, 7, 10, 33, 100])
    def test_the_tables_cover_every_live_leaf_exactly_once_per_level(self, output_dim) -> None:
        """``pos + neg`` is 1 where a level's node is live and 0 where it is forced, never 2."""
        pos, neg = (
            keras.ops.convert_to_numpy(t) for t in routing_module._routing_tables(output_dim)
        )
        assert set(np.unique(pos + neg)) <= {0.0, 1.0}
        assert np.all(pos * neg == 0.0)
        # Level 0 is the root: live for every leaf whenever N is at least 2.
        assert np.all(pos[0] + neg[0] == 1.0)

    @pytest.mark.parametrize("dtype", ["int32", "int64", "uint8"])
    def test_an_integer_label_of_any_width_works(self, dtype) -> None:
        layer = _trainable_layer_with_weights(10, 16, seed=1)
        x = np.random.default_rng(2).standard_normal((3, 16)).astype("float32")
        labels = np.array([0, 4, 9])
        expected = layer.label_log_prob(x, labels.astype("int32")).numpy()
        got = layer.label_log_prob(x, labels.astype(dtype)).numpy()
        np.testing.assert_array_equal(got, expected)


class TestAnOutOfRangeLabelIsNotANumber:
    """A label outside ``[0, N)`` returns NaN: a wrong class must not train silently.

    RED at the parent: label -1 at N = 5 returned -3.34 (a wrapped gather), and a label
    equal to or above ``N`` returned the log-probability of a padded leaf.
    """

    @pytest.mark.parametrize("output_dim", [5, 8, 10])
    def test_negative_and_too_large_labels_are_nan(self, output_dim) -> None:
        layer = _trainable_layer_with_weights(output_dim, 16, seed=output_dim)
        x = np.random.default_rng(3).standard_normal((6, 16)).astype("float32")
        labels = np.array([-1, 0, output_dim - 1, output_dim, output_dim + 7, -output_dim])

        got = layer.label_log_prob(x, labels).numpy()

        np.testing.assert_array_equal(
            np.isnan(got), [True, False, False, True, True, True]
        )
        full = layer.log_prob(x).numpy()
        np.testing.assert_allclose(
            got[[1, 2]], full[[1, 2], [0, output_dim - 1]], atol=2e-5, rtol=0.0
        )

    @pytest.mark.parametrize(
        "label, wraps_to",
        [(2 ** 32 + 3, 3), (-(2 ** 33), 0), (2 ** 40 + 1, 1), (2 ** 63 - 1, -1)],
        ids=["2**32+3", "-2**33", "2**40+1", "int64-max"],
    )
    def test_a_label_wider_than_int32_is_nan_and_does_not_wrap_into_range(
            self, label, wraps_to
    ) -> None:
        """Review pass 2, NOTE 3: the range check runs in int64.

        ``2**32 + 3`` and ``-2**33`` are 3 and 0 modulo ``2**32``, so a check that casts the
        label to int32 first calls them classes. A mutant that does returns a finite
        log-probability here (RED, ``scratch_step16_3/red_3_int32_mutant.txt``).
        """
        layer = _trainable_layer_with_weights(5, 16, seed=5)
        x = np.random.default_rng(6).standard_normal((2, 16)).astype("float32")
        labels = np.array([label, 3], dtype="int64")

        got = layer.label_log_prob(x, labels).numpy()

        assert np.isnan(got[0]), (label, wraps_to, got)
        assert np.isfinite(got[1])
        graph = tf.function(lambda a, b: layer.label_log_prob(a, b))(
            tf.constant(x), tf.constant(labels)
        ).numpy()
        np.testing.assert_array_equal(np.isnan(graph), [True, False])

    def test_a_padded_leaf_of_a_non_power_of_two_tree_is_out_of_range(self) -> None:
        """N=5 pads to 8: labels 5, 6 and 7 are padded leaves, not classes."""
        layer = _trainable_layer_with_weights(5, 16, seed=5)
        x = np.zeros((3, 16), dtype="float32")
        assert np.all(np.isnan(layer.label_log_prob(x, np.array([5, 6, 7])).numpy()))

    def test_the_nan_survives_a_traced_graph(self) -> None:
        layer = _trainable_layer_with_weights(10, 16, seed=1)
        function = tf.function(lambda x, labels: layer.label_log_prob(x, labels))
        x = tf.zeros((2, 16))
        got = function(x, tf.constant([3, 10], tf.int32)).numpy()
        assert np.isfinite(got[0]) and np.isnan(got[1])

    def test_the_gradient_of_an_in_range_row_is_finite_beside_an_out_of_range_row(self) -> None:
        """The NaN is selected, not multiplied in: it must not reach the other rows' gradient."""
        layer = _trainable_layer_with_weights(10, 16, seed=1)
        x = tf.constant(np.random.default_rng(4).standard_normal((2, 16)).astype("float32"))
        with tf.GradientTape() as tape:
            values = layer.label_log_prob(x, tf.constant([3, 99], tf.int32))
            loss = -values[0]
        grads = tape.gradient(loss, layer.trainable_weights)
        for grad in grads:
            assert np.all(np.isfinite(grad.numpy()))


class TestTheOutputDimFitsTheLabelArithmetic:
    """The path arithmetic runs in int32, so ``output_dim`` above ``2**30`` is refused."""

    def test_two_to_the_thirty_is_accepted_and_one_more_is_refused(self) -> None:
        RoutingProbabilitiesLayer(output_dim=2 ** 30, mode="trainable")
        with pytest.raises(ActivationArgumentError, match="2\\*\\*30"):
            RoutingProbabilitiesLayer(output_dim=2 ** 30 + 1, mode="trainable")
