"""``neural_hmm.transitions``: ``StaticTransition`` and ``InputDependentTransition``.

Guards (SC3):

* no weights exist before ``build()``; ``compute_output_shape`` answers on an unbuilt layer
  and equals the real output shapes;
* ``log_A`` equals an independent numpy log-softmax over the topology's allowed entries;
  every row of ``exp(log_A)`` sums to 1 and every forbidden transition and start state is
  exactly 0.0, with finite float32 outputs, under float32 AND ``mixed_float16``, for every
  topology (the additive ``-1e9`` mask is the RED proof: it NaNs under float16);
* the static output is one matrix at every step and batch row; the input-dependent one
  starts there (zero-initialized projection) and moves with the context once the
  projection is nonzero, without touching ``log_pi``;
* knobs: ``topology``, ``band_width`` (under ``banded``) and ``self_loop_init`` each change
  ``log_A``;
* gradients reach every weight;
* a ``get_config``/``from_config`` + ``set_weights`` round trip and a ``.keras`` round trip
  reproduce every output exactly (``rtol=0, atol=0``); registration keys are literal;
* the symbolic output dtype under ``mixed_float16`` is the float32 that ``call()`` returns;
* unknown batch and time axes trace; bad arguments raise ``ValueError`` naming the value;
* ``parameterization="square_root"``: the layer starts at the distribution of its softmax
  twin, keeps forbidden entries at 0 and every row on the sphere through a real ``fit``,
  reads its coordinates in float32 under ``mixed_float16``, round-trips, and refuses a
  weights file of the other parameterization; the input-dependent layer refuses the mode.
"""

import json
import zipfile

import keras
import numpy as np
import pytest
import tensorflow as tf

from dl_techniques.models.probabilistic.neural_hmm.transitions import (
    InputDependentTransition,
    StaticTransition,
)

from ..precision_arm_oracle import precision_policy

K = 4
CLASSES = [StaticTransition, InputDependentTransition]
TOPOLOGIES = ["ergodic", "left_to_right", "banded"]
DTYPES = ["float32", "mixed_float16"]


def _np(x):
    return np.asarray(keras.ops.convert_to_numpy(x))


def _context(batch=2, steps=5, width=6, seed=0):
    return np.random.default_rng(seed).normal(size=(batch, steps, width)).astype("float32")


def _allowed(n_states, topology, band_width):
    """Independent restatement of the topologies: ``(start_keep, transition_keep)``."""
    source, destination = np.meshgrid(np.arange(n_states), np.arange(n_states), indexing="ij")
    if topology == "ergodic":
        return np.ones(n_states, bool), np.ones((n_states, n_states), bool)
    forward = destination >= source
    if topology == "banded":
        forward &= destination - source <= band_width
    return np.arange(n_states) == 0, forward


def _built(cls, seed=0, context=None, randomize=True, policy="float32", **kwargs):
    """Build a layer under the global ``policy`` (sublayers inherit only the global one)
    on ``context``, and give every weight a random nonzero value."""
    with precision_policy(policy):
        layer = cls(K, **kwargs)
        layer(_context() if context is None else context)
    if randomize:
        rng = np.random.default_rng(seed)
        layer.set_weights([rng.normal(size=w.shape).astype("float32") for w in layer.get_weights()])
    return layer


def _log_softmax_masked(logits, keep):
    """Numpy reference: log-softmax over the allowed entries; ``-inf`` elsewhere."""
    masked = np.where(keep, logits.astype("float64"), -np.inf)
    peak = masked.max(axis=-1, keepdims=True)
    return masked - peak - np.log(np.exp(masked - peak).sum(axis=-1, keepdims=True))


# ---------------------------------------------------------------------
# Build contract and shapes
# ---------------------------------------------------------------------


@pytest.mark.parametrize("cls", CLASSES)
def test_no_weights_exist_before_build(cls):
    layer = cls(K)
    assert not layer.built
    assert layer.weights == []


@pytest.mark.parametrize("cls", CLASSES)
def test_compute_output_shape_answers_unbuilt_and_matches_the_forward(cls):
    layer = cls(K)
    declared = layer.compute_output_shape((2, 5, 6))
    assert not layer.built
    log_pi, log_A = layer(_context())
    assert declared == ((2, K), (2, 5, K, K))
    assert (tuple(log_pi.shape), tuple(log_A.shape)) == declared


# ---------------------------------------------------------------------
# Values: masked log-softmax, row sums, exact zeros, float32 and mixed_float16
# ---------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("topology", TOPOLOGIES)
@pytest.mark.parametrize("cls", CLASSES)
def test_rows_sum_to_one_and_forbidden_entries_are_exactly_zero(cls, topology, dtype):
    layer = _built(cls, topology=topology, band_width=1, policy=dtype)
    log_pi, log_A = layer(_context())
    assert log_pi.dtype == "float32" and log_A.dtype == "float32"
    log_pi, log_A = _np(log_pi), _np(log_A)
    assert np.all(np.isfinite(log_pi)) and np.all(np.isfinite(log_A))

    start_keep, transition_keep = _allowed(K, topology, 1)
    pi, A = np.exp(log_pi), np.exp(log_A)
    eps = np.finfo(np.float32).eps
    np.testing.assert_allclose(pi.sum(-1), 1.0, rtol=0, atol=4 * K * eps)
    np.testing.assert_allclose(A.sum(-1), 1.0, rtol=0, atol=4 * K * eps)
    assert np.all(pi[:, ~start_keep] == 0.0)
    assert np.all(A[:, :, ~transition_keep] == 0.0)
    assert np.all(A[:, :, transition_keep] > 0.0)


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_static_log_A_is_the_masked_log_softmax_at_every_step_and_row(topology):
    layer = _built(StaticTransition, topology=topology, band_width=1)
    pi_logits, transition_logits = layer.get_weights()
    start_keep, transition_keep = _allowed(K, topology, 1)
    log_pi, log_A = (_np(t) for t in layer(_context()))

    expected_A = _log_softmax_masked(transition_logits, transition_keep)
    expected_pi = _log_softmax_masked(pi_logits, start_keep)
    allowed = np.broadcast_to(transition_keep, log_A.shape)
    np.testing.assert_allclose(
        log_A[allowed], np.broadcast_to(expected_A, log_A.shape)[allowed], rtol=0, atol=1e-5
    )
    np.testing.assert_allclose(log_pi[:, start_keep], np.broadcast_to(expected_pi, log_pi.shape)[:, start_keep],
                               rtol=0, atol=1e-5)
    # One matrix everywhere: bit-identical across batch rows and steps.
    assert np.all(log_A == log_A[:1, :1])
    assert np.all(log_pi == log_pi[:1])


def test_the_input_dependent_transition_starts_as_the_static_one_and_then_follows_the_context():
    context = _context(steps=6)
    dynamic = _built(InputDependentTransition, context=context, randomize=False)
    static = _built(StaticTransition, context=context, randomize=False)
    rng = np.random.default_rng(3)
    pi_logits = rng.normal(size=(K,)).astype("float32")
    transition_logits = rng.normal(size=(K, K)).astype("float32")
    static.set_weights([pi_logits, transition_logits])
    zero_kernel = dynamic.context_projection.get_weights()[0]
    assert np.all(zero_kernel == 0.0)
    dynamic.set_weights([pi_logits, transition_logits, zero_kernel])

    # Zero-initialized projection: exactly the static solution.
    for got, want in zip(dynamic(context), static(context)):
        np.testing.assert_array_equal(_np(got), _np(want))

    # A nonzero projection: each step follows its own context; log_pi does not move.
    dynamic.set_weights([pi_logits, transition_logits, rng.normal(size=zero_kernel.shape).astype("float32")])
    log_pi, log_A = (_np(t) for t in dynamic(context))
    assert np.abs(log_A[:, 1:] - log_A[:, :1]).max() > 1e-2
    np.testing.assert_array_equal(log_pi, _np(static(context)[0]))

    moved = context.copy()
    moved[:, 3] += 1.0
    _, log_A_moved = (_np(t) for t in dynamic(moved))
    assert np.abs(log_A_moved[:, 3] - log_A[:, 3]).max() > 1e-2
    np.testing.assert_array_equal(np.delete(log_A_moved, 3, axis=1), np.delete(log_A, 3, axis=1))


# ---------------------------------------------------------------------
# Knobs
# ---------------------------------------------------------------------


def test_each_topology_changes_log_A():
    outputs = {t: _np(_built(StaticTransition, topology=t, band_width=1)(_context())[1]) for t in TOPOLOGIES}
    assert np.abs(outputs["ergodic"] - outputs["left_to_right"]).max() > 1e-3
    assert np.abs(outputs["left_to_right"] - outputs["banded"]).max() > 1e-3
    assert np.abs(outputs["ergodic"] - outputs["banded"]).max() > 1e-3


def test_band_width_changes_log_A_under_banded():
    narrow = _np(_built(StaticTransition, topology="banded", band_width=1)(_context())[1])
    wide = _np(_built(StaticTransition, topology="banded", band_width=2)(_context())[1])
    assert np.abs(narrow - wide).max() > 1e-3


def test_self_loop_init_changes_the_initial_log_A_on_the_diagonal():
    low = _np(_built(StaticTransition, randomize=False, self_loop_init=0.0)(_context())[1])
    high = _np(_built(StaticTransition, randomize=False, self_loop_init=3.0)(_context())[1])
    np.testing.assert_allclose(np.exp(low[0, 0]), 1.0 / K, rtol=0, atol=1e-6)
    stay = np.exp(np.diagonal(high[0, 0]))
    np.testing.assert_allclose(stay, np.exp(3.0) / (np.exp(3.0) + K - 1), rtol=0, atol=1e-6)


# ---------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------


@pytest.mark.parametrize("topology", ["ergodic", "left_to_right"])
@pytest.mark.parametrize("cls", CLASSES)
def test_gradients_reach_every_weight(cls, topology):
    layer = _built(cls, topology=topology)
    context = tf.constant(_context())
    rng = np.random.default_rng(7)
    w_pi = tf.constant(rng.normal(size=(2, K)).astype("float32"))
    w_A = tf.constant(rng.normal(size=(2, 5, K, K)).astype("float32"))
    with tf.GradientTape() as tape:
        log_pi, log_A = layer(context, training=True)
        loss = tf.reduce_sum(w_pi * log_pi) + tf.reduce_sum(w_A * log_A)
    grads = tape.gradient(loss, layer.trainable_weights)
    assert len(grads) == len(layer.trainable_weights) == (2 if cls is StaticTransition else 3)
    for weight, grad in zip(layer.trainable_weights, grads):
        assert grad is not None, weight.path
        assert np.abs(_np(grad)).max() > 0.0, weight.path


# ---------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------


@pytest.mark.parametrize("cls", CLASSES)
def test_get_config_from_config_and_set_weights_reproduce_every_output_exactly(cls):
    layer = _built(cls, topology="banded", band_width=2, self_loop_init=1.5)
    config = layer.get_config()
    assert {k: config[k] for k in ("n_states", "topology", "band_width", "self_loop_init")} == {
        "n_states": K, "topology": "banded", "band_width": 2, "self_loop_init": 1.5,
    }
    clone = cls.from_config(config)
    clone(_context())
    clone.set_weights(layer.get_weights())
    for got, want in zip(clone(_context()), layer(_context())):
        np.testing.assert_array_equal(_np(got), _np(want))


@pytest.mark.parametrize("cls", CLASSES)
def test_a_keras_archive_round_trip_reproduces_every_output_and_weight(cls, tmp_path):
    inputs = keras.Input((5, 6))
    layer = cls(K, topology="left_to_right", name="transition")
    model = keras.Model(inputs, layer(inputs))
    rng = np.random.default_rng(11)
    layer.set_weights([rng.normal(size=w.shape).astype("float32") for w in layer.get_weights()])

    path = tmp_path / "transition.keras"
    model.save(path)
    loaded = keras.models.load_model(path)
    for got, want in zip(loaded.predict(_context(), verbose=0), model.predict(_context(), verbose=0)):
        np.testing.assert_array_equal(got, want)
    for got, want in zip(loaded.get_layer("transition").get_weights(), layer.get_weights()):
        np.testing.assert_array_equal(got, want)


def test_the_registration_keys_are_literal():
    assert keras.saving.get_registered_name(StaticTransition) == (
        "dl_techniques.models.neural_hmm.transitions>StaticTransition"
    )
    assert keras.saving.get_registered_name(InputDependentTransition) == (
        "dl_techniques.models.neural_hmm.transitions>InputDependentTransition"
    )


# ---------------------------------------------------------------------
# Graph safety and dtypes
# ---------------------------------------------------------------------


@pytest.mark.parametrize("cls", CLASSES)
def test_the_symbolic_output_dtype_is_the_float32_that_call_returns_under_mixed_float16(cls):
    with precision_policy("mixed_float16"):
        layer = cls(K)
        symbolic = layer(keras.Input((None, 6)))
        eager = layer(_context())
    sublayers = [layer.context_projection] if cls is InputDependentTransition else []
    assert all(sub.compute_dtype == "float16" for sub in [layer] + sublayers)
    assert [s.dtype for s in symbolic] == ["float32", "float32"]
    assert [s.shape for s in symbolic] == [(None, K), (None, None, K, K)]
    assert [str(e.dtype.name) for e in eager] == ["float32", "float32"]


@pytest.mark.parametrize("cls", CLASSES)
def test_the_layer_traces_with_unknown_batch_and_time(cls):
    layer = _built(cls)

    @tf.function(input_signature=[tf.TensorSpec((None, None, 6), tf.float32)])
    def run(context):
        return layer(context)

    for steps in (3, 7):
        context = _context(batch=3, steps=steps)
        for got, want in zip(run(context), layer(context)):
            np.testing.assert_array_equal(_np(got), _np(want))
            assert got.shape[0] == 3


def test_the_static_transition_accepts_any_batch_time_tensor():
    """The default variant has no encoder: the model calls it on the (B, T) mask."""
    layer = StaticTransition(K)
    log_pi, log_A = layer(np.ones((3, 7), "float32"))
    assert tuple(log_pi.shape) == (3, K) and tuple(log_A.shape) == (3, 7, K, K)


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"n_states": 0}, "n_states"),
        ({"n_states": K, "band_width": -1}, "band_width"),
        ({"n_states": K, "topology": "circular"}, "circular"),
    ],
)
@pytest.mark.parametrize("cls", CLASSES)
def test_bad_arguments_raise_naming_the_value(cls, kwargs, match):
    with pytest.raises(ValueError, match=match):
        cls(**kwargs)


def test_the_input_dependent_transition_refuses_a_non_sequence_context():
    with pytest.raises(ValueError, match="batch, time, features"):
        InputDependentTransition(K)(np.ones((2, 5), "float32"))


# ---------------------------------------------------------------------
# Square-root simplex coordinates
# ---------------------------------------------------------------------

N = 8
ALLOWED = (np.add.outer(np.arange(N), 2 * np.arange(N)) % 3 != 1) | np.eye(N, dtype=bool)
STARTS = np.arange(N) % 3 != 2
START_CONFIGS = {
    "ergodic": {},
    "left_to_right": {"topology": "left_to_right"},
    "banded": {"topology": "banded", "band_width": 2},
    "constrained": {"allowed_transitions": ALLOWED.tolist(), "allowed_starts": STARTS.tolist()},
}


def _start_masks(name):
    if name == "constrained":
        return STARTS, ALLOWED
    return _allowed(N, "ergodic" if name == "ergodic" else START_CONFIGS[name]["topology"], 2)


@pytest.mark.parametrize("self_loop_init", [0.0, 2.0])
@pytest.mark.parametrize("name", list(START_CONFIGS))
def test_square_root_coordinates_encode_the_exact_distribution_the_logits_start_at(name, self_loop_init):
    """The float32 coordinates, read in float64, are within 2 float32 ulp of the exact softmax."""
    layer = StaticTransition(
        N, parameterization="square_root", self_loop_init=self_loop_init, **START_CONFIGS[name]
    )
    layer(_context())
    start_keep, transition_keep = _start_masks(name)
    logits = {"pi": np.zeros(N), "A": self_loop_init * np.eye(N)}
    keeps = {"pi": start_keep, "A": transition_keep}
    for key, u in zip(("pi", "A"), layer.get_weights()):
        squares = u.astype("float64") ** 2
        p = squares / squares.sum(-1, keepdims=True)
        exact = np.exp(_log_softmax_masked(logits[key], keeps[key]))
        keep = np.broadcast_to(keeps[key], p.shape)
        assert np.all(u[~keep] == 0.0)
        ulps = np.abs(p - exact)[keep] / np.spacing(exact[keep].astype("float32"))
        assert ulps.max() <= 2.0, (key, ulps.max())


@pytest.mark.parametrize("name", list(START_CONFIGS))
def test_both_parameterizations_start_at_the_same_probabilities(name):
    outputs = {}
    for parameterization in ("softmax", "square_root"):
        layer = StaticTransition(N, parameterization=parameterization, **START_CONFIGS[name])
        outputs[parameterization] = [np.exp(_np(t)) for t in layer(_context())]
    for got, want in zip(outputs["square_root"], outputs["softmax"]):
        np.testing.assert_allclose(got, want, rtol=0, atol=2e-6)


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_square_root_log_outputs_are_the_masked_squares_of_the_coordinates(topology):
    layer = _built(StaticTransition, topology=topology, band_width=1, parameterization="square_root")
    start_keep, transition_keep = _allowed(K, topology, 1)
    log_pi, log_A = layer(_context())
    assert log_pi.dtype == "float32" and log_A.dtype == "float32"
    pi, A = np.exp(_np(log_pi)), np.exp(_np(log_A))
    u_pi, u_A = (w.astype("float64") ** 2 for w in layer.get_weights())
    want_pi = np.where(start_keep, u_pi, 0.0)
    want_A = np.where(transition_keep, u_A, 0.0)
    want_pi /= want_pi.sum(-1, keepdims=True)
    want_A /= want_A.sum(-1, keepdims=True)
    np.testing.assert_allclose(pi, np.broadcast_to(want_pi, pi.shape), rtol=0, atol=2e-6)
    np.testing.assert_allclose(A, np.broadcast_to(want_A, A.shape), rtol=0, atol=2e-6)
    assert np.all(pi[:, ~start_keep] == 0.0)
    assert np.all(A[:, :, ~transition_keep] == 0.0)


def test_the_variables_are_named_for_what_they_hold_and_the_attributes_are_not_renamed():
    layer = StaticTransition(K, parameterization="square_root", coordinate_radius=1.5, end_potential=True)
    layer(_context())
    assert [w.name for w in layer.weights] == ["pi_coordinates", "transition_coordinates", "end_logits"]
    assert layer.weights[0] is layer.pi_logits and layer.weights[1] is layer.transition_logits
    for coordinates in (layer.pi_logits, layer.transition_logits):
        assert coordinates.constraint.radius == 1.5
        np.testing.assert_allclose(np.linalg.norm(_np(coordinates), axis=-1), 1.5, rtol=0, atol=2e-6)
    assert layer.end_logits.constraint is None

    softmax = StaticTransition(K, end_potential=True)
    softmax(_context())
    assert [w.name for w in softmax.weights] == ["pi_logits", "transition_logits", "end_logits"]
    assert all(w.constraint is None for w in softmax.weights)


def test_after_a_real_fit_rows_are_on_the_sphere_and_forbidden_transitions_stay_forbidden():
    radius = 1.5
    inputs = keras.Input((5, 6))
    layer = StaticTransition(
        N, allowed_transitions=ALLOWED.tolist(), allowed_starts=STARTS.tolist(),
        parameterization="square_root", coordinate_radius=radius,
    )
    log_pi, log_A = layer(inputs)
    model = keras.Model(inputs, {"pi": log_pi, "A": log_A})
    before = layer.get_weights()

    rng = np.random.default_rng(5)
    targets = {
        "pi": rng.normal(size=(16, N)).astype("float32"),
        "A": rng.normal(size=(16, 5, N, N)).astype("float32"),
    }

    def loss_pi(y_true, y_pred):
        return -keras.ops.sum(y_true * keras.ops.exp(y_pred), axis=-1)

    def loss_A(y_true, y_pred):
        return -keras.ops.sum(y_true * keras.ops.exp(y_pred), axis=(1, 2, 3))

    model.compile(optimizer=keras.optimizers.Adam(0.1), loss={"pi": loss_pi, "A": loss_A})
    model.fit(np.ones((16, 5, 6), "float32"), targets, batch_size=4, epochs=3, shuffle=False, verbose=0)

    u_pi, u_A = layer.get_weights()
    assert np.abs(u_pi - before[0]).max() > 1e-2 and np.abs(u_A - before[1]).max() > 1e-2
    np.testing.assert_allclose(np.linalg.norm(u_pi), radius, rtol=0, atol=2e-6)
    np.testing.assert_allclose(np.linalg.norm(u_A, axis=-1), radius, rtol=0, atol=2e-6)
    assert np.all(u_pi[~STARTS] == 0.0)
    assert np.all(u_A[~ALLOWED] == 0.0)
    out = model.predict(np.ones((2, 5, 6), "float32"), verbose=0)
    assert np.all(np.exp(out["pi"])[:, ~STARTS] == 0.0)
    assert np.all(np.exp(out["A"])[:, :, ~ALLOWED] == 0.0)


def test_square_root_coordinates_are_read_in_float32_under_mixed_float16():
    """1e-9 is 0 in float16: an autocast weight would read this entry as exactly zero."""
    with precision_policy("mixed_float16"):
        layer = StaticTransition(K, parameterization="square_root")
        symbolic = layer(keras.Input((None, 6)))
        layer(_context())
    assert layer.compute_dtype == "float16"
    assert [s.dtype for s in symbolic] == ["float32", "float32"]
    assert [keras.backend.standardize_dtype(w.dtype) for w in layer.weights] == ["float32", "float32"]

    u_pi = np.array([1.0, 1e-9, 1.0, 1.0], "float32")
    u_A = np.ones((K, K), "float32")
    u_A[:, 1] = 1e-9
    layer.set_weights([u_pi, u_A])
    log_pi, log_A = layer(_context())
    assert [str(t.dtype.name) for t in (log_pi, log_A)] == ["float32", "float32"]
    expected = np.log(1e-18 / 3.0)
    np.testing.assert_allclose(_np(log_pi)[:, 1], expected, rtol=0, atol=1e-2)
    np.testing.assert_allclose(_np(log_A)[..., 1], expected, rtol=0, atol=1e-2)


def test_square_root_get_config_from_config_and_set_weights_reproduce_every_output_exactly():
    layer = _built(
        StaticTransition, topology="banded", band_width=2, parameterization="square_root", coordinate_radius=0.75
    )
    config = layer.get_config()
    assert (config["parameterization"], config["coordinate_radius"]) == ("square_root", 0.75)
    clone = StaticTransition.from_config(config)
    clone(_context())
    clone.set_weights(layer.get_weights())
    for got, want in zip(clone(_context()), layer(_context())):
        np.testing.assert_array_equal(_np(got), _np(want))


@pytest.mark.parametrize("cls", CLASSES)
def test_the_default_config_says_softmax_at_radius_two(cls):
    config = cls(K).get_config()
    assert (config["parameterization"], config["coordinate_radius"]) == ("softmax", 2.0)


def _transition_model(parameterization, seed, **kwargs):
    inputs = keras.Input((5, 6))
    layer = StaticTransition(K, parameterization=parameterization, name="transition", **kwargs)
    model = keras.Model(inputs, layer(inputs))
    rng = np.random.default_rng(seed)
    layer.set_weights([rng.normal(size=w.shape).astype("float32") for w in layer.get_weights()])
    return model, layer


def test_a_square_root_keras_archive_round_trip_reproduces_every_output_and_weight(tmp_path):
    model, layer = _transition_model("square_root", seed=11, topology="left_to_right", coordinate_radius=1.5)
    path = tmp_path / "transition.keras"
    model.save(path)
    loaded = keras.models.load_model(path)
    restored = loaded.get_layer("transition")
    assert (restored.parameterization, restored.coordinate_radius) == ("square_root", 1.5)
    assert restored.transition_logits.name == "transition_coordinates"
    assert restored.transition_logits.constraint.radius == 1.5
    for got, want in zip(loaded.predict(_context(), verbose=0), model.predict(_context(), verbose=0)):
        np.testing.assert_array_equal(got, want)
    for got, want in zip(restored.get_weights(), layer.get_weights()):
        np.testing.assert_array_equal(got, want)


CROSSINGS = [("softmax", "square_root"), ("square_root", "softmax")]


@pytest.mark.parametrize("suffix", [".weights.h5", ".keras"])
@pytest.mark.parametrize("saved, loading", CROSSINGS)
def test_load_weights_refuses_a_file_of_the_other_parameterization(saved, loading, suffix, tmp_path):
    source, _ = _transition_model(saved, seed=1)
    path = tmp_path / f"saved{suffix}"
    if suffix == ".keras":
        source.save(path)
    else:
        source.save_weights(path)
    target, layer = _transition_model(loading, seed=2)
    before = layer.get_weights()
    with pytest.raises(ValueError, match=f"parameterization='{loading}'.*saved with parameterization='{saved}'"):
        target.load_weights(path)
    for got, want in zip(layer.get_weights(), before):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("parameterization", ["softmax", "square_root"])
def test_load_weights_accepts_a_file_of_the_same_parameterization(parameterization, tmp_path):
    source, source_layer = _transition_model(parameterization, seed=1)
    path = tmp_path / "saved.weights.h5"
    source.save_weights(path)
    target, layer = _transition_model(parameterization, seed=2)
    target.load_weights(path)
    for got, want in zip(layer.get_weights(), source_layer.get_weights()):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("saved, loading", CROSSINGS)
def test_load_model_refuses_an_archive_whose_config_names_the_other_parameterization(saved, loading, tmp_path):
    source, _ = _transition_model(saved, seed=1)
    honest, edited = tmp_path / "honest.keras", tmp_path / "edited.keras"
    source.save(honest)
    with zipfile.ZipFile(honest) as zin, zipfile.ZipFile(edited, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "config.json":
                config = json.loads(data)
                (entry,) = [e for e in config["config"]["layers"] if e["class_name"] == "StaticTransition"]
                assert entry["config"]["parameterization"] == saved
                entry["config"]["parameterization"] = loading
                data = json.dumps(config).encode()
            zout.writestr(info.filename, data)
    with pytest.raises(ValueError, match=f"parameterization='{loading}'.*saved with parameterization='{saved}'"):
        keras.models.load_model(edited)


def test_the_input_dependent_transition_refuses_square_root():
    with pytest.raises(ValueError, match="InputDependentTransition does not support parameterization='square_root'"):
        InputDependentTransition(K, parameterization="square_root")


def test_the_input_dependent_transition_refuses_square_root_from_a_config():
    config = InputDependentTransition(K).get_config()
    config["parameterization"] = "square_root"
    # Keras' from_config re-raises a constructor error as a TypeError carrying its message.
    with pytest.raises(TypeError, match="InputDependentTransition does not support parameterization='square_root'"):
        InputDependentTransition.from_config(config)


@pytest.mark.parametrize("radius", [1.0, 4.0])
@pytest.mark.parametrize("cls", CLASSES)
def test_a_coordinate_radius_under_softmax_is_refused(cls, radius):
    with pytest.raises(ValueError, match="coordinate_radius=.* is not read under parameterization='softmax'"):
        cls(K, coordinate_radius=radius)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"parameterization": "sqrt"}, "Unknown parameterization 'sqrt'"),
        ({"parameterization": "square_root", "coordinate_radius": 0.0}, "coordinate_radius"),
        ({"parameterization": "square_root", "coordinate_radius": -2.0}, "coordinate_radius"),
        ({"parameterization": "square_root", "coordinate_radius": float("nan")}, "coordinate_radius"),
        ({"parameterization": "square_root", "coordinate_radius": float("inf")}, "coordinate_radius"),
    ],
)
def test_bad_parameterization_arguments_raise_naming_the_argument(kwargs, match):
    with pytest.raises(ValueError, match=match):
        StaticTransition(K, **kwargs)
