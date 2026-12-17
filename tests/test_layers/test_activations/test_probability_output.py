"""
Tests for the ProbabilityOutput unified probability layer.

This module provides comprehensive pytest-based tests for the ProbabilityOutput
layer, covering instantiation, forward pass, serialization, and edge cases.
"""

import inspect
import logging
import os
import tempfile
import typing

import pytest
import numpy as np
import keras

from dl_techniques.layers.activations.common import (
    ActivationArgumentError,
    ActivationArgumentTypeError,
    dtype_name,
)
from dl_techniques.layers.activations.factory import ACTIVATION_REGISTRY
from dl_techniques.layers.activations.harmax import HarMax
from dl_techniques.layers.activations.probability_output import (
    FREE_WEIGHT_PROBABILITY_TYPES,
    PROBABILITY_ALIASES,
    PROBABILITY_STRATEGIES,
    ProbabilityOutput,
    ProbabilityType,
    add_free_weight,
    free_weight_normalizer,
)
# After the activations imports: importing it first would turn the defect that
# `test_common.py::TestNoImportCycle` targets into a collection error.
from dl_techniques.constraints.sphere_constraint import SphereConstraint
from tests.layer_naming import PublicAutoName
from dl_techniques.layers.activations.routing_probabilities import (
    RoutingProbabilitiesLayer,
)
from dl_techniques.layers.activations.scalable_softmax import ScalableSoftmax
from dl_techniques.layers.activations.sigsoftmax import SigSoftmax
from dl_techniques.layers.activations.square_root_simplex import SquareRootSimplex

from .registry_subjects import masked_embedding


# R-038 closure -- plan-2026-08-22T035419-a11304c8 / D-251.
# Keras `ops/nn.py:907` advises that a softmax over a size-1 axis always returns
# exactly 1.0. Every site in this module feeds that axis a size of 1 ON PURPOSE
# -- single class, single token, single head, single anchor, single cluster,
# minimum sequence length -- so the advisory describes the test's own input, not
# a defect. Suppressed HERE rather than in `pyproject.toml` so an ACCIDENTAL
# size-1 softmax anywhere else still fails under `error::UserWarning`.
pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:You are using a softmax over axis:UserWarning"),
]


class TestProbabilityOutputInstantiation:
    """Tests for layer instantiation and configuration validation."""

    def test_default_instantiation(self):
        """Test layer instantiates with default softmax type."""
        layer = ProbabilityOutput()
        assert layer.probability_type == "softmax"
        assert layer.type_config == {}

    @pytest.mark.parametrize("prob_type, canonical", [
        ("softmax", "softmax"),
        ("sparsemax", "sparsemax"),
        ("threshmax", "thresh_max"),
        ("thresh_max", "thresh_max"),
        ("adaptive", "adaptive_temperature_softmax"),
        ("adaptive_temperature_softmax", "adaptive_temperature_softmax"),
        ("harmax", "harmax"),
        ("sigsoftmax", "sigsoftmax"),
    ])
    def test_logit_based_types_instantiation(self, prob_type: str, canonical: str):
        """Every spelling builds its strategy and stores the canonical registry key."""
        layer = ProbabilityOutput(probability_type=prob_type)
        assert layer.probability_type == canonical
        assert layer.strategy_layer is not None

    @pytest.mark.parametrize("prob_type, canonical", [
        ("routing", "routing_probabilities"),
        ("deterministic_routing", "routing_probabilities"),
        ("routing_probabilities", "routing_probabilities"),
    ])
    def test_routing_types_instantiation(self, prob_type: str, canonical: str):
        """Test instantiation of routing-based probability types."""
        layer = ProbabilityOutput(
            probability_type=prob_type,
            type_config={"output_dim": 10}
        )
        assert layer.probability_type == canonical
        assert layer.strategy_layer is not None

    @pytest.mark.parametrize("prob_type", [
        "hierarchical",
        "hierarchical_routing",
    ])
    def test_hierarchical_types_instantiation(self, prob_type: str):
        """Test instantiation of hierarchical routing types."""
        layer = ProbabilityOutput(
            probability_type=prob_type,
            type_config={"output_dim": 10}
        )
        assert layer.probability_type == "hierarchical_routing"
        assert layer.strategy_layer is not None

    def test_hierarchical_requires_output_dim(self):
        """Test that hierarchical type requires output_dim in config."""
        with pytest.raises(ValueError, match="requires 'output_dim'"):
            ProbabilityOutput(probability_type="hierarchical")

    def test_hierarchical_routing_requires_output_dim(self):
        """Test that hierarchical_routing type requires output_dim in config."""
        with pytest.raises(ValueError, match="requires 'output_dim'"):
            ProbabilityOutput(probability_type="hierarchical_routing")

    def test_invalid_probability_type(self):
        """Test that invalid probability type raises ValueError."""
        with pytest.raises(ValueError, match="Unknown probability_type"):
            ProbabilityOutput(probability_type="invalid_type")

    def test_type_config_preserved(self):
        """Test that type_config is correctly stored."""
        config = {"axis": -2, "slope": 5.0}
        layer = ProbabilityOutput(
            probability_type="threshmax",
            type_config=config
        )
        assert layer.type_config == config

    def test_type_config_returns_copy(self):
        """Test that type_config property returns a copy."""
        config = {"axis": -1}
        layer = ProbabilityOutput(
            probability_type="softmax",
            type_config=config
        )
        returned_config = layer.type_config
        returned_config["new_key"] = "new_value"
        assert "new_key" not in layer.type_config

    def test_case_insensitive_type(self):
        """Test that probability_type is case-insensitive."""
        layer = ProbabilityOutput(probability_type="SOFTMAX")
        assert layer.probability_type == "softmax"

        layer2 = ProbabilityOutput(probability_type="SpArSeMaX")
        assert layer2.probability_type == "sparsemax"

        layer3 = ProbabilityOutput(probability_type="SSMax")
        assert layer3.probability_type == "scalable_softmax"


class TestProbabilityOutputForwardPass:
    """Tests for forward pass computation."""

    @pytest.fixture
    def sample_logits(self) -> np.ndarray:
        """Generate sample logits for testing."""
        return np.random.randn(8, 10).astype(np.float32)

    @pytest.fixture
    def sample_features(self) -> np.ndarray:
        """Generate sample features for routing-based tests."""
        return np.random.randn(8, 64).astype(np.float32)

    @pytest.fixture
    def sample_3d_logits(self) -> np.ndarray:
        """Generate 3D sample logits for sequence testing."""
        return np.random.randn(4, 16, 10).astype(np.float32)

    def test_softmax_forward_pass(self, sample_logits: np.ndarray):
        """Test softmax forward pass produces valid probabilities."""
        layer = ProbabilityOutput(probability_type="softmax")
        output = layer(sample_logits)

        assert output.shape == sample_logits.shape
        # Check probabilities sum to 1
        sums = keras.ops.sum(output, axis=-1)
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(sums),
            np.ones(sample_logits.shape[0]),
            rtol=1e-5, atol=1e-5,
            err_msg="Softmax outputs should sum to 1"
        )
        # Check all values are non-negative
        assert keras.ops.all(output >= 0)

    def test_sparsemax_forward_pass(self, sample_logits: np.ndarray):
        """Test sparsemax forward pass produces valid sparse probabilities."""
        layer = ProbabilityOutput(probability_type="sparsemax")
        output = layer(sample_logits)

        assert output.shape == sample_logits.shape
        # Check probabilities sum to 1
        sums = keras.ops.sum(output, axis=-1)
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(sums),
            np.ones(sample_logits.shape[0]),
            rtol=1e-5, atol=1e-5,
            err_msg="Sparsemax outputs should sum to 1"
        )
        # Check all values are non-negative
        assert keras.ops.all(output >= 0)

    def test_threshmax_forward_pass(self, sample_logits: np.ndarray):
        """Test threshmax forward pass produces valid probabilities."""
        layer = ProbabilityOutput(
            probability_type="threshmax",
            type_config={"slope": 10.0}
        )
        output = layer(sample_logits)

        assert output.shape == sample_logits.shape
        # Check all values are non-negative
        assert keras.ops.all(output >= 0)

    def test_adaptive_forward_pass(self, sample_logits: np.ndarray):
        """Test adaptive softmax forward pass."""
        layer = ProbabilityOutput(
            probability_type="adaptive",
            type_config={"entropy_threshold": 0.5, "max_beta": 3.0}
        )
        output = layer(sample_logits)

        assert output.shape == sample_logits.shape
        # Check probabilities sum to 1
        sums = keras.ops.sum(output, axis=-1)
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(sums),
            np.ones(sample_logits.shape[0]),
            rtol=1e-5, atol=1e-5,
            err_msg="Adaptive softmax outputs should sum to 1"
        )

    def test_routing_forward_pass(self, sample_features: np.ndarray):
        """Test routing forward pass with features input."""
        output_dim = 10
        layer = ProbabilityOutput(
            probability_type="routing",
            type_config={"output_dim": output_dim}
        )
        output = layer(sample_features)

        assert output.shape == (sample_features.shape[0], output_dim)

    def test_hierarchical_forward_pass(self, sample_features: np.ndarray):
        """Test hierarchical routing forward pass."""
        output_dim = 10
        layer = ProbabilityOutput(
            probability_type="hierarchical",
            type_config={"output_dim": output_dim}
        )
        output = layer(sample_features)

        assert output.shape == (sample_features.shape[0], output_dim)

    def test_3d_input_softmax(self, sample_3d_logits: np.ndarray):
        """Test softmax handles 3D input correctly."""
        layer = ProbabilityOutput(probability_type="softmax")
        output = layer(sample_3d_logits)

        assert output.shape == sample_3d_logits.shape

    def test_training_mode_passed(self, sample_logits: np.ndarray):
        """Test that training mode is passed to strategy layer."""
        layer = ProbabilityOutput(
            probability_type="threshmax",
            type_config={"trainable_slope": True}
        )

        output_train = layer(sample_logits, training=True)
        output_eval = layer(sample_logits, training=False)

        assert output_train.shape == sample_logits.shape
        assert output_eval.shape == sample_logits.shape

    def test_softmax_with_logit_mask(self, sample_logits: np.ndarray):
        """Softmax with an explicit per-logit mask: masked positions get probability 0."""
        layer = ProbabilityOutput(probability_type="softmax")
        mask = np.ones((8, 10), dtype=np.float32)
        mask[:, -2:] = 0  # Mask last 2 positions

        output = keras.ops.convert_to_numpy(layer(sample_logits, logit_mask=mask))
        assert output.shape == sample_logits.shape
        np.testing.assert_allclose(output[:, -2:], 0.0, atol=1e-6)
        np.testing.assert_allclose(output.sum(axis=-1), 1.0, atol=1e-5)


class TestProbabilityOutputBuild:
    """Tests for layer build behavior."""

    def test_build_creates_strategy_weights(self):
        """Test that build properly builds the strategy layer."""
        layer = ProbabilityOutput(
            probability_type="threshmax",
            type_config={"trainable_slope": True}
        )
        layer.build((None, 10))

        assert layer.built
        assert layer.strategy_layer.built

    def test_build_idempotent(self):
        """Test that calling build multiple times is safe."""
        layer = ProbabilityOutput(probability_type="softmax")
        layer.build((None, 10))
        layer.build((None, 10))

        assert layer.built


class TestProbabilityOutputOutputShape:
    """Tests for compute_output_shape."""

    def test_softmax_output_shape(self):
        """Test softmax preserves input shape."""
        layer = ProbabilityOutput(probability_type="softmax")
        input_shape = (None, 10)
        output_shape = layer.compute_output_shape(input_shape)

        assert output_shape == input_shape

    def test_sparsemax_output_shape(self):
        """Test sparsemax preserves input shape."""
        layer = ProbabilityOutput(probability_type="sparsemax")
        input_shape = (None, 20)
        output_shape = layer.compute_output_shape(input_shape)

        assert output_shape == input_shape

    def test_routing_output_shape(self):
        """Test routing changes output dimension."""
        output_dim = 15
        layer = ProbabilityOutput(
            probability_type="routing",
            type_config={"output_dim": output_dim}
        )
        input_shape = (None, 64)
        output_shape = layer.compute_output_shape(input_shape)

        assert output_shape[-1] == output_dim

    def test_3d_output_shape(self):
        """Test output shape computation for 3D inputs."""
        layer = ProbabilityOutput(probability_type="softmax")
        input_shape = (None, 16, 10)
        output_shape = layer.compute_output_shape(input_shape)

        assert output_shape == input_shape


class TestProbabilityOutputSerialization:
    """Tests for serialization and deserialization."""

    @pytest.fixture
    def sample_input(self) -> np.ndarray:
        """Generate sample input for serialization tests."""
        return np.random.randn(4, 10).astype(np.float32)

    def test_get_config_softmax(self):
        """Test get_config returns complete configuration for softmax."""
        layer = ProbabilityOutput(
            probability_type="softmax",
            type_config={"axis": -1},
            name="test_prob"
        )
        config = layer.get_config()

        assert config["probability_type"] == "softmax"
        assert config["type_config"] == {"axis": -1}
        assert config["name"] == "test_prob"

    def test_get_config_threshmax(self):
        """Test get_config for threshmax with custom config."""
        type_config = {"slope": 15.0, "trainable_slope": True}
        layer = ProbabilityOutput(
            probability_type="threshmax",
            type_config=type_config
        )
        config = layer.get_config()

        assert config["probability_type"] == "thresh_max"
        assert config["type_config"] == type_config

    def test_from_config_reconstruction(self):
        """Test layer can be reconstructed from config."""
        original = ProbabilityOutput(
            probability_type="adaptive",
            type_config={"entropy_threshold": 0.3, "max_beta": 2.0}
        )
        config = original.get_config()

        reconstructed = ProbabilityOutput.from_config(config)

        assert reconstructed.probability_type == original.probability_type
        assert reconstructed.type_config == original.type_config

    @pytest.mark.parametrize("prob_type,type_config", [
        ("softmax", {"axis": -1}),
        ("sparsemax", {}),
        ("threshmax", {"slope": 10.0}),
        ("adaptive", {"entropy_threshold": 0.5, "max_beta": 3.0}),
    ])
    def test_serialization_cycle_logit_based(
            self,
            prob_type: str,
            type_config: dict,
            sample_input: np.ndarray
    ):
        """Test full save/load cycle for logit-based strategies."""
        layer = ProbabilityOutput(
            probability_type=prob_type,
            type_config=type_config
        )

        # Build model for serialization
        inputs = keras.Input(shape=(10,))
        outputs = layer(inputs)
        model = keras.Model(inputs, outputs)

        # Get output before saving
        original_output = model(sample_input)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "test_model.keras")
            model.save(model_path)

            loaded_model = keras.models.load_model(model_path)
            loaded_output = loaded_model(sample_input)

        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(original_output),
            keras.ops.convert_to_numpy(loaded_output),
            rtol=1e-6, atol=1e-6,
            err_msg=f"Outputs should match after serialization for {prob_type}"
        )

    def test_serialization_cycle_routing(self):
        """Test full save/load cycle for routing strategy."""
        sample_features = np.random.randn(4, 32).astype(np.float32)
        output_dim = 10

        layer = ProbabilityOutput(
            probability_type="routing",
            type_config={"output_dim": output_dim}
        )

        inputs = keras.Input(shape=(32,))
        outputs = layer(inputs)
        model = keras.Model(inputs, outputs)

        original_output = model(sample_features)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "test_routing.keras")
            model.save(model_path)

            loaded_model = keras.models.load_model(model_path)
            loaded_output = loaded_model(sample_features)

        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(original_output),
            keras.ops.convert_to_numpy(loaded_output),
            rtol=1e-6, atol=1e-6,
            err_msg="Routing outputs should match after serialization"
        )

    def test_serialization_cycle_hierarchical(self):
        """Test full save/load cycle for hierarchical strategy."""
        sample_features = np.random.randn(4, 32).astype(np.float32)
        output_dim = 10

        layer = ProbabilityOutput(
            probability_type="hierarchical",
            type_config={"output_dim": output_dim}
        )

        inputs = keras.Input(shape=(32,))
        outputs = layer(inputs)
        model = keras.Model(inputs, outputs)

        original_output = model(sample_features)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "test_hierarchical.keras")
            model.save(model_path)

            loaded_model = keras.models.load_model(model_path)
            loaded_output = loaded_model(sample_features)

        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(original_output),
            keras.ops.convert_to_numpy(loaded_output),
            rtol=1e-6, atol=1e-6,
            err_msg="Hierarchical outputs should match after serialization"
        )


class TestProbabilityOutputEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_single_class_softmax(self):
        """Test softmax with single class input."""
        layer = ProbabilityOutput(probability_type="softmax")
        single_class_input = np.random.randn(4, 1).astype(np.float32)
        output = layer(single_class_input)

        assert output.shape == single_class_input.shape
        # Single class should always be 1.0
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(output),
            np.ones_like(single_class_input),
            rtol=1e-5, atol=1e-5
        )

    def test_large_logits(self):
        """Test numerical stability with large logit values."""
        layer = ProbabilityOutput(probability_type="softmax")
        large_logits = np.array([[1000.0, 1.0, 0.0]], dtype=np.float32)
        output = layer(large_logits)

        # Should not produce NaN or Inf
        assert not np.any(np.isnan(keras.ops.convert_to_numpy(output)))
        assert not np.any(np.isinf(keras.ops.convert_to_numpy(output)))

    def test_negative_logits(self):
        """Test with all negative logits."""
        layer = ProbabilityOutput(probability_type="softmax")
        negative_logits = np.array([[-10.0, -5.0, -1.0]], dtype=np.float32)
        output = layer(negative_logits)

        sums = keras.ops.sum(output, axis=-1)
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(sums),
            np.ones(1),
            rtol=1e-5, atol=1e-5
        )

    def test_batch_size_one(self):
        """Test with batch size of 1."""
        layer = ProbabilityOutput(probability_type="sparsemax")
        single_batch = np.random.randn(1, 10).astype(np.float32)
        output = layer(single_batch)

        assert output.shape == (1, 10)

    def test_many_classes(self):
        """Test with large number of classes."""
        layer = ProbabilityOutput(probability_type="softmax")
        many_classes = np.random.randn(4, 10000).astype(np.float32)
        output = layer(many_classes)

        assert output.shape == (4, 10000)
        sums = keras.ops.sum(output, axis=-1)
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(sums),
            np.ones(4),
            rtol=1e-4, atol=1e-4
        )

    def test_empty_type_config(self):
        """Test that None type_config is handled as empty dict."""
        layer = ProbabilityOutput(
            probability_type="softmax",
            type_config=None
        )
        assert layer.type_config == {}

    def test_custom_axis(self):
        """Test softmax with non-default axis."""
        layer = ProbabilityOutput(
            probability_type="softmax",
            type_config={"axis": 1}
        )
        input_3d = np.random.randn(4, 10, 5).astype(np.float32)
        output = layer(input_3d)

        # Sum along axis 1 should be 1
        sums = keras.ops.sum(output, axis=1)
        expected = np.ones((4, 5), dtype=np.float32)
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(sums),
            expected,
            rtol=1e-5, atol=1e-5
        )


class TestProbabilityOutputIntegration:
    """Integration tests with models."""

    def test_in_sequential_model(self):
        """Test layer works in Sequential model."""
        model = keras.Sequential([
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(10),
            ProbabilityOutput(probability_type="softmax"),
        ])

        sample_input = np.random.randn(8, 32).astype(np.float32)
        output = model(sample_input)

        assert output.shape == (8, 10)

    def test_in_functional_model(self):
        """Test layer works in Functional API model."""
        inputs = keras.Input(shape=(32,))
        x = keras.layers.Dense(64, activation="relu")(inputs)
        logits = keras.layers.Dense(10)(x)
        outputs = ProbabilityOutput(probability_type="sparsemax")(logits)

        model = keras.Model(inputs, outputs)
        sample_input = np.random.randn(8, 32).astype(np.float32)
        output = model(sample_input)

        assert output.shape == (8, 10)

    def test_multiple_probability_outputs(self):
        """Test model with multiple ProbabilityOutput layers."""
        inputs = keras.Input(shape=(32,))
        x = keras.layers.Dense(64, activation="relu")(inputs)

        logits1 = keras.layers.Dense(10)(x)
        logits2 = keras.layers.Dense(5)(x)

        out1 = ProbabilityOutput(probability_type="softmax", name="prob_1")(logits1)
        out2 = ProbabilityOutput(probability_type="sparsemax", name="prob_2")(logits2)

        model = keras.Model(inputs, [out1, out2])
        sample_input = np.random.randn(8, 32).astype(np.float32)
        outputs = model(sample_input)

        assert outputs[0].shape == (8, 10)
        assert outputs[1].shape == (8, 5)

    def test_gradient_flow(self):
        """Test that gradients flow through the layer."""
        import tensorflow as tf

        layer = ProbabilityOutput(probability_type="softmax")
        inputs = tf.Variable(np.random.randn(4, 10).astype(np.float32))

        with tf.GradientTape() as tape:
            outputs = layer(inputs)
            loss = tf.reduce_mean(outputs)

        gradients = tape.gradient(loss, inputs)

        assert gradients is not None
        assert gradients.shape == inputs.shape

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

# ---------------------------------------------------------------------
# Mechanism oracles -- plan-2026-08-27T103353-60745fe0 / iter-2/step-9.
#
# The iter-2/step-8 mutation probe inserted `inputs = keras.ops.zeros_like(
# inputs)` at the top of `ProbabilityOutput.call`, so every strategy still
# returned a valid distribution of the right shape while the output became
# COMPLETELY input-independent. Exactly 1 of the 52 pre-existing tests fired
# --  `TestProbabilityOutputIntegration::test_gradient_flow` -- and it fired
# through the weakest oracle class in the probe's ranking, by accident of the
# mutation's shape rather than by testing the dispatcher's job. The probe's
# own summary rules this suite EFFECTIVELY BLIND and asks step 9 to treat it
# as one: a mutation that preserved d(out)/d(in) would have read fully blind.
#
# Two oracles below, neither of which needs a reference implementation of
# ProbabilityOutput itself:
#
#   1. Input-dependence, across all eleven accepted `probability_type` spellings.
#      A dispatcher's output MUST depend on the input through the selected
#      strategy. This is the cheapest oracle in the probe's ranked list and it
#      kills the zeroed-input mutation on its own.
#   2. Dispatch identity: for the four deterministic, stateless logit
#      strategies, the dispatcher's output must equal what the named strategy
#      layer produces standalone -- and must NOT equal a plain softmax where
#      the strategy is not softmax. That catches a MIS-dispatch (routing to
#      the wrong strategy), which input-dependence alone would miss.
#
# The two routing strategies are excluded from oracle 2 because they own
# randomly-initialized projection weights, so a second instance is a
# different function; oracle 1 covers them.
# ---------------------------------------------------------------------

from dl_techniques.layers.activations.adaptive_softmax import AdaptiveTemperatureSoftmax
from dl_techniques.layers.activations.sparsemax import Sparsemax
from dl_techniques.layers.activations.thresh_max import ThreshMax

#: Every spelling `_SUPPORTED_TYPES` accepts. `output_dim` for the routing
#: strategies goes inside `type_config`, never as a direct kwarg.
_ALL_TYPES = [
    "softmax", "sparsemax", "threshmax", "thresh_max",
    "adaptive", "adaptive_temperature_softmax",
    "routing", "deterministic_routing", "routing_probabilities",
    "hierarchical", "hierarchical_routing",
]

_ROUTING_TYPES = frozenset({
    "routing", "deterministic_routing", "routing_probabilities",
    "hierarchical", "hierarchical_routing",
})


def _type_config_for(probability_type: str) -> dict:
    """`{'output_dim': 5}` for the routing strategies, `{}` otherwise.

    5 is a non-power-of-two on purpose: the hierarchical strategy's structural
    padding mask is an exact no-op at a power-of-two `output_dim`, so a test
    written at `output_dim=4` or `8` would silently stop exercising it.
    """
    return {"output_dim": 5} if probability_type in _ROUTING_TYPES else {}


def _two_different_inputs() -> tuple:
    """Two `(4, 16)` float32 batches, seed 11, scaled by 2.0.

    The scale pushes the logits far enough apart that every strategy -- even
    the flattest -- separates them by well over the assertion threshold.
    """
    rng = np.random.default_rng(11)
    a = (rng.standard_normal((4, 16)) * 2.0).astype("float32")
    b = (rng.standard_normal((4, 16)) * 2.0).astype("float32")
    return a, b


class TestProbabilityOutputDependsOnItsInput:

    @pytest.mark.parametrize("probability_type", _ALL_TYPES)
    def test_two_different_inputs_give_two_different_outputs(
            self, probability_type: str
    ) -> None:
        """Materially different inputs must give materially different outputs.

        ONE layer instance is used for both calls, so the routing strategies'
        random weights are held fixed and the only thing that varies is the
        input.

        Threshold 0.05. Derivation: the measured `max|f(a) - f(b)|` on this
        pair is 0.573528 for the flattest strategy (`softmax`) and up to
        1.000000 (`sparsemax`); across all eleven spellings the minimum is
        0.573528. 0.05 is >11x below that minimum and ~6 orders of magnitude
        above float32 noise. The step-8 mutation drives this quantity to
        exactly 0.0 for every strategy.
        """
        layer = ProbabilityOutput(
            probability_type=probability_type,
            type_config=_type_config_for(probability_type),
        )
        a, b = _two_different_inputs()
        ya = keras.ops.convert_to_numpy(layer(a))
        yb = keras.ops.convert_to_numpy(layer(b))

        assert np.abs(ya - yb).max() > 0.05


class TestProbabilityOutputDispatchesToTheNamedStrategy:

    @staticmethod
    def _standalone(probability_type: str):
        """Build the strategy the name promises, directly and independently."""
        return {
            "softmax": lambda: None,
            "sparsemax": Sparsemax,
            "threshmax": ThreshMax,
            "thresh_max": ThreshMax,
            "adaptive": AdaptiveTemperatureSoftmax,
            "adaptive_temperature_softmax": AdaptiveTemperatureSoftmax,
        }[probability_type]()

    @pytest.mark.parametrize(
        "probability_type",
        ["softmax", "sparsemax", "threshmax", "thresh_max",
         "adaptive", "adaptive_temperature_softmax"],
    )
    def test_output_equals_the_named_strategy_computed_standalone(
            self, probability_type: str
    ) -> None:
        """The dispatcher reproduces the named strategy BIT-FOR-BIT.

        Tolerance atol=0, rtol=0 -- exact equality. Derivation: this is not a
        numerical claim but a routing claim. The dispatcher forwards the same
        tensor to the same op sequence, so the results are identical bit
        patterns; measured `max|dispatcher - standalone|` is exactly 0.000e+00
        for all six spellings. A non-zero tolerance here would accept a
        DIFFERENT strategy that happens to be numerically close.

        These six strategies are deterministic and carry no randomly
        initialized weights (`ThreshMax`'s `slope_weight` defaults to the
        constant 10.0 and `trainable_slope=False`), which is what makes a
        standalone instance a valid oracle for them.
        """
        a, _ = _two_different_inputs()
        dispatched = keras.ops.convert_to_numpy(
            ProbabilityOutput(probability_type=probability_type)(a)
        )

        if probability_type == "softmax":
            expected = keras.ops.convert_to_numpy(
                keras.ops.softmax(keras.ops.convert_to_tensor(a), axis=-1)
            )
        else:
            expected = keras.ops.convert_to_numpy(self._standalone(probability_type)(a))

        np.testing.assert_array_equal(dispatched, expected)

    @pytest.mark.parametrize(
        "probability_type",
        ["sparsemax", "threshmax", "thresh_max", "adaptive", "adaptive_temperature_softmax"],
    )
    def test_a_non_softmax_strategy_is_not_a_plain_softmax(
            self, probability_type: str
    ) -> None:
        """Every non-softmax strategy must differ from a plain softmax.

        The negative half of the dispatch claim: without it, a dispatcher that
        collapsed every key onto `softmax` would satisfy the equality arm for
        `softmax` and be unfalsifiable everywhere else.

        Threshold 0.05. Derivation: the measured `max|strategy - softmax|` on
        this input is 0.624859 (`sparsemax`), 0.127702 (`threshmax`) and
        0.369869 (`adaptive`; re-measured for the paper form of step 6, it was
        0.694678). 0.05 is 2.6x below the SMALLEST of those --
        `threshmax`, which is the closest of the three to a plain softmax by
        construction, since it is a softmax with a confidence gate.
        """
        a, _ = _two_different_inputs()
        dispatched = keras.ops.convert_to_numpy(
            ProbabilityOutput(probability_type=probability_type)(a)
        )
        plain = keras.ops.convert_to_numpy(keras.ops.softmax(keras.ops.convert_to_tensor(a), axis=-1))

        assert np.abs(dispatched - plain).max() > 0.05

    def test_sparsemax_alone_produces_exact_zeros_on_a_peaked_input(self) -> None:
        """A behavioural discriminator that does not read any strategy's code.

        `sparsemax` is the Euclidean projection onto the simplex, so on a
        peaked input it assigns EXACTLY zero mass outside the support;
        `softmax` is dense and can never return an exact zero for a finite
        logit. Measured on the input below: sparsemax gives 15.0 exact zeros
        per row of 16, softmax gives 0.0. Exact equality with 0.0, no
        tolerance -- the claim is about which values are identically zero.
        """
        peaked = np.zeros((4, 16), dtype="float32")
        peaked[:, 0] = 8.0

        sparse = keras.ops.convert_to_numpy(
            ProbabilityOutput(probability_type="sparsemax")(peaked)
        )
        dense = keras.ops.convert_to_numpy(
            ProbabilityOutput(probability_type="softmax")(peaked)
        )

        assert (sparse == 0.0).sum(axis=-1).min() >= 14
        assert not np.any(dense == 0.0)


# ---------------------------------------------------------------------
# One table, one alias dict, canonical keys (D-012), `logit_mask` (D-029).
# ---------------------------------------------------------------------

#: spelling -> (canonical registry key, strategy class, inner sub-layer name). The inner
#: name is part of every saved weight path, so it must not change with the key.
_EXPECTED = {
    "softmax": ("softmax", keras.layers.Softmax, "softmax"),
    "ssmax": ("scalable_softmax", ScalableSoftmax, "scalable_softmax"),
    "scalable_softmax": ("scalable_softmax", ScalableSoftmax, "scalable_softmax"),
    "sparsemax": ("sparsemax", Sparsemax, "sparsemax"),
    "threshmax": ("thresh_max", ThreshMax, "threshmax"),
    "thresh_max": ("thresh_max", ThreshMax, "threshmax"),
    "adaptive": ("adaptive_temperature_softmax", AdaptiveTemperatureSoftmax, "adaptive_softmax"),
    "adaptive_temperature_softmax": (
        "adaptive_temperature_softmax", AdaptiveTemperatureSoftmax, "adaptive_softmax"
    ),
    "harmax": ("harmax", HarMax, "harmax"),
    "sigsoftmax": ("sigsoftmax", SigSoftmax, "sigsoftmax"),
    "square_root_simplex": ("square_root_simplex", SquareRootSimplex, "square_root_simplex"),
    "routing": ("routing_probabilities", RoutingProbabilitiesLayer, "routing_probs"),
    "deterministic_routing": (
        "routing_probabilities", RoutingProbabilitiesLayer, "routing_probs"
    ),
    "routing_probabilities": (
        "routing_probabilities", RoutingProbabilitiesLayer, "routing_probs"
    ),
    "hierarchical": ("hierarchical_routing", RoutingProbabilitiesLayer, "hierarchical_routing"),
    "hierarchical_routing": (
        "hierarchical_routing", RoutingProbabilitiesLayer, "hierarchical_routing"
    ),
}

_ROUTING_SPELLINGS = tuple(k for k, v in _EXPECTED.items() if v[1] is RoutingProbabilitiesLayer)


def _config_for(spelling: str) -> dict:
    return {"output_dim": 5} if spelling in _ROUTING_SPELLINGS else {}


class TestProbabilityOutputCanonicalKeys:
    """The stored key is the registry key; one alias dict maps every other spelling to it."""

    def test_the_literal_and_the_supported_types_are_one_list(self) -> None:
        assert ProbabilityOutput._SUPPORTED_TYPES == typing.get_args(ProbabilityType)

    def test_the_literal_is_exactly_the_keys_of_the_two_tables(self) -> None:
        keys, aliases = set(PROBABILITY_STRATEGIES), set(PROBABILITY_ALIASES)
        assert set(typing.get_args(ProbabilityType)) == keys | aliases
        assert not keys & aliases, "an alias that is also a key can never be reached"
        assert set(PROBABILITY_ALIASES.values()) <= keys

    def test_the_expected_table_covers_exactly_the_supported_spellings(self) -> None:
        assert set(_EXPECTED) == set(ProbabilityOutput._SUPPORTED_TYPES)

    @pytest.mark.parametrize("spelling", sorted(_EXPECTED))
    def test_every_spelling_stores_its_canonical_key_and_builds_its_strategy(
            self, spelling: str
    ) -> None:
        canonical, cls, inner_name = _EXPECTED[spelling]
        layer = ProbabilityOutput(spelling, type_config=_config_for(spelling))

        assert layer.probability_type == canonical
        assert layer.get_config()["probability_type"] == canonical
        assert layer.strategy_layer.name == inner_name
        assert type(layer.strategy_layer) is cls

    @pytest.mark.parametrize("spelling", sorted(_EXPECTED))
    def test_the_canonical_key_is_a_registry_key_or_softmax(self, spelling: str) -> None:
        canonical = _EXPECTED[spelling][0]
        assert canonical == "softmax" or canonical in ACTIVATION_REGISTRY

    @pytest.mark.parametrize("spelling", sorted(_EXPECTED))
    def test_the_config_round_trip_is_a_fixed_point(self, spelling: str) -> None:
        layer = ProbabilityOutput(spelling, type_config=_config_for(spelling))
        clone = ProbabilityOutput.from_config(layer.get_config())

        assert clone.get_config() == layer.get_config()
        assert type(clone.strategy_layer) is type(layer.strategy_layer)
        assert clone.strategy_layer.name == layer.strategy_layer.name

    def test_the_adaptive_softmax_spelling_is_gone(self) -> None:
        """It collided with the old registry key (D-012); ``adaptive`` stays."""
        with pytest.raises(ValueError, match="Unknown probability_type"):
            ProbabilityOutput("adaptive_softmax")

    def test_sigsoftmax_is_a_strategy(self) -> None:
        x = np.random.default_rng(0).standard_normal((4, 8)).astype("float32")
        out = keras.ops.convert_to_numpy(ProbabilityOutput("sigsoftmax")(x))
        np.testing.assert_allclose(out, keras.ops.convert_to_numpy(SigSoftmax()(x)), atol=0, rtol=0)

    def test_the_hierarchical_weights_keep_their_path(self) -> None:
        layer = ProbabilityOutput("hierarchical", type_config={"output_dim": 5})
        layer(np.ones((2, 16), "float32"))
        assert layer.strategy_layer.kernel.path.split("/")[-2:] == [
            "hierarchical_routing", "kernel"
        ]

    def test_a_reserved_key_in_type_config_is_refused_for_every_strategy(self) -> None:
        for spelling in _EXPECTED:
            config = {**_config_for(spelling), "name": "mine"}
            with pytest.raises(ValueError, match="may not set"):
                ProbabilityOutput(spelling, type_config=config)
        with pytest.raises(ValueError, match="may not set"):
            ProbabilityOutput("hierarchical", type_config={"output_dim": 5, "mode": "x"})


class TestProbabilityOutputRoutingWithoutOutputDim:
    """``routing`` keeps the input width when ``output_dim`` is missing: say so (B8g)."""

    @pytest.mark.parametrize("spelling", ["routing", "deterministic_routing", "routing_probabilities"])
    def test_a_missing_output_dim_logs_one_warning(self, spelling, caplog) -> None:
        with caplog.at_level(logging.WARNING, logger="dl"):
            ProbabilityOutput(spelling)
        warnings_logged = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings_logged) == 1
        assert "output_dim" in warnings_logged[0].getMessage()

    def test_a_given_output_dim_logs_nothing(self, caplog) -> None:
        with caplog.at_level(logging.DEBUG, logger="dl"):
            ProbabilityOutput("routing", type_config={"output_dim": 5})
            ProbabilityOutput("hierarchical", type_config={"output_dim": 5})
            ProbabilityOutput("softmax")
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


class TestProbabilityOutputNeedsLengthMask:
    """``needs_length_mask`` is True only for the SSMax strategy (D-013)."""

    @pytest.mark.parametrize("spelling", sorted(_EXPECTED))
    def test_only_the_ssmax_strategy_needs_one(self, spelling) -> None:
        layer = ProbabilityOutput(spelling, type_config=_config_for(spelling))
        assert layer.needs_length_mask is (_EXPECTED[spelling][0] == "scalable_softmax")

    def test_the_attribute_is_read_only(self) -> None:
        layer = ProbabilityOutput("ssmax")
        with pytest.raises(AttributeError):
            layer.needs_length_mask = False


class TestProbabilityOutputLogitMask:
    """The explicit per-logit argument is ``logit_mask``; ``mask`` is Keras's (B4)."""

    def test_no_call_signature_has_a_parameter_named_mask(self) -> None:
        parameters = inspect.signature(ProbabilityOutput.call).parameters
        assert "mask" not in parameters
        assert list(parameters)[:4] == ["self", "inputs", "training", "logit_mask"]

    def test_the_old_keyword_is_refused(self) -> None:
        with pytest.raises(TypeError):
            ProbabilityOutput("softmax")(np.ones((2, 4), "float32"), mask=np.ones((2, 4), bool))

    @pytest.mark.parametrize("spelling", ["sparsemax", "threshmax", "adaptive", "sigsoftmax"])
    def test_a_strategy_that_cannot_apply_one_refuses_it(self, spelling) -> None:
        layer = ProbabilityOutput(spelling)
        x = np.ones((2, 4), "float32")
        with pytest.raises(ValueError, match="cannot apply a logit_mask"):
            layer(x, logit_mask=np.array([[1, 1, 0, 0]] * 2, bool))

    @pytest.mark.parametrize("spelling", ["routing", "hierarchical"])
    def test_a_routing_strategy_refuses_it(self, spelling) -> None:
        layer = ProbabilityOutput(spelling, type_config={"output_dim": 4})
        with pytest.raises(ValueError, match="cannot apply a logit_mask"):
            layer(np.ones((2, 8), "float32"), logit_mask=np.ones((2, 8), bool))

    def test_harmax_applies_it_like_the_layer_does(self) -> None:
        d = np.abs(np.random.default_rng(2).standard_normal((3, 6))).astype("float32") + 0.05
        keep = np.array([[1, 1, 1, 0, 0, 0], [1, 0, 1, 0, 1, 0], [0, 0, 0, 1, 1, 1]], bool)
        wrapper = ProbabilityOutput("harmax", type_config={"n": 2.0})
        got = keras.ops.convert_to_numpy(wrapper(d, logit_mask=keep))
        direct = keras.ops.convert_to_numpy(wrapper.strategy_layer(d, logit_mask=keep))
        np.testing.assert_array_equal(got, direct)
        assert np.all(got[~keep] == 0.0)
        np.testing.assert_allclose(got.sum(axis=-1), 1.0, atol=1e-6)
        # and it differs from the unmasked call, so the mask reached the strategy
        assert np.max(np.abs(got - keras.ops.convert_to_numpy(wrapper(d)))) > 1e-3

    def test_harmax_logit_mask_parity_with_keras_softmax_on_the_log_distances(self) -> None:
        d = np.abs(np.random.default_rng(4).standard_normal((3, 6))).astype("float32") + 0.05
        keep = np.array([[1, 1, 1, 0, 0, 0]] * 3, bool)
        got = keras.ops.convert_to_numpy(
            ProbabilityOutput("harmax", type_config={"n": 2.0})(d, logit_mask=keep)
        )
        expected = keras.ops.convert_to_numpy(
            keras.layers.Softmax()((-2.0 * np.log(d)).astype("float32"), mask=keep)
        )
        np.testing.assert_allclose(got, expected, atol=1e-6)

    @pytest.mark.parametrize("spelling", ["softmax", "ssmax", "scalable_softmax"])
    def test_softmax_and_ssmax_zero_the_masked_positions(self, spelling) -> None:
        layer = ProbabilityOutput(spelling)
        x = np.random.default_rng(1).standard_normal((3, 6)).astype("float32")
        keep = np.array([[1, 1, 1, 0, 0, 0]] * 3, bool)
        out = keras.ops.convert_to_numpy(layer(x, logit_mask=keep))
        assert np.all(out[:, 3:] == 0.0)
        np.testing.assert_allclose(out.sum(axis=-1), 1.0, atol=1e-6)


class TestProbabilityOutputKerasMask:
    """An implicit Keras mask is carried to the output and never read as a per-logit mask."""

    @pytest.mark.parametrize("spelling", ["softmax", "ssmax", "sparsemax", "threshmax", "adaptive",
                                          "harmax", "sigsoftmax", "square_root_simplex"])
    def test_the_mask_is_carried_unchanged(self, spelling) -> None:
        ids, masked = masked_embedding()
        out = ProbabilityOutput(spelling)(masked)
        np.testing.assert_array_equal(keras.ops.convert_to_numpy(out._keras_mask), ids != 0)

    def test_a_mask_over_the_routed_axis_is_dropped_like_the_routing_layer_does(self) -> None:
        """The routing delegate decides: ``axis=1`` on ``(B, T, C)`` reaches the mask's axes."""
        _, masked = masked_embedding()
        layer = ProbabilityOutput("routing", type_config={"output_dim": 4, "axis": 1})
        assert getattr(layer(masked), "_keras_mask", None) is None
        inside = ProbabilityOutput("routing", type_config={"output_dim": 4})
        assert getattr(inside(masked), "_keras_mask", None) is not None



class TestTheSymbolicDtypeIsTheDtypeCallReturns:
    """The dtype a graph declares for a ``ProbabilityOutput`` is the one ``call`` returns.

    Review finding 5: under ``mixed_float16`` the routing strategies return float32 (leaf
    masses underflow in float16, ``_result_dtype`` of the routing layer) but the wrapper
    declared float16, so ``prob:routing`` printed ``out=float32 sym=float16``. The wrapper
    now asks the strategy layer, which owns the fork.
    """

    @staticmethod
    def _layer(canonical: str, policy: str) -> ProbabilityOutput:
        config = {"output_dim": 12} if "routing" in canonical else None
        return ProbabilityOutput(canonical, type_config=config, dtype=policy)

    @pytest.mark.parametrize("policy", ["float32", "mixed_float16", "mixed_bfloat16", "float64"])
    @pytest.mark.parametrize("canonical", sorted(PROBABILITY_STRATEGIES))
    def test_symbolic_and_eager_dtypes_agree(self, canonical, policy) -> None:
        layer = self._layer(canonical, policy)
        symbolic = layer(keras.Input((16,)))
        x = np.random.default_rng(0).standard_normal((3, 16)).astype("float32")
        eager = self._layer(canonical, policy)(x)
        assert symbolic.dtype == eager.dtype, (
            canonical, policy, symbolic.dtype, eager.dtype
        )

    @pytest.mark.parametrize("int_dtype", ["int32", "int64", "uint8", "bool"])
    @pytest.mark.parametrize("policy", ["float32", "mixed_float16", "mixed_bfloat16", "float64"])
    @pytest.mark.parametrize("canonical", sorted(PROBABILITY_STRATEGIES))
    def test_symbolic_and_eager_dtypes_agree_for_an_integer_input(
            self, canonical, policy, int_dtype
    ) -> None:
        """Review pass 2: an integer input is promoted by ``call``, so the graph declares the float.

        The routing strategies declared the integer dtype symbolically (48 mismatches over
        the routing layer and the two routing strategies, four integer dtypes, three
        policies) while ``call`` returned the promoted float.
        """
        x = (np.arange(48).reshape(3, 16) % 5).astype(int_dtype)
        eager = self._layer(canonical, policy)(x)
        symbolic = self._layer(canonical, policy)(keras.Input((16,), dtype=int_dtype))
        assert symbolic.dtype == eager.dtype, (
            canonical, policy, int_dtype, symbolic.dtype, eager.dtype
        )
        inputs = keras.Input((16,), dtype=int_dtype)
        model = keras.Model(inputs, self._layer(canonical, policy)(inputs))
        assert model(x).dtype == eager.dtype

    @pytest.mark.parametrize("canonical", ["routing_probabilities", "hierarchical_routing"])
    def test_the_routing_strategies_declare_float32_under_mixed_float16(self, canonical) -> None:
        symbolic = self._layer(canonical, "mixed_float16")(keras.Input((16,)))
        assert symbolic.dtype == "float32"


# ---------------------------------------------------------------------
# A layer's free mixing weight: `free_weight_normalizer` in `__init__`,
# `add_free_weight` in `build` -- plan-2026-12-17T024929-19412a61, step 1.
# ---------------------------------------------------------------------


class _MixingOwner(PublicAutoName, keras.layers.Layer):
    """The smallest owner of a free mixing weight.

    ``call`` returns what the normalizer returns, NOT cast to the compute dtype, so a
    test sees the dtype the normalizer computed in. It also records the dtype in
    which the owner read the weight.
    """

    def __init__(
            self,
            shape=(3,),
            probability_type="softmax",
            coordinate_radius=2.0,
            initializer="ones",
            regularizer=None,
            **kwargs,
    ):
        super().__init__(**kwargs)
        self.weight_shape = tuple(shape)
        self.initializer = initializer
        self.regularizer = regularizer
        self.probability_type, self.coordinate_radius, self.normalizer = (
            free_weight_normalizer(
                self, probability_type, coordinate_radius, name="normalizer"
            )
        )
        self.read_dtype = None

    def build(self, input_shape):
        self.mixing = add_free_weight(
            self,
            name="mixing",
            shape=self.weight_shape,
            initializer=self.initializer,
            probability_type=self.probability_type,
            coordinate_radius=self.coordinate_radius,
            regularizer=self.regularizer,
        )
        self.normalizer.build(self.mixing.shape)
        super().build(input_shape)

    def call(self, inputs):
        self.read_dtype = dtype_name(keras.ops.convert_to_tensor(self.mixing).dtype)
        return self.normalizer(self.mixing)

    def get_config(self):
        config = super().get_config()
        config.update({
            "shape": list(self.weight_shape),
            "probability_type": self.probability_type,
            "coordinate_radius": self.coordinate_radius,
        })
        return config


#: The owner ignores its input; a call only needs some float tensor.
_ANY_INPUT = np.zeros((1, 1), dtype="float32")

_TYPE_MESSAGE = "probability_type must be 'softmax' or 'square_root_simplex'"


class TestFreeWeightNormalizerArguments:
    """What ``free_weight_normalizer`` accepts, and what it refuses by name."""

    def test_the_accepted_types_are_the_two_measured_maps(self) -> None:
        assert FREE_WEIGHT_PROBABILITY_TYPES == ("softmax", "square_root_simplex")

    @pytest.mark.parametrize("probability_type", ["softmax", "square_root_simplex"])
    def test_an_accepted_type_gets_a_normalizer_of_that_type(self, probability_type) -> None:
        kind, radius, normalizer = free_weight_normalizer(
            keras.layers.Layer(), probability_type, 2, name="mixing_normalizer"
        )
        assert kind == probability_type
        assert radius == 2.0 and type(radius) is float
        assert type(normalizer) is ProbabilityOutput
        assert normalizer.probability_type == probability_type
        assert normalizer.name == "mixing_normalizer"
        assert normalizer.type_config == {}

    @pytest.mark.parametrize("probability_type", [
        "sparsemax", "sigsoftmax", "harmax", "routing", "hierarchical_routing",
        "ssmax", "square_root", "Softmax", "SQUARE_ROOT_SIMPLEX", "",
    ])
    def test_any_other_string_is_refused_by_name(self, probability_type) -> None:
        """``ProbabilityOutput`` itself builds from most of these (other strategies,
        aliases, other letter cases), so the refusal has to be the helper's own."""
        with pytest.raises(ActivationArgumentError) as raised:
            _MixingOwner(probability_type=probability_type)
        assert str(raised.value) == (
            f"_MixingOwner: {_TYPE_MESSAGE}, got {probability_type!r}."
        )
        assert not isinstance(raised.value, TypeError)

    @pytest.mark.parametrize("probability_type", [None, 7, ("softmax",)])
    def test_a_type_that_is_not_a_string_is_a_type_error(self, probability_type) -> None:
        with pytest.raises(ActivationArgumentTypeError, match=f"_MixingOwner: {_TYPE_MESSAGE}"):
            _MixingOwner(probability_type=probability_type)

    @pytest.mark.parametrize(
        "radius", [0.0, -2.0, float("nan"), float("inf"), float("-inf")]
    )
    def test_a_radius_that_is_not_finite_and_positive_is_refused(self, radius) -> None:
        with pytest.raises(
                ActivationArgumentError,
                match=r"^_MixingOwner: coordinate_radius must be (finite|positive), got",
        ):
            _MixingOwner(probability_type="square_root_simplex", coordinate_radius=radius)

    @pytest.mark.parametrize("radius", [True, "2.0", None])
    def test_a_radius_that_is_not_a_number_is_a_type_error(self, radius) -> None:
        with pytest.raises(
                ActivationArgumentTypeError,
                match=r"^_MixingOwner: coordinate_radius must be a real number",
        ):
            _MixingOwner(probability_type="square_root_simplex", coordinate_radius=radius)

    @pytest.mark.parametrize("radius", [1.0, 3.0, 2.000001])
    def test_softmax_refuses_a_radius_it_would_never_read(self, radius) -> None:
        with pytest.raises(
                ActivationArgumentError,
                match=r"^_MixingOwner: coordinate_radius=.* is not read under "
                      r"probability_type='softmax'",
        ):
            _MixingOwner(probability_type="softmax", coordinate_radius=radius)

    @pytest.mark.parametrize(
        "radius, expected", [(3, 3.0), (0.5, 0.5), (np.float32(4.0), 4.0)]
    )
    def test_square_root_takes_any_finite_positive_radius(self, radius, expected) -> None:
        owner = _MixingOwner(probability_type="square_root_simplex", coordinate_radius=radius)
        assert owner.coordinate_radius == expected
        assert type(owner.coordinate_radius) is float

    def test_the_messages_use_the_owners_names_for_the_arguments(self) -> None:
        owner = keras.layers.Layer()
        names = {
            "name": "coupling_normalizer",
            "type_argument": "coupling_probability_type",
            "radius_argument": "coupling_coordinate_radius",
        }
        with pytest.raises(ActivationArgumentError, match="^Layer: coupling_probability_type must be"):
            free_weight_normalizer(owner, "sparsemax", 2.0, **names)
        with pytest.raises(ActivationArgumentError, match="^Layer: coupling_coordinate_radius must be positive"):
            free_weight_normalizer(owner, "square_root_simplex", -1.0, **names)
        with pytest.raises(
                ActivationArgumentError,
                match=r"^Layer: coupling_coordinate_radius=3.0 is not read under "
                      r"coupling_probability_type='softmax'\. Pass "
                      r"coupling_probability_type='square_root_simplex' or leave "
                      r"coupling_coordinate_radius at 2.0\.$",
        ):
            free_weight_normalizer(owner, "softmax", 3.0, **names)


class TestAddFreeWeight:
    """The weight ``add_free_weight`` creates under each type."""

    def test_softmax_is_a_plain_trainable_weight_holding_the_logits(self) -> None:
        logits = np.array([0.3, -1.2, 2.5], dtype="float32")
        owner = _MixingOwner(initializer=keras.initializers.Constant(logits))
        owner.build((None, 1))

        weight = owner.mixing
        assert [id(v) for v in owner.trainable_weights] == [id(weight)]
        assert weight.name == "mixing"
        assert weight.constraint is None
        np.testing.assert_array_equal(weight.numpy(), logits)

    def test_square_root_is_held_on_the_sphere_of_the_given_radius(self) -> None:
        owner = _MixingOwner(
            shape=(4, 3), probability_type="square_root_simplex", coordinate_radius=3.0
        )
        owner.build((None, 1))

        weight = owner.mixing
        assert [id(v) for v in owner.trainable_weights] == [id(weight)]
        assert weight.name == "mixing"
        assert type(weight.constraint) is SphereConstraint
        assert weight.constraint.radius == 3.0 and weight.constraint.axis == -1
        np.testing.assert_allclose(
            np.linalg.norm(weight.numpy(), axis=-1), 3.0, atol=1e-6, rtol=0
        )

    @pytest.mark.parametrize(
        "probability_type, read_dtype",
        [("softmax", "float16"), ("square_root_simplex", "float32")],
    )
    def test_only_the_coordinates_are_created_without_autocast(
            self, probability_type, read_dtype
    ) -> None:
        """A mixed_float16 owner reads logits as float16 and coordinates as float32."""
        owner = _MixingOwner(probability_type=probability_type, dtype="mixed_float16")
        owner(_ANY_INPUT)
        assert dtype_name(owner.mixing.dtype) == "float32"
        assert owner.read_dtype == read_dtype

    @pytest.mark.parametrize("radius", [2.0, 0.5])
    @pytest.mark.parametrize("make_initializer", [
        pytest.param(
            lambda: keras.initializers.Constant(
                np.array([[0.3, -1.2, 2.5, 0.0], [1.5, 1.5, -3.0, 0.7]], dtype="float32")
            ),
            id="constant",
        ),
        pytest.param(
            lambda: keras.initializers.RandomNormal(stddev=1.5, seed=5), id="seeded-normal"
        ),
        pytest.param(lambda: "ones", id="name"),
    ])
    def test_both_types_start_at_the_softmax_of_the_logits_initializer(
            self, make_initializer, radius
    ) -> None:
        shape = (2, 4)
        logits_owner = _MixingOwner(shape=shape, initializer=make_initializer())
        coordinates_owner = _MixingOwner(
            shape=shape,
            probability_type="square_root_simplex",
            coordinate_radius=radius,
            initializer=make_initializer(),
        )
        from_logits = keras.ops.convert_to_numpy(logits_owner(_ANY_INPUT))
        from_coordinates = keras.ops.convert_to_numpy(coordinates_owner(_ANY_INPUT))

        z = logits_owner.mixing.numpy().astype("float64")
        expected = np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)
        np.testing.assert_allclose(from_logits, expected, atol=1e-6, rtol=0)
        np.testing.assert_allclose(from_coordinates, expected, atol=1e-6, rtol=0)

        u = coordinates_owner.mixing.numpy().astype("float64")
        np.testing.assert_allclose(u, radius * np.sqrt(expected), atol=1e-6, rtol=0)

    def test_a_row_is_back_on_the_sphere_after_an_optimizer_step(self) -> None:
        import tensorflow as tf

        owner = _MixingOwner(
            shape=(4, 3),
            probability_type="square_root_simplex",
            coordinate_radius=3.0,
            initializer=keras.initializers.RandomNormal(seed=7),
        )
        owner(_ANY_INPUT)
        before = owner.mixing.numpy().copy()
        with tf.GradientTape() as tape:
            loss = keras.ops.sum(owner(_ANY_INPUT)[:, 0])
        gradients = tape.gradient(loss, [owner.mixing.value])
        keras.optimizers.SGD(learning_rate=5.0).apply(gradients, [owner.mixing])

        after = owner.mixing.numpy()
        assert np.abs(after - before).max() > 0.05, "the step did not move the weight"
        np.testing.assert_allclose(np.linalg.norm(after, axis=-1), 3.0, atol=1e-5, rtol=0)

    @pytest.mark.parametrize(
        "probability_type, penalty",
        # L2(0.5) of three logits of 1, and of three coordinates on the sphere of radius 2.
        [("softmax", 1.5), ("square_root_simplex", 2.0)],
    )
    def test_the_regularizer_is_attached_as_given(self, probability_type, penalty) -> None:
        owner = _MixingOwner(
            probability_type=probability_type, regularizer=keras.regularizers.L2(0.5)
        )
        owner.build((None, 1))
        assert len(owner.losses) == 1
        np.testing.assert_allclose(float(owner.losses[0]), penalty, atol=1e-5, rtol=0)

    @pytest.mark.parametrize(
        "probability_type, error",
        [
            ("sparsemax", ActivationArgumentError),
            ("Square_Root_Simplex", ActivationArgumentError),
            (None, ActivationArgumentTypeError),
        ],
    )
    def test_an_unknown_type_is_refused_and_creates_no_weight(
            self, probability_type, error
    ) -> None:
        owner = keras.layers.Layer()
        with pytest.raises(error, match=f"Layer: {_TYPE_MESSAGE}"):
            add_free_weight(
                owner,
                name="mixing",
                shape=(3,),
                initializer="ones",
                probability_type=probability_type,
                coordinate_radius=2.0,
            )
        assert owner.weights == []


class TestFreeWeightDtype:
    """Where the map runs under each dtype policy (D-003)."""

    @pytest.mark.parametrize(
        "policy", ["float32", "mixed_float16", "mixed_bfloat16", "float64"]
    )
    def test_the_softmax_normalizer_has_the_owners_policy(self, policy) -> None:
        owner = _MixingOwner(probability_type="softmax", dtype=policy)
        assert owner.normalizer.dtype_policy.name == policy
        assert owner.normalizer.strategy_layer.compute_dtype == owner.compute_dtype

    @pytest.mark.parametrize("policy, expected", [
        ("float32", "float32"),
        ("mixed_float16", "float32"),
        ("mixed_bfloat16", "float32"),
        ("float64", "float64"),
    ])
    def test_the_square_root_normalizer_has_the_owners_variable_dtype(
            self, policy, expected
    ) -> None:
        owner = _MixingOwner(probability_type="square_root_simplex", dtype=policy)
        assert owner.normalizer.compute_dtype == expected
        assert owner.normalizer.strategy_layer.compute_dtype == expected

    def test_mixed_float16_coordinates_are_not_cast_to_float16_before_the_map(self) -> None:
        coordinates = np.array([1.0001, 1.0])
        assert coordinates.astype("float16").tolist() == [1.0, 1.0], (
            "premise: a float16 cast erases the difference, so it would read as [0.5, 0.5]"
        )
        reference = coordinates ** 2 / np.sum(coordinates ** 2)

        owner = _MixingOwner(
            shape=(2,), probability_type="square_root_simplex", dtype="mixed_float16"
        )
        owner(_ANY_INPUT)
        owner.mixing.assign(coordinates.astype("float32"))
        p = keras.ops.convert_to_numpy(owner(_ANY_INPUT))

        np.testing.assert_allclose(p.astype("float64"), reference, atol=1e-6, rtol=0)
        assert p.dtype == np.float32
        assert owner.compute_dtype == "float16"
        assert owner.read_dtype == "float32"

    @pytest.mark.parametrize("policy", ["float32", "mixed_float16"])
    def test_the_softmax_is_bit_equal_to_ops_softmax_on_the_autocast_weight(
            self, policy
    ) -> None:
        owner = _MixingOwner(shape=(8, 64), dtype=policy)
        owner(_ANY_INPUT)
        owner.mixing.assign(
            np.random.default_rng(9).normal(scale=3.0, size=(8, 64)).astype("float32")
        )
        p = keras.ops.convert_to_numpy(owner(_ANY_INPUT))
        expected = keras.ops.convert_to_numpy(keras.ops.softmax(
            keras.ops.cast(owner.mixing.value, owner.compute_dtype), axis=-1
        ))
        assert p.dtype == expected.dtype
        np.testing.assert_array_equal(p, expected)

    def test_a_reloaded_mixed_float16_owner_still_maps_in_float32(self, tmp_path) -> None:
        inputs = keras.Input((1,))
        owner = _MixingOwner(
            shape=(2,), probability_type="square_root_simplex", dtype="mixed_float16"
        )
        model = keras.Model(inputs, owner(inputs))
        owner.mixing.assign(np.array([1.0001, 1.0], dtype="float32"))
        before = keras.ops.convert_to_numpy(owner(_ANY_INPUT))

        path = os.path.join(str(tmp_path), "owner.keras")
        model.save(path)
        loaded = keras.saving.load_model(path, custom_objects={"_MixingOwner": _MixingOwner})
        reloaded = next(x for x in loaded.layers if isinstance(x, _MixingOwner))

        after = keras.ops.convert_to_numpy(reloaded(_ANY_INPUT))
        assert after.dtype == np.float32
        np.testing.assert_array_equal(after, before)
        assert type(reloaded.mixing.constraint) is SphereConstraint
