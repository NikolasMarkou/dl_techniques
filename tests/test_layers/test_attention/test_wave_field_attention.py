"""Test suite for WaveFieldAttention layer (V3.6).

Covers initialization, build, output shapes, forward pass, attention_mask,
query modulation, serialization, gradient flow, and edge cases.
"""

import inspect
import pytest
import numpy as np
import tensorflow as tf
import keras
import re
import tempfile
import os

from dl_techniques.constraints.sphere_constraint import SphereConstraint
from dl_techniques.layers.activations.common import (
    ActivationArgumentError,
    ActivationArgumentTypeError,
)
from dl_techniques.layers.attention.common import validate_logit_probability_type
from dl_techniques.layers.attention.factory import create_attention_layer
from dl_techniques.layers.attention.wave_field_attention import WaveFieldAttention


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


class TestWaveFieldAttention:
    """Test suite for WaveFieldAttention layer."""

    @pytest.fixture
    def input_tensor(self):
        return tf.random.normal([2, 10, 64])

    @pytest.fixture
    def layer_instance(self):
        return WaveFieldAttention(dim=64, num_heads=8)

    @pytest.fixture
    def different_configs(self):
        return [
            {"dim": 32, "num_heads": 4},
            {"dim": 128, "num_heads": 8, "dropout_rate": 0.1},
            {"dim": 256, "num_heads": 16, "use_bias": True, "field_size": 256},
            {"dim": 512, "num_heads": 8, "dropout_rate": 0.2, "max_seq_len": 256},
        ]

    # ==================== Initialization Tests ====================

    def test_initialization_defaults(self):
        layer = WaveFieldAttention(dim=64, num_heads=8)

        assert layer.dim == 64
        assert layer.num_heads == 8
        assert layer.head_dim == 8
        assert layer.field_size == 512
        assert layer.max_seq_len == 128
        assert layer.dropout_rate == 0.0
        assert layer.use_bias is True
        assert layer.gate_bias_init == 2.0
        assert layer.coupling_noise_stddev == 0.01
        assert layer.kernel_regularizer is None
        assert layer.bias_regularizer is None

    def test_initialization_custom(self):
        custom_regularizer = keras.regularizers.L2(1e-4)

        layer = WaveFieldAttention(
            dim=128,
            num_heads=16,
            field_size=1024,
            max_seq_len=256,
            dropout_rate=0.1,
            use_bias=False,
            gate_bias_init=3.0,
            coupling_noise_stddev=0.05,
            kernel_initializer="he_normal",
            kernel_regularizer=custom_regularizer,
        )

        assert layer.dim == 128
        assert layer.num_heads == 16
        assert layer.head_dim == 8
        assert layer.field_size == 1024
        assert layer.max_seq_len == 256
        assert layer.dropout_rate == 0.1
        assert layer.use_bias is False
        assert layer.gate_bias_init == 3.0
        assert layer.coupling_noise_stddev == 0.05
        assert isinstance(layer.kernel_initializer, keras.initializers.HeNormal)
        assert layer.kernel_regularizer == custom_regularizer

    def test_invalid_dim_not_divisible(self):
        with pytest.raises(ValueError, match="dim \\(63\\) must be divisible by num_heads \\(8\\)"):
            WaveFieldAttention(dim=63, num_heads=8)

    def test_invalid_dim_negative(self):
        with pytest.raises(ValueError, match="dim must be positive, got -64"):
            WaveFieldAttention(dim=-64, num_heads=8)

    def test_invalid_num_heads_negative(self):
        with pytest.raises(ValueError, match="num_heads must be positive, got -8"):
            WaveFieldAttention(dim=64, num_heads=-8)

    def test_invalid_dropout_rate(self):
        with pytest.raises(ValueError, match="dropout_rate must be in"):
            WaveFieldAttention(dim=64, num_heads=8, dropout_rate=1.5)

    def test_invalid_field_size(self):
        with pytest.raises(ValueError, match="field_size must be > 1"):
            WaveFieldAttention(dim=64, num_heads=8, field_size=1)

    def test_invalid_max_seq_len(self):
        with pytest.raises(ValueError, match="max_seq_len must be positive"):
            WaveFieldAttention(dim=64, num_heads=8, max_seq_len=0)

    # ==================== Build Process Tests ====================

    def test_build_process(self, input_tensor):
        layer = WaveFieldAttention(dim=64, num_heads=8)
        layer(input_tensor)
        assert layer.built is True

    def test_build_input_shape_validation_2d(self):
        layer = WaveFieldAttention(dim=64, num_heads=8)
        with pytest.raises(ValueError, match="Expected 3-D input"):
            layer.build((32, 64))

    def test_build_input_shape_validation_dim_mismatch(self):
        layer = WaveFieldAttention(dim=64, num_heads=8)
        with pytest.raises(ValueError, match="Last dim .* must match dim"):
            layer.build((None, 10, 32))

    def test_explicit_build(self, input_tensor):
        layer = WaveFieldAttention(dim=64, num_heads=8)
        layer.build(input_tensor.shape)
        assert layer.built is True

    def test_wave_parameters_created(self, input_tensor):
        layer = WaveFieldAttention(dim=64, num_heads=8)
        layer.build(input_tensor.shape)

        assert layer.wave_frequency.shape == (8,)
        assert layer.wave_damping.shape == (8,)
        assert layer.wave_phase.shape == (8,)
        assert layer.field_coupling.shape == (8, 8)

    def test_wave_parameter_initial_values(self):
        num_heads = 4
        layer = WaveFieldAttention(dim=32, num_heads=num_heads)
        layer.build((None, 10, 32))

        freq = keras.ops.convert_to_numpy(layer.wave_frequency)
        damp = keras.ops.convert_to_numpy(layer.wave_damping)
        phase = keras.ops.convert_to_numpy(layer.wave_phase)

        expected_freq = np.linspace(0.3, 4.0, num_heads)
        expected_damp = np.linspace(-3.0, 0.5, num_heads)
        expected_phase = np.linspace(0, np.pi, num_heads)

        np.testing.assert_allclose(freq, expected_freq, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(damp, expected_damp, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(phase, expected_phase, rtol=1e-5, atol=1e-5)

    def test_coupling_noise_applied(self):
        """Coupling init should be identity + noise, not exact identity."""
        num_heads = 4
        layer = WaveFieldAttention(
            dim=32, num_heads=num_heads, coupling_noise_stddev=0.05,
        )
        layer.build((None, 10, 32))

        coupling = keras.ops.convert_to_numpy(layer.field_coupling)
        eye = np.eye(num_heads)

        # Should be close to identity but not exact
        diff = np.abs(coupling - eye)
        assert np.max(diff) > 1e-6, "Coupling noise should perturb away from exact identity"
        np.testing.assert_allclose(
            coupling, eye, atol=0.3,
            err_msg="Coupling should remain close to identity with small noise",
        )

    def test_coupling_noise_zero_gives_identity(self):
        """With stddev=0, coupling should be exact identity."""
        num_heads = 4
        layer = WaveFieldAttention(
            dim=32, num_heads=num_heads, coupling_noise_stddev=0.0,
        )
        layer.build((None, 10, 32))

        coupling = keras.ops.convert_to_numpy(layer.field_coupling)
        np.testing.assert_allclose(coupling, np.eye(num_heads), rtol=1e-6, atol=1e-6)

    # ==================== Output Shape Tests ====================

    def test_output_shapes(self, different_configs):
        for config in different_configs:
            layer = WaveFieldAttention(**config)
            for seq_len in [5, 20, 50]:
                input_shape = (2, seq_len, config["dim"])
                input_tensor = tf.random.normal(input_shape)
                output = layer(input_tensor)
                assert output.shape == input_shape
                assert layer.compute_output_shape(input_shape) == input_shape

    def test_batch_size_flexibility(self):
        layer = WaveFieldAttention(dim=64, num_heads=8)
        for batch_size in [1, 4, 16]:
            input_tensor = tf.random.normal([batch_size, 10, 64])
            output = layer(input_tensor)
            assert output.shape == (batch_size, 10, 64)

    # ==================== Forward Pass Tests ====================

    def test_forward_pass_basic(self, input_tensor):
        layer = WaveFieldAttention(dim=64, num_heads=8)
        output = layer(input_tensor)

        assert not tf.reduce_any(tf.math.is_nan(output))
        assert not tf.reduce_any(tf.math.is_inf(output))
        assert output.shape == input_tensor.shape

    def test_forward_pass_deterministic(self):
        layer = WaveFieldAttention(dim=64, num_heads=8, dropout_rate=0.0)
        input_tensor = tf.ones([1, 5, 64])

        output1 = layer(input_tensor, training=False)
        output2 = layer(input_tensor, training=False)

        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(output1),
            keras.ops.convert_to_numpy(output2),
            rtol=1e-6, atol=1e-6,
        )

    def test_training_mode_differences(self, input_tensor):
        layer = WaveFieldAttention(dim=64, num_heads=8, dropout_rate=0.5)
        layer(input_tensor, training=False)

        outputs_train = [layer(input_tensor, training=True) for _ in range(5)]
        output_inference = layer(input_tensor, training=False)

        any_different = any(
            not tf.reduce_all(tf.equal(ot, output_inference))
            for ot in outputs_train
        )
        assert any_different, "Training mode with dropout should produce different outputs"

    # ==================== Attention Mask Tests ====================

    def test_attention_mask_shape_accepted(self):
        """Layer accepts (B, N) float attention_mask."""
        layer = WaveFieldAttention(dim=32, num_heads=4)
        x = tf.random.normal([2, 10, 32])
        mask = tf.ones([2, 10])
        output = layer(x, attention_mask=mask)
        assert output.shape == (2, 10, 32)

    def test_attention_mask_zeros_padded_output(self):
        """Padded positions (mask=0) should produce zero output."""
        layer = WaveFieldAttention(dim=32, num_heads=4, dropout_rate=0.0)
        x = tf.random.normal([1, 8, 32])

        mask = tf.constant([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
        output = layer(x, attention_mask=mask, training=False)
        output_np = keras.ops.convert_to_numpy(output)

        # Padded positions (indices 4-7) must be exactly zero
        np.testing.assert_array_equal(
            output_np[0, 4:, :], 0.0,
            err_msg="Padded positions should be zeroed by attention_mask",
        )

    def test_attention_mask_valid_positions_nonzero(self):
        """Valid positions (mask=1) with nonzero input should produce nonzero output."""
        layer = WaveFieldAttention(dim=32, num_heads=4, dropout_rate=0.0)
        x = tf.ones([1, 8, 32])

        mask = tf.constant([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
        output = layer(x, attention_mask=mask, training=False)
        output_np = keras.ops.convert_to_numpy(output)

        valid_norm = np.linalg.norm(output_np[0, :4, :])
        assert valid_norm > 1e-6, "Valid positions should have nonzero output"

    def test_attention_mask_none_equivalent_to_all_ones(self):
        """No mask should behave identically to all-ones mask."""
        layer = WaveFieldAttention(dim=32, num_heads=4, dropout_rate=0.0)
        x = tf.random.normal([2, 6, 32])

        out_none = layer(x, attention_mask=None, training=False)
        out_ones = layer(x, attention_mask=tf.ones([2, 6]), training=False)

        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(out_none),
            keras.ops.convert_to_numpy(out_ones),
            rtol=1e-6, atol=1e-6,
        )

    def test_attention_mask_all_zeros_gives_zero_output(self):
        """All-zero mask should produce zero output."""
        layer = WaveFieldAttention(dim=32, num_heads=4, dropout_rate=0.0)
        x = tf.random.normal([1, 5, 32])
        mask = tf.zeros([1, 5])

        output = layer(x, attention_mask=mask, training=False)
        output_np = keras.ops.convert_to_numpy(output)
        np.testing.assert_array_equal(output_np, 0.0)

    def test_attention_mask_gradient_flow(self):
        """Gradients should flow through masked forward pass."""
        layer = WaveFieldAttention(dim=32, num_heads=4)
        x = tf.Variable(tf.random.normal([2, 8, 32]))
        mask = tf.constant([
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ])

        with tf.GradientTape() as tape:
            output = layer(x, attention_mask=mask)
            loss = tf.reduce_mean(tf.square(output))

        grads = tape.gradient(loss, layer.trainable_variables)
        assert all(g is not None for g in grads)

    # ==================== Query Modulation Tests ====================

    def test_query_modulation_affects_output(self):
        """Output should differ when Q projection weights change.

        We verify Q is wired in by perturbing the Q slice of qkv_proj
        weights and checking that output changes.
        """
        layer = WaveFieldAttention(dim=32, num_heads=4, dropout_rate=0.0)
        x = tf.ones([1, 5, 32])
        out_before = keras.ops.convert_to_numpy(layer(x, training=False))

        # Perturb only the Q slice of qkv_proj kernel (first dim columns)
        kernel = layer.qkv_proj.kernel  # (32, 96) for dim=32
        kernel_np = keras.ops.convert_to_numpy(kernel)
        kernel_np[:, :32] += 1.0  # perturb Q columns only
        layer.qkv_proj.kernel.assign(kernel_np)

        out_after = keras.ops.convert_to_numpy(layer(x, training=False))

        assert not np.allclose(out_before, out_after, atol=1e-6), (
            "Perturbing Q weights should change output (Q is used for gather modulation)"
        )

    def test_query_gradient_nonzero(self):
        """Gradients should flow into the Q slice of qkv_proj weights."""
        layer = WaveFieldAttention(dim=32, num_heads=4)
        x = tf.random.normal([2, 8, 32])

        with tf.GradientTape() as tape:
            output = layer(x)
            loss = tf.reduce_mean(tf.square(output))

        grad = tape.gradient(loss, layer.qkv_proj.kernel)
        grad_np = keras.ops.convert_to_numpy(grad)

        # Q slice is first 32 columns
        q_grad = grad_np[:, :32]
        assert np.any(np.abs(q_grad) > 1e-10), (
            "Gradient through Q slice of qkv_proj should be nonzero"
        )

    # ==================== Field Position Tests ====================

    def test_field_positions_absolute(self):
        layer = WaveFieldAttention(dim=32, num_heads=4, field_size=512, max_seq_len=128)
        layer.build((None, 10, 32))

        pos_short = layer._compute_field_positions(5)
        pos_long = layer._compute_field_positions(10)

        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(pos_short),
            keras.ops.convert_to_numpy(pos_long[:5]),
            rtol=1e-6, atol=1e-6,
        )

    def test_field_positions_clamped(self):
        # DECISION plan_2026-05-07_47199c68/D-003 — field positions now clip
        # to G-1 (was G-2). The previous bound wasted the last field cell;
        # bilinear interpolation in _build_scatter_gather_matrices clamps
        # idx_lo at G-2 so idx_hi = G-1 stays in-bounds.
        layer = WaveFieldAttention(dim=32, num_heads=4, field_size=64, max_seq_len=32)
        layer.build((None, 10, 32))

        pos = keras.ops.convert_to_numpy(layer._compute_field_positions(100))
        assert np.all(pos >= 0.0)
        assert np.all(pos <= 63.0)

    def test_field_stride_computation(self):
        layer = WaveFieldAttention(dim=32, num_heads=4, field_size=512, max_seq_len=128)
        expected_stride = (512 - 1) / (128 - 1)
        np.testing.assert_allclose(layer._field_stride, expected_stride, rtol=1e-6)

    # ==================== Scatter / Gather Tests ====================

    def test_scatter_gather_matrices_shapes(self):
        layer = WaveFieldAttention(dim=32, num_heads=4, field_size=64, max_seq_len=32)
        layer.build((None, 10, 32))

        field_pos = layer._compute_field_positions(10)
        scatter_mat, gather_mat = layer._build_scatter_gather_matrices(field_pos)

        assert scatter_mat.shape == (64, 10)
        assert gather_mat.shape == (10, 64)

    def test_scatter_gather_transpose_relation(self):
        layer = WaveFieldAttention(dim=32, num_heads=4, field_size=64, max_seq_len=32)
        layer.build((None, 10, 32))

        field_pos = layer._compute_field_positions(7)
        scatter_mat, gather_mat = layer._build_scatter_gather_matrices(field_pos)

        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(scatter_mat),
            keras.ops.convert_to_numpy(keras.ops.transpose(gather_mat)),
            rtol=1e-6, atol=1e-6,
        )

    def test_scatter_matrix_column_sums(self):
        layer = WaveFieldAttention(dim=32, num_heads=4, field_size=64, max_seq_len=32)
        layer.build((None, 10, 32))

        field_pos = layer._compute_field_positions(10)
        scatter_mat, _ = layer._build_scatter_gather_matrices(field_pos)

        col_sums = keras.ops.convert_to_numpy(keras.ops.sum(scatter_mat, axis=0))
        np.testing.assert_allclose(col_sums, np.ones(10), rtol=1e-6, atol=1e-6)

    # ==================== Wave Kernel Tests ====================

    def test_wave_kernel_fft_shape(self):
        field_size = 64
        num_heads = 4
        layer = WaveFieldAttention(dim=32, num_heads=num_heads, field_size=field_size)
        layer.build((None, 10, 32))

        kernel_fft = layer._build_wave_kernels_fft()

        assert isinstance(kernel_fft, tuple)
        assert len(kernel_fft) == 2
        assert kernel_fft[0].shape == (num_heads, field_size + 1)
        assert kernel_fft[1].shape == (num_heads, field_size + 1)

    def test_wave_convolve_output_shape(self):
        field_size = 64
        num_heads = 4
        head_dim = 8
        layer = WaveFieldAttention(dim=32, num_heads=num_heads, field_size=field_size)
        layer.build((None, 10, 32))

        field = tf.random.normal([2, num_heads, field_size, head_dim])
        kernel_fft = layer._build_wave_kernels_fft()
        convolved = layer._wave_convolve(field, kernel_fft)

        assert convolved.shape == (2, num_heads, field_size, head_dim)

    def test_wave_convolve_no_nan(self):
        layer = WaveFieldAttention(dim=64, num_heads=8, field_size=128)
        layer.build((None, 10, 64))

        field = tf.random.normal([2, 8, 128, 8])
        kernel_fft = layer._build_wave_kernels_fft()
        convolved = layer._wave_convolve(field, kernel_fft)

        assert not tf.reduce_any(tf.math.is_nan(convolved))
        assert not tf.reduce_any(tf.math.is_inf(convolved))

    # ==================== Field Coupling Tests ====================

    def test_field_coupling_output_shape(self):
        layer = WaveFieldAttention(dim=64, num_heads=8, field_size=128)
        layer.build((None, 10, 64))

        field = tf.random.normal([2, 8, 128, 8])
        coupled = layer._apply_field_coupling(field)

        assert coupled.shape == field.shape

    def test_field_coupling_near_identity_init(self):
        """With small noise, coupling should approximately preserve input."""
        layer = WaveFieldAttention(
            dim=32, num_heads=4, field_size=64, coupling_noise_stddev=0.001,
        )
        layer.build((None, 10, 32))

        field = tf.random.normal([2, 4, 64, 8])
        coupled = layer._apply_field_coupling(field)

        field_np = keras.ops.convert_to_numpy(field)
        coupled_np = keras.ops.convert_to_numpy(coupled)

        for h in range(4):
            corr = np.corrcoef(field_np[0, h].flatten(), coupled_np[0, h].flatten())[0, 1]
            assert corr > 0.5, f"Head {h} coupling correlation too low: {corr}"

    # ==================== Serialization Tests ====================

    def test_serialization_config_completeness(self):
        layer = WaveFieldAttention(
            dim=256,
            num_heads=16,
            field_size=1024,
            max_seq_len=256,
            dropout_rate=0.2,
            use_bias=False,
            gate_bias_init=3.0,
            coupling_noise_stddev=0.05,
            kernel_initializer="he_normal",
            kernel_regularizer=keras.regularizers.L2(1e-4),
            bias_regularizer=keras.regularizers.L1(1e-5),
        )

        config = layer.get_config()

        required_keys = [
            "dim", "num_heads", "field_size", "max_seq_len",
            "dropout_rate", "use_bias", "gate_bias_init",
            "coupling_noise_stddev", "kernel_initializer",
            "bias_initializer", "kernel_regularizer", "bias_regularizer",
        ]
        for key in required_keys:
            assert key in config, f"Missing key {key} in config"

        assert config["dim"] == 256
        assert config["num_heads"] == 16
        assert config["field_size"] == 1024
        assert config["max_seq_len"] == 256
        assert config["dropout_rate"] == 0.2
        assert config["use_bias"] is False
        assert config["gate_bias_init"] == 3.0
        assert config["coupling_noise_stddev"] == 0.05

    def test_layer_recreation_from_config(self):
        original = WaveFieldAttention(
            dim=128,
            num_heads=8,
            field_size=256,
            max_seq_len=64,
            dropout_rate=0.1,
            use_bias=False,
            gate_bias_init=1.5,
            coupling_noise_stddev=0.02,
        )

        config = original.get_config()
        recreated = WaveFieldAttention.from_config(config)

        assert recreated.dim == original.dim
        assert recreated.num_heads == original.num_heads
        assert recreated.field_size == original.field_size
        assert recreated.max_seq_len == original.max_seq_len
        assert recreated.dropout_rate == original.dropout_rate
        assert recreated.use_bias == original.use_bias
        assert recreated.gate_bias_init == original.gate_bias_init
        assert recreated.coupling_noise_stddev == original.coupling_noise_stddev

    def test_serialization_with_build(self, input_tensor):
        original = WaveFieldAttention(dim=64, num_heads=8, dropout_rate=0.1, use_bias=True)
        original(input_tensor)

        config = original.get_config()
        recreated = WaveFieldAttention.from_config(config)
        recreated(input_tensor)

        assert len(recreated.weights) == len(original.weights)

    # ==================== Model Integration Tests ====================

    def test_model_integration(self, input_tensor):
        inputs = keras.Input(shape=input_tensor.shape[1:])
        x = WaveFieldAttention(dim=64, num_heads=8)(inputs)
        x = keras.layers.LayerNormalization()(x)
        x = keras.layers.GlobalAveragePooling1D()(x)
        outputs = keras.layers.Dense(10)(x)

        model = keras.Model(inputs=inputs, outputs=outputs)
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")

        y_pred = model(input_tensor, training=False)
        assert y_pred.shape == (input_tensor.shape[0], 10)

    def test_model_integration_with_mask(self):
        """Model should accept attention_mask via layer call."""
        layer = WaveFieldAttention(dim=32, num_heads=4)
        x = tf.random.normal([2, 10, 32])
        mask = tf.constant([
            [1.0] * 7 + [0.0] * 3,
            [1.0] * 5 + [0.0] * 5,
        ])

        output = layer(x, attention_mask=mask)
        assert output.shape == (2, 10, 32)

        # Verify masked positions are zero per batch element
        out_np = keras.ops.convert_to_numpy(output)
        np.testing.assert_array_equal(out_np[0, 7:, :], 0.0)
        np.testing.assert_array_equal(out_np[1, 5:, :], 0.0)

    # ==================== Model Save/Load Tests ====================

    def test_model_save_load(self, input_tensor):
        inputs = keras.Input(shape=input_tensor.shape[1:])
        x = WaveFieldAttention(dim=64, num_heads=8, name="wave_field_attn")(inputs)
        x = keras.layers.GlobalAveragePooling1D()(x)
        outputs = keras.layers.Dense(10)(x)

        model = keras.Model(inputs=inputs, outputs=outputs)
        original_prediction = model.predict(input_tensor, verbose=0)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "model.keras")
            model.save(model_path)

            loaded_model = keras.models.load_model(
                model_path,
                custom_objects={"WaveFieldAttention": WaveFieldAttention},
            )

            loaded_prediction = loaded_model.predict(input_tensor, verbose=0)

            np.testing.assert_allclose(
                original_prediction, loaded_prediction,
                rtol=1e-5, atol=1e-5,
            )

            assert isinstance(
                loaded_model.get_layer("wave_field_attn"),
                WaveFieldAttention,
            )

    # ==================== Gradient Flow Tests ====================

    def test_gradient_flow(self, input_tensor):
        layer = WaveFieldAttention(dim=64, num_heads=8)

        with tf.GradientTape() as tape:
            inputs = tf.Variable(input_tensor)
            outputs = layer(inputs)
            loss = tf.reduce_mean(tf.square(outputs))

        grads = tape.gradient(loss, layer.trainable_variables)
        assert all(g is not None for g in grads)
        assert all(tf.reduce_any(g != 0) for g in grads)

    def test_gradient_flow_wave_params(self, input_tensor):
        layer = WaveFieldAttention(dim=64, num_heads=8)

        with tf.GradientTape() as tape:
            outputs = layer(input_tensor)
            loss = tf.reduce_mean(tf.square(outputs))

        wave_vars = [
            layer.wave_frequency,
            layer.wave_damping,
            layer.wave_phase,
            layer.field_coupling,
        ]
        grads = tape.gradient(loss, wave_vars)

        for var, grad in zip(wave_vars, grads):
            assert grad is not None, f"Gradient for {var.name} should not be None"
            assert tf.reduce_any(grad != 0), f"Gradient for {var.name} should have nonzero values"

    # ==================== Edge Case Tests ====================

    def test_numerical_stability(self):
        layer = WaveFieldAttention(dim=64, num_heads=8)

        test_cases = [
            ("zeros", tf.zeros((2, 10, 64))),
            ("tiny", tf.ones((2, 10, 64)) * 1e-10),
            ("large", tf.ones((2, 10, 64)) * 1e3),
            ("random_large", tf.random.normal((2, 10, 64)) * 10),
        ]

        for name, test_input in test_cases:
            output = layer(test_input)
            assert not tf.reduce_any(tf.math.is_nan(output)), f"NaN for '{name}'"
            assert not tf.reduce_any(tf.math.is_inf(output)), f"Inf for '{name}'"

    def test_single_sequence_length(self):
        layer = WaveFieldAttention(dim=64, num_heads=8)
        output = layer(tf.random.normal([2, 1, 64]))
        assert output.shape == (2, 1, 64)
        assert not tf.reduce_any(tf.math.is_nan(output))

    def test_large_sequence_length(self):
        layer = WaveFieldAttention(dim=64, num_heads=8, max_seq_len=512)
        output = layer(tf.random.normal([1, 500, 64]))
        assert output.shape == (1, 500, 64)
        assert not tf.reduce_any(tf.math.is_nan(output))

    def test_sequence_exceeds_max_seq_len(self):
        layer = WaveFieldAttention(dim=32, num_heads=4, field_size=64, max_seq_len=10)
        output = layer(tf.random.normal([1, 20, 32]))
        assert output.shape == (1, 20, 32)
        assert not tf.reduce_any(tf.math.is_nan(output))

    @pytest.mark.parametrize("policy", ["mixed_float16", "mixed_bfloat16"])
    def test_mixed_precision_end_to_end(self, policy):
        # DECISION plan_2026-05-07_a73304d4/D-001 — locks in mixed-precision
        # support added in V3.7. Regression guard against losing the casts
        # of scatter/gather matrices, kernel build, and field coupling.
        prev = keras.mixed_precision.global_policy()
        try:
            keras.mixed_precision.set_global_policy(policy)
            layer = WaveFieldAttention(dim=32, num_heads=4)
            output = layer(tf.random.normal([2, 10, 32]))
            assert output.shape == (2, 10, 32)
            assert not tf.reduce_any(tf.math.is_nan(output))
            assert not tf.reduce_any(tf.math.is_inf(output))
            expected_dtype = "float16" if policy == "mixed_float16" else "bfloat16"
            assert output.dtype.name == expected_dtype
        finally:
            keras.mixed_precision.set_global_policy(prev)

    def test_single_head(self):
        layer = WaveFieldAttention(dim=64, num_heads=1)
        output = layer(tf.random.normal([2, 10, 64]))
        assert output.shape == (2, 10, 64)
        assert not tf.reduce_any(tf.math.is_nan(output))

    # ==================== Configuration Variation Tests ====================

    def test_different_head_counts(self):
        dim = 64
        x = tf.random.normal([2, 10, dim])
        for num_heads in [1, 2, 4, 8, 16]:
            if dim % num_heads == 0:
                output = WaveFieldAttention(dim=dim, num_heads=num_heads)(x)
                assert output.shape == x.shape
                assert not tf.reduce_any(tf.math.is_nan(output))

    def test_different_field_sizes(self):
        x = tf.random.normal([2, 10, 32])
        for field_size in [32, 64, 128, 512]:
            output = WaveFieldAttention(dim=32, num_heads=4, field_size=field_size)(x)
            assert output.shape == x.shape
            assert not tf.reduce_any(tf.math.is_nan(output))

    def test_gate_bias_effect(self):
        x = tf.ones([1, 5, 32])

        layer_open = WaveFieldAttention(dim=32, num_heads=4, gate_bias_init=10.0)
        out_open = layer_open(x)

        layer_closed = WaveFieldAttention(dim=32, num_heads=4, gate_bias_init=-10.0)
        out_closed = layer_closed(x)

        open_norm = float(tf.reduce_mean(tf.abs(out_open)))
        closed_norm = float(tf.reduce_mean(tf.abs(out_closed)))

        assert open_norm > closed_norm, (
            f"Open gate norm ({open_norm}) should exceed closed gate norm ({closed_norm})"
        )

    def test_dropout_creates_layer_when_nonzero(self):
        assert WaveFieldAttention(dim=32, num_heads=4, dropout_rate=0.0).dropout_layer is None

        layer = WaveFieldAttention(dim=32, num_heads=4, dropout_rate=0.1)
        assert isinstance(layer.dropout_layer, keras.layers.Dropout)

    # ==================== Sublayer Structure Tests ====================

    def test_sublayer_existence(self, input_tensor):
        layer = WaveFieldAttention(dim=64, num_heads=8)
        layer(input_tensor)

        assert isinstance(layer.qkv_proj, keras.layers.Dense)
        assert isinstance(layer.output_proj, keras.layers.Dense)
        assert isinstance(layer.gate_proj, keras.layers.Dense)

    def test_qkv_projection_output_units(self, input_tensor):
        layer = WaveFieldAttention(dim=64, num_heads=8)
        layer(input_tensor)
        assert layer.qkv_proj.units == 3 * 64

    def test_trainable_variable_count(self, input_tensor):
        layer = WaveFieldAttention(dim=64, num_heads=8, dropout_rate=0.0)
        layer(input_tensor)

        # qkv_proj: kernel + bias = 2
        # output_proj: kernel + bias = 2
        # gate_proj: kernel + bias = 2
        # wave_frequency, wave_damping, wave_phase = 3
        # field_coupling = 1
        # Total = 10
        assert len(layer.trainable_variables) == 10

    def test_trainable_variable_count_no_bias(self, input_tensor):
        layer = WaveFieldAttention(dim=64, num_heads=8, use_bias=False, dropout_rate=0.0)
        layer(input_tensor)

        # qkv_proj: kernel = 1
        # output_proj: kernel = 1
        # gate_proj: always has bias = 2
        # wave params = 3, coupling = 1
        # Total = 8
        assert len(layer.trainable_variables) == 8

    # ==================== Consistency Tests ====================

    def test_different_seq_lengths_same_weights(self):
        layer = WaveFieldAttention(dim=32, num_heads=4, dropout_rate=0.0)
        layer(tf.random.normal([1, 10, 32]))

        out_short = layer(tf.ones([1, 5, 32]), training=False)
        out_long = layer(tf.ones([1, 20, 32]), training=False)

        assert not tf.reduce_any(tf.math.is_nan(out_short))
        assert not tf.reduce_any(tf.math.is_nan(out_long))


# How WaveFieldAttention turns its head-coupling weight into probabilities
# (plan-2026-12-17T024929-19412a61, step 3).

_SQUARE_ROOT = "square_root_simplex"
# Signed, not symmetric and far from uniform: a softmax read, a column-wise read and
# a read that keeps the sign each give another matrix.
_COORDINATES = np.array([
    [-1.5, 0.25, 0.5, -0.75],
    [0.1, 1.2, -0.3, 0.6],
    [0.9, -0.2, 0.05, 1.7],
    [-0.4, 0.8, 1.1, -0.15],
], dtype=np.float32)


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    """Softmax of each row, in float64."""
    z = np.asarray(logits, dtype=np.float64)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _square_root_rows(coordinates: np.ndarray) -> np.ndarray:
    """``u**2 / sum(u**2)`` of each row, in float64."""
    squares = np.asarray(coordinates, dtype=np.float64) ** 2
    return squares / squares.sum(axis=-1, keepdims=True)


def _coupling_matrix(layer: WaveFieldAttention) -> np.ndarray:
    """The matrix a built ``layer`` mixes its heads with.

    The probe field is 1 at (head k, cell k) and 0 elsewhere, so the mixed field
    at (head h, cell k) is ``coupling[h, k]``.
    """
    heads = layer.num_heads
    probe = np.eye(heads, dtype=np.float32).reshape(1, heads, heads, 1)
    mixed = layer._apply_field_coupling(keras.ops.convert_to_tensor(probe))
    return keras.ops.convert_to_numpy(mixed).reshape(heads, heads)


class TestWaveFieldCouplingProbabilityType:
    """``coupling_probability_type`` and ``coupling_coordinate_radius``."""

    @staticmethod
    def _built(**kwargs) -> WaveFieldAttention:
        layer = WaveFieldAttention(
            dim=32, num_heads=4, field_size=16, max_seq_len=8, **kwargs
        )
        layer.build((None, 8, 32))
        return layer

    def test_the_default_is_softmax_over_unconstrained_logits(self):
        layer = self._built()
        assert layer.coupling_probability_type == "softmax"
        assert layer.coupling_coordinate_radius == 2.0
        assert layer.field_coupling.constraint is None
        layer.field_coupling.assign(_COORDINATES)
        np.testing.assert_allclose(
            _coupling_matrix(layer), _softmax_rows(_COORDINATES), atol=1e-6, rtol=0,
        )

    def test_the_weight_is_read_as_square_root_coordinates(self):
        layer = self._built(coupling_probability_type=_SQUARE_ROOT)
        layer.field_coupling.assign(_COORDINATES)
        np.testing.assert_allclose(
            _coupling_matrix(layer), _square_root_rows(_COORDINATES), atol=1e-6, rtol=0,
        )

    def test_the_coupling_weight_is_not_under_the_score_rule(self):
        """``square_root_simplex`` is refused for scores and accepted here (D-005)."""
        with pytest.raises(ValueError, match="not supported"):
            validate_logit_probability_type(_SQUARE_ROOT, "WaveFieldAttention")

        parameters = inspect.signature(WaveFieldAttention.__init__).parameters
        assert "coupling_probability_type" in parameters
        assert "probability_type" not in parameters
        layer = self._built(coupling_probability_type=_SQUARE_ROOT)
        assert layer.coupling_normalizer.probability_type == _SQUARE_ROOT

    @pytest.mark.parametrize("kwargs, error, message", [
        pytest.param(
            {"coupling_probability_type": "sparsemax"}, ActivationArgumentError,
            "WaveFieldAttention: coupling_probability_type must be 'softmax' or "
            "'square_root_simplex', got 'sparsemax'.",
            id="sparsemax",
        ),
        pytest.param(
            {"coupling_probability_type": "routing"}, ActivationArgumentError,
            "WaveFieldAttention: coupling_probability_type must be 'softmax' or "
            "'square_root_simplex', got 'routing'.",
            id="routing",
        ),
        pytest.param(
            {"coupling_probability_type": "Square_Root_Simplex"}, ActivationArgumentError,
            "WaveFieldAttention: coupling_probability_type must be 'softmax' or "
            "'square_root_simplex', got 'Square_Root_Simplex'.",
            id="other-letter-case",
        ),
        pytest.param(
            {"coupling_probability_type": None}, ActivationArgumentTypeError,
            "WaveFieldAttention: coupling_probability_type must be 'softmax' or "
            "'square_root_simplex', got None.",
            id="not-a-string",
        ),
        pytest.param(
            {"coupling_probability_type": _SQUARE_ROOT, "coupling_coordinate_radius": 0.0},
            ActivationArgumentError,
            "WaveFieldAttention: coupling_coordinate_radius must be positive, got 0.0",
            id="zero-radius",
        ),
        pytest.param(
            {"coupling_probability_type": _SQUARE_ROOT, "coupling_coordinate_radius": -2.0},
            ActivationArgumentError,
            "WaveFieldAttention: coupling_coordinate_radius must be positive, got -2.0",
            id="negative-radius",
        ),
        pytest.param(
            {"coupling_probability_type": _SQUARE_ROOT,
             "coupling_coordinate_radius": float("inf")},
            ActivationArgumentError,
            "WaveFieldAttention: coupling_coordinate_radius must be finite, got inf",
            id="infinite-radius",
        ),
        pytest.param(
            {"coupling_probability_type": _SQUARE_ROOT,
             "coupling_coordinate_radius": float("nan")},
            ActivationArgumentError,
            "WaveFieldAttention: coupling_coordinate_radius must be finite, got nan",
            id="nan-radius",
        ),
        pytest.param(
            {"coupling_probability_type": _SQUARE_ROOT, "coupling_coordinate_radius": True},
            ActivationArgumentTypeError,
            "WaveFieldAttention: coupling_coordinate_radius must be a real number",
            id="bool-radius",
        ),
        pytest.param(
            {"coupling_coordinate_radius": 3.0}, ActivationArgumentError,
            "WaveFieldAttention: coupling_coordinate_radius=3.0 is not read under "
            "coupling_probability_type='softmax'.",
            id="radius-under-softmax",
        ),
    ])
    def test_a_bad_coupling_argument_is_refused_by_name(self, kwargs, error, message):
        with pytest.raises(error, match=re.escape(message)):
            WaveFieldAttention(dim=32, num_heads=4, **kwargs)

    @pytest.mark.parametrize("radius", [2.0, 0.5])
    def test_both_types_start_at_the_same_probabilities(self, radius):
        # Wide noise, so the matrix is far from the noiseless one and the draw matters.
        shared = {"coupling_seed": 7, "coupling_noise_stddev": 0.5}
        logits = self._built(**shared).field_coupling.numpy()
        expected = _softmax_rows(logits)
        assert np.abs(expected - _square_root_rows(logits)).max() > 0.1, (
            "premise: the same numbers read as coordinates give another matrix"
        )

        layer = self._built(
            coupling_probability_type=_SQUARE_ROOT, coupling_coordinate_radius=radius, **shared
        )
        np.testing.assert_allclose(_coupling_matrix(layer), expected, atol=1e-6, rtol=0)
        np.testing.assert_allclose(
            np.linalg.norm(layer.field_coupling.numpy(), axis=-1), radius, atol=1e-6, rtol=0,
        )

    @pytest.mark.parametrize("make_optimizer", [
        pytest.param(lambda: keras.optimizers.SGD(learning_rate=5.0), id="sgd"),
        pytest.param(
            lambda: keras.optimizers.AdamW(learning_rate=0.3, weight_decay=0.5), id="adamw"
        ),
    ])
    def test_every_row_is_back_on_the_sphere_after_an_optimizer_step(self, make_optimizer):
        keras.utils.set_random_seed(11)
        layer = self._built(
            coupling_probability_type=_SQUARE_ROOT, coupling_coordinate_radius=3.0,
            coupling_seed=7,
        )
        x = np.random.default_rng(5).normal(size=(2, 8, 32)).astype("float32")
        before = layer.field_coupling.numpy().copy()
        np.testing.assert_allclose(np.linalg.norm(before, axis=-1), 3.0, atol=1e-6, rtol=0)

        with tf.GradientTape() as tape:
            loss = tf.reduce_sum(tf.square(layer(x)))
        gradients = tape.gradient(loss, [layer.field_coupling.value])
        make_optimizer().apply(gradients, [layer.field_coupling])

        after = layer.field_coupling.numpy()
        assert np.abs(after - before).max() > 0.01, "the step did not move the weight"
        np.testing.assert_allclose(np.linalg.norm(after, axis=-1), 3.0, atol=1e-5, rtol=0)

    def test_weight_decay_does_not_act_on_the_coupling_probabilities(self):
        def decay_once(layer: WaveFieldAttention) -> float:
            """One AdamW step with a zero gradient, so only the decay acts."""
            before = _coupling_matrix(layer)
            keras.optimizers.AdamW(learning_rate=0.5, weight_decay=1.0).apply(
                [tf.zeros((4, 4))], [layer.field_coupling]
            )
            return np.abs(_coupling_matrix(layer) - before).max()

        moved = decay_once(self._built(coupling_seed=7))
        assert moved > 0.02, "premise: this decay moves the coupling of softmax logits"

        layer = self._built(coupling_probability_type=_SQUARE_ROOT, coupling_seed=7)
        coordinates = layer.field_coupling.numpy().copy()
        assert decay_once(layer) < 1e-6
        # The decay halves the coordinates; the sphere projection puts them back.
        np.testing.assert_allclose(
            layer.field_coupling.numpy(), coordinates, atol=1e-6, rtol=0,
        )

    def test_mixed_float16_maps_the_coordinates_in_float32(self, mixed_float16_policy):
        directions = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float32)
        tiny = directions * np.float32(1e-9)
        assert (tiny.astype(np.float16) == 0).all(), (
            "premise: a float16 cast erases these coordinates, and zeros read as uniform"
        )
        x = np.random.default_rng(3).normal(size=(2, 6, 8)).astype("float32")

        keras.utils.set_random_seed(3)
        layer = WaveFieldAttention(
            dim=8, num_heads=2, field_size=16, max_seq_len=6,
            coupling_probability_type=_SQUARE_ROOT,
        )
        layer(x)
        assert layer.dtype_policy.name == "mixed_float16"
        assert layer.qkv_proj.dtype_policy.name == "mixed_float16"
        assert layer.field_coupling.dtype == "float32"

        def forward(coordinates: np.ndarray) -> np.ndarray:
            layer.field_coupling.assign(coordinates)
            output = keras.ops.convert_to_numpy(layer(x))
            assert output.dtype == np.float16
            assert np.isfinite(output).all()
            return output.astype(np.float64)

        expected = forward(directions)
        uniform = forward(np.ones((2, 2), dtype=np.float32))
        effect = np.abs(expected - uniform).max()
        assert effect > 0.05, "premise: the output depends on the coupling matrix"
        # The same directions at a scale float16 cannot hold: the map is scale invariant.
        np.testing.assert_allclose(forward(tiny), expected, atol=effect / 50, rtol=0)

    def test_a_save_and_load_keeps_the_type_the_radius_and_the_output(self, tmp_path):
        inputs = keras.Input(shape=(8, 32))
        layer = WaveFieldAttention(
            dim=32, num_heads=4, field_size=16, max_seq_len=8,
            coupling_probability_type=_SQUARE_ROOT, coupling_coordinate_radius=3.0,
            name="wave",
        )
        model = keras.Model(inputs, layer(inputs))
        layer.field_coupling.assign(_COORDINATES)
        x = np.random.default_rng(9).normal(size=(2, 8, 32)).astype("float32")
        before = keras.ops.convert_to_numpy(model(x))

        path = str(tmp_path / "wave_field_square_root.keras")
        model.save(path)
        loaded = keras.models.load_model(path)
        reloaded = loaded.get_layer("wave")

        assert reloaded.coupling_probability_type == _SQUARE_ROOT
        assert reloaded.coupling_coordinate_radius == 3.0
        assert type(reloaded.field_coupling.constraint) is SphereConstraint
        assert reloaded.field_coupling.constraint.radius == 3.0
        np.testing.assert_allclose(
            _coupling_matrix(reloaded), _square_root_rows(_COORDINATES), atol=1e-6, rtol=0,
        )
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(loaded(x)), before, atol=1e-6, rtol=0,
        )

    def test_the_factory_reaches_the_square_root_weight(self):
        layer = create_attention_layer(
            "wave_field", dim=32, num_heads=4, field_size=16, max_seq_len=8,
            coupling_probability_type=_SQUARE_ROOT, coupling_coordinate_radius=3.0,
        )
        layer.build((None, 8, 32))
        assert type(layer.field_coupling.constraint) is SphereConstraint
        assert layer.field_coupling.constraint.radius == 3.0
        layer.field_coupling.assign(_COORDINATES)
        np.testing.assert_allclose(
            _coupling_matrix(layer), _square_root_rows(_COORDINATES), atol=1e-6, rtol=0,
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])