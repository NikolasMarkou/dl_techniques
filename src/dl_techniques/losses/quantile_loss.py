"""
Quantile loss, also known as the pinball loss.

This loss function facilitates quantile regression, a technique that
shifts the modeling objective from predicting a single point estimate (like
the conditional mean in MSE-based regression) to predicting a specific
conditional quantile of the target distribution. This is the cornerstone
of probabilistic forecasting, as it allows a model to quantify uncertainty.
By training a model on multiple quantiles (e.g., 0.1, 0.5, 0.9), one can
construct prediction intervals that provide a range of likely outcomes.

Architecturally, quantile loss enables a standard neural network to
output a distribution's characteristics rather than just its central
tendency. It achieves this by introducing an asymmetric penalty that is
minimized, in expectation, when the model's output corresponds to the
desired quantile of the true conditional distribution.

Foundational Mathematics
------------------------
The quantile loss is an asymmetric function that penalizes over- and
under-predictions differently, with the asymmetry controlled by the target
quantile `q`. For a given prediction error `e = y_true - y_pred`, the loss
`L_q(e)` is defined as:

         | q * e                if e >= 0  (underprediction)
L_q(e) = |
         | (1 - q) * (-e)       if e < 0   (overprediction)

The intuition behind this "pinball loss" is as follows:
-   If the target quantile `q` is 0.9, the loss for underpredicting (`e > 0`)
    is weighted by `0.9`, while the loss for overpredicting (`e < 0`) is
    weighted by `1 - 0.9 = 0.1`. The model is therefore penalized much more
    heavily for being too low than for being too high. To minimize its
    expected loss, the network learns to output a value that is greater
    than the true value 90% of the time, which is the definition of the
    90th percentile.
-   If `q = 0.5`, the weights for under- and over-prediction are both 0.5,
    making the loss symmetric: `L_0.5(e) = 0.5 * |e|`. Minimizing this is
    equivalent to minimizing the Mean Absolute Error (MAE), which is known
    to yield the conditional median.

This mechanism provides a robust and elegant way to train a deterministic
model to produce probabilistic forecasts.

References
----------
The foundational work on quantile regression was introduced by:
-   Koenker, R., & Bassett, G. (1978). "Regression Quantiles".
    *Econometrica*.
"""

import keras
from typing import List

import numpy as np

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.losses.quantile_loss")
class MQLoss(keras.losses.Loss):
    """Mean Quantile Loss for probabilistic forecasting.

    This loss function is used for quantile regression, allowing a model to
    predict conditional quantiles and produce prediction intervals.

    Args:
        quantile: The quantile to be predicted, a float between 0 and 1.
        name: Name for the loss function.
        **kwargs: Additional keyword arguments.
    """

    def __init__(
        self,
        quantile: float = 0.5,
        name: str = "mq_loss",
        **kwargs
    ):
        if not 0 < quantile < 1:
            raise ValueError("The quantile must be strictly between 0 and 1.")
        super().__init__(name=name, **kwargs)
        self.quantile = quantile

    def call(self, y_true: keras.KerasTensor, y_pred: keras.KerasTensor) -> keras.KerasTensor:
        """Compute quantile loss.

        Args:
            y_true: Ground truth values.
            y_pred: The predicted values. Shape: (batch_size, ...).

        Returns:
            Per-sample pinball loss with shape (batch_size,), averaged over every
            non-batch axis. Keras' reduction recovers the scalar this used to
            return; keeping the batch axis is what lets ``sample_weight`` and
            ``reduction=`` select rows.
        """
        y_true = keras.ops.cast(y_true, y_pred.dtype)

        # Calculate the error
        error = y_true - y_pred

        # Calculate the quantile loss
        loss = keras.ops.maximum(self.quantile * error, (self.quantile - 1) * error)

        # Average every axis EXCEPT the batch axis. Reducing to a scalar here would
        # make `sample_weight` multiply a scalar, charging every row the batch
        # aggregate. Every row holds the same element count, so the mean of this
        # vector equals the old all-axes mean exactly.
        non_batch_axes = tuple(range(1, len(loss.shape)))
        if non_batch_axes:
            loss = keras.ops.mean(loss, axis=non_batch_axes)
        return loss

    def get_config(self) -> dict:
        """Get loss configuration."""
        config = super().get_config()
        config.update({
            'quantile': self.quantile,
        })
        return config

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.losses.quantile_loss")
class QuantileLoss(keras.losses.Loss):
    """
    Vectorized Mean Quantile Loss for probabilistic forecasting.

    This loss function correctly handles multi-quantile predictions. It computes
    the pinball loss for each predicted quantile in a broadcasted, vectorized
    manner, which is highly efficient.

    When ``normalize=True``, the pinball loss for each sample is divided by
    the mean absolute value of that sample's target. This yields the
    **Normalized Quantile Loss**, which is scale-invariant: samples at
    different magnitudes contribute equally to the gradient, preventing
    large-scale series from dominating training.

    Mathematically, per sample *i*:

        NQL_i = mean_over(t, q)[ pinball_q(y_i,t, ŷ_i,t,q) ] / mean_over(t)[ |y_i,t| ]

    This is standard practice in the M-competition and DeepAR literature.

    Args:
        quantiles: A list of floats, the quantiles to be predicted.
        normalize: If True, divide each sample's loss by the mean absolute
            value of its target, making the loss scale-invariant.
            Defaults to False.
        name: Name for the loss function.
        **kwargs: Additional keyword arguments.
    """

    def __init__(
        self,
        quantiles: List[float],
        normalize: bool = False,
        name: str = "quantile_loss",
        **kwargs
    ):
        super().__init__(name=name, **kwargs)
        if not all(0 < q < 1 for q in quantiles):
            raise ValueError("All quantiles must be strictly between 0 and 1.")

        self.normalize = normalize

        # DECISION plan-2026-11-11T131349-13b28b37/D-029: `get_config` used to
        # read the quantiles back out of the float32 tensor below, so
        # [0.1, 0.5, 0.9] was emitted as [0.10000000149011612, 0.5,
        # 0.8999999761581421]. Keep the Python floats as the source of truth and
        # derive the tensor from them; do NOT serialize the tensor.
        self.quantiles = [float(q) for q in quantiles]

        # Store quantiles as a NumPy array to avoid binding a backend tensor to
        # the active FuncGraph at construction time (see losses/AGENTS.md graph
        # safety rule). Converted to a tensor inside `call()`.
        self._quantiles_numpy = np.array(
            self.quantiles, dtype=keras.config.floatx()
        ).reshape(1, 1, len(self.quantiles))

    def call(self, y_true: keras.KerasTensor, y_pred: keras.KerasTensor) -> keras.KerasTensor:
        """
        Compute vectorized quantile loss.

        Args:
            y_true: Ground truth values. Shape: (batch_size, horizon).
            y_pred: The predicted quantile values. Shape: (batch_size, horizon, num_quantiles).

        Returns:
            Per-sample loss with shape (batch_size,) -- the mean of the pinball
            loss across quantiles and time steps for each batch item. Keras'
            reduction recovers the scalar this used to return; keeping the batch
            axis is what lets ``sample_weight`` and ``reduction=`` select rows.
        """
        y_true = keras.ops.cast(y_true, y_pred.dtype)

        # Expand y_true to be broadcastable with y_pred's shape (batch, horizon, quantiles)
        # y_true is (batch, horizon) -> y_true_expanded becomes (batch, horizon, 1)
        y_true_expanded = keras.ops.expand_dims(y_true, axis=-1)

        # Calculate error. Broadcasting handles the shape difference.
        # (batch, horizon, 1) - (batch, horizon, num_quantiles)
        # error shape: (batch, horizon, num_quantiles)
        error = y_true_expanded - y_pred

        # Calculate pinball loss using vectorized operations.
        # Broadcasting self._quantiles_numpy against error.
        # self._quantiles_numpy shape: (1, 1, num_quantiles)
        quantiles_tensor = keras.ops.convert_to_tensor(self._quantiles_numpy)
        loss = keras.ops.maximum(
            quantiles_tensor * error,
            (quantiles_tensor - 1) * error
        )

        if self.normalize:
            # Per-sample scale: mean absolute value of the target across the horizon
            # Shape: (batch, 1, 1) for broadcasting against (batch, horizon, quantiles)
            scale = keras.ops.mean(keras.ops.abs(y_true), axis=-1, keepdims=True)
            scale = keras.ops.expand_dims(scale, axis=-1)
            # Floor at 1.0: series with mean(|y|) < 1 use unnormalized loss,
            # series with mean(|y|) > 1 get scale-normalized loss.
            # A very low floor (e.g. 1e-7) causes near-zero amplitude series
            # to produce catastrophically large normalized losses.
            scale = keras.ops.maximum(scale, 1.0)
            loss = loss / scale

        # Mean over the horizon and quantile axes ONLY, keeping the batch axis.
        # Reducing to a scalar here would make `sample_weight` multiply a scalar,
        # charging every row the batch aggregate. Each row holds the same
        # horizon*num_quantiles element count, so the mean of this vector equals
        # the old all-axes mean exactly -- including under `normalize=True`, whose
        # `scale` is already per-sample.
        return keras.ops.mean(loss, axis=(1, 2))

    def get_config(self) -> dict:
        """Get loss configuration for serialization."""
        config = super().get_config()
        config.update({
            'quantiles': list(self.quantiles),
            'normalize': self.normalize,
        })
        return config

# ---------------------------------------------------------------------