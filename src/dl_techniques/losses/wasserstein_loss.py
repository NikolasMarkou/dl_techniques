"""Wasserstein loss functions for GANs.

This module implements various Wasserstein loss functions commonly used in
Wasserstein GANs (WGANs) and WGAN-GP (Wasserstein GAN with Gradient Penalty).
These losses are based on the Wasserstein distance (also known as Earth Mover's
Distance) which provides more stable training dynamics compared to traditional
GAN losses.

Overview
--------
Wasserstein GANs replace the traditional minimax loss with the Wasserstein distance,
which measures the minimum cost of transporting mass to transform one distribution
into another. This approach addresses several issues with traditional GANs:

1. **Mode collapse**: Wasserstein distance provides meaningful gradients even when
   distributions have non-overlapping support.
2. **Training stability**: The loss correlates with sample quality, providing better
   training signals.
3. **Vanishing gradients**: Wasserstein distance doesn't saturate like traditional
   GAN losses.

Theory
------
The Wasserstein-1 distance between two distributions P_r (real) and P_g (generated) is:

.. math::
    W(P_r, P_g) = \\inf_{\\gamma \\in \\Pi(P_r, P_g)} \\mathbb{E}_{(x,y) \\sim \\gamma}[||x - y||]

Where Π(P_r, P_g) is the set of all joint distributions with marginals P_r and P_g.

By the Kantorovich-Rubinstein duality, this can be expressed as:

.. math::
    W(P_r, P_g) = \\sup_{||f||_L \\leq 1} \\mathbb{E}_{x \\sim P_r}[f(x)] - \\mathbb{E}_{x \\sim P_g}[f(x)]

Where f is any 1-Lipschitz function.

Classes
-------
WassersteinLoss
    Basic Wasserstein loss for training WGAN critic and generator.

WassersteinGradientPenaltyLoss
    Wasserstein loss with gradient penalty (WGAN-GP) for improved stability.

WassersteinDivergence
    Wasserstein divergence loss for general distribution matching tasks.

Functions
---------
compute_gradient_penalty
    Computes gradient penalty term for WGAN-GP training.

create_wgan_losses
    Factory function to create basic WGAN critic and generator losses.

create_wgan_gp_losses
    Factory function to create WGAN-GP critic and generator losses.

Implementation Details
----------------------

**Critic Loss (Discriminator)**:
The critic is trained to maximize the Wasserstein distance:

.. math::
    L_{critic} = \\mathbb{E}_{x \\sim P_{fake}}[D(x)] - \\mathbb{E}_{x \\sim P_{real}}[D(x)]

**Generator Loss**:
The generator is trained to minimize the Wasserstein distance:

.. math::
    L_{generator} = -\\mathbb{E}_{x \\sim P_{fake}}[D(x)]

**Gradient Penalty (WGAN-GP)**:
To enforce the Lipschitz constraint without weight clipping, WGAN-GP adds a gradient
penalty term:

.. math::
    L_{GP} = \\lambda \\mathbb{E}_{\\hat{x} \\sim P_{\\hat{x}}}[(||\\nabla_{\\hat{x}} D(\\hat{x})||_2 - 1)^2]

Where :math:`\\hat{x}` is sampled uniformly along straight lines between real and fake samples.

Usage Examples
--------------

**Basic WGAN Training**:

.. code-block:: python

    import keras
    from dl_techniques.losses.wasserstein_loss import create_wgan_losses

    # Create losses
    critic_loss, generator_loss = create_wgan_losses()

    # Compile models
    critic.compile(optimizer='rmsprop', loss=critic_loss)
    generator.compile(optimizer='rmsprop', loss=generator_loss)

    # Training loop with weight clipping
    for batch in dataset:
        # Train critic
        real_labels = tf.ones((batch_size,))
        fake_labels = tf.zeros((batch_size,))

        critic_loss_real = critic.train_on_batch(real_batch, real_labels)
        critic_loss_fake = critic.train_on_batch(fake_batch, fake_labels)

        # Clip weights to enforce Lipschitz constraint
        for layer in critic.layers:
            weights = layer.get_weights()
            weights = [tf.clip_by_value(w, -0.01, 0.01) for w in weights]
            layer.set_weights(weights)

        # Train generator
        generator.train_on_batch(noise, fake_labels)

**WGAN-GP Training**:

.. code-block:: python

    # Create losses
    critic_loss, generator_loss = create_wgan_gp_losses(lambda_gp=10.0)

    # Custom training step with gradient penalty
    @tf.function
    def train_critic_step(real_batch, fake_batch):
        with tf.GradientTape() as tape:
            # Critic predictions
            real_pred = critic(real_batch, training=True)
            fake_pred = critic(fake_batch, training=True)

            # Wasserstein loss
            real_labels = tf.ones_like(real_pred)
            fake_labels = tf.zeros_like(fake_pred)
            w_loss = critic_loss(
                tf.concat([real_labels, fake_labels], 0),
                tf.concat([real_pred, fake_pred], 0)
            )

            # Gradient penalty
            gp_loss = compute_gradient_penalty(critic, real_batch, fake_batch)

            total_loss = w_loss + gp_loss

        gradients = tape.gradient(total_loss, critic.trainable_variables)
        critic_optimizer.apply_gradients(zip(gradients, critic.trainable_variables))

        return total_loss

**Distribution Matching**:

.. code-block:: python

    from dl_techniques.losses.wasserstein_loss import WassersteinDivergence

    # For comparing two probability distributions
    divergence_loss = WassersteinDivergence()

    # In model compilation
    model.compile(
        optimizer='adam',
        loss=divergence_loss,
        metrics=['mae']
    )

Notes
-----
- **Weight Clipping vs Gradient Penalty**: Original WGAN uses weight clipping to enforce
  the Lipschitz constraint, but this can lead to undesirable behavior. WGAN-GP uses
  gradient penalty instead, which provides better convergence properties.

- **Critic Training**: The critic should be trained more frequently than the generator
  (typically 5:1 ratio) to maintain the optimal critic assumption.

- **Learning Rates**: Use lower learning rates (e.g., 5e-5) compared to traditional GANs
  for better stability.

- **Architecture**: Remove batch normalization from the critic as it can interfere with
  the Lipschitz constraint.

References
----------
.. [1] Arjovsky, M., Chintala, S., & Bottou, L. (2017). "Wasserstein Generative
       Adversarial Networks." International Conference on Machine Learning (ICML).

.. [2] Gulrajani, I., Ahmed, F., Arjovsky, M., Dumoulin, V., & Courville, A. (2017).
       "Improved Training of Wasserstein GANs." Advances in Neural Information
       Processing Systems (NeurIPS).

.. [3] Villani, C. (2003). "Topics in Optimal Transport." Graduate Studies in
       Mathematics, American Mathematical Society.
"""

import keras
from keras import ops
import tensorflow as tf
from typing import Optional, Any

# ---------------------------------------------------------------------
# local imports
# ---------------------------------------------------------------------

from dl_techniques.utils.logger import logger
from dl_techniques.utils.keras_registration import register_dl_technique

# ---------------------------------------------------------------------


@register_dl_technique("dl_techniques.losses.wasserstein_loss")
class WassersteinLoss(keras.losses.Loss):
    """Wasserstein loss for GANs.

    This loss implements the Wasserstein distance (Earth Mover's Distance) for
    training Wasserstein GANs. The loss is computed as:

    - For critic (discriminator): L_critic = E[D(fake)] - E[D(real)]
    - For generator: L_generator = -E[D(fake)]

    The loss expects predictions from a critic network and labels indicating
    whether the samples are real (1) or fake (0).

    Args:
        for_critic: Boolean, whether this loss is for the critic (discriminator)
            or generator. If True, computes critic loss. If False, computes
            generator loss.
        reduction: Type of reduction to apply to loss. Defaults to 'sum_over_batch_size'.
        name: Optional name for the loss instance.

    Input shape:
        - y_true: A tensor of shape (batch_size,) with values 0 (fake) or 1 (real).
        - y_pred: A tensor of shape (batch_size,) with critic predictions.

    Returns:
        Wasserstein loss value.

    Example:
        >>> # For critic training
        >>> critic_loss = WassersteinLoss(for_critic=True)
        >>> # For generator training
        >>> generator_loss = WassersteinLoss(for_critic=False)
        >>>
        >>> # Usage in model compilation
        >>> critic.compile(optimizer='adam', loss=critic_loss)
        >>> generator.compile(optimizer='adam', loss=generator_loss)
    """

    def __init__(
            self,
            for_critic: bool = True,
            reduction: str = "sum_over_batch_size",
            name: Optional[str] = None,
            **kwargs: Any
    ) -> None:
        super().__init__(reduction=reduction, name=name, **kwargs)
        self.for_critic = for_critic

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        """Compute the Wasserstein loss.

        Args:
            y_true: Ground truth labels (0 for fake, 1 for real).
            y_pred: Predicted values from the critic.

        Returns:
            Computed Wasserstein loss.
        """
        # Convert to float32 to ensure proper computation
        y_true = ops.cast(y_true, dtype="float32")
        y_pred = ops.cast(y_pred, dtype="float32")

        # Match ranks: y_true (B,) vs y_pred (B, 1) would broadcast to (B, B).
        # Reshape y_true to y_pred's shape so the multiply is element-wise per row.
        y_true = ops.reshape(y_true, ops.shape(y_pred))

        if self.for_critic:
            # Critic loss: E[D(fake)] - E[D(real)]
            # y_true: 1 for real, 0 for fake
            # We want to maximize D(real) and minimize D(fake)
            # So we minimize: -D(real) + D(fake)
            real_loss = y_true * y_pred  # D(real) when y_true=1, 0 when y_true=0
            fake_loss = (1 - y_true) * y_pred  # D(fake) when y_true=0, 0 when y_true=1

            # Wasserstein critic loss: E[D(fake)] - E[D(real)]
            loss = fake_loss - real_loss
        else:
            # Generator loss: -E[D(fake)]
            # For generator, we only care about fake samples (y_true should be 0)
            # We want to maximize D(fake), so minimize -D(fake)
            loss = -y_pred

        # Squeeze trailing size-1 dim so (B, 1) -> (B,) for per-sample output.
        if len(loss.shape) > 1 and loss.shape[-1] == 1:
            loss = ops.squeeze(loss, axis=-1)

        return loss

    def get_config(self) -> dict:
        """Get the configuration of the loss.

        Returns:
            Dictionary containing the loss configuration.
        """
        config = super().get_config()
        config.update({
            "for_critic": self.for_critic,
        })
        return config

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.losses.wasserstein_loss")
class WassersteinGradientPenaltyLoss(keras.losses.Loss):
    """Wasserstein loss with gradient penalty for improved training stability.

    This loss implements the WGAN-GP (Wasserstein GAN with Gradient Penalty) loss
    which adds a gradient penalty term to the standard Wasserstein loss to enforce
    the Lipschitz constraint more effectively than weight clipping.

    The total loss is:
    L = Wasserstein_loss + λ * gradient_penalty

    where gradient_penalty = (||∇D(x̂)||₂ - 1)²
    and x̂ is sampled uniformly along straight lines between real and fake samples.

    Args:
        for_critic: Boolean, whether this loss is for the critic or generator.
        lambda_gp: Float, gradient penalty coefficient. Default is 10.0.
        reduction: Type of reduction to apply to loss.
        name: Optional name for the loss instance.

    Note:
        This loss requires access to both real and fake samples to compute the
        gradient penalty. It's typically used with a custom training loop.

    Example:
        >>> loss = WassersteinGradientPenaltyLoss(for_critic=True, lambda_gp=10.0)
        >>> # Used in custom training loop with gradient penalty computation
    """

    def __init__(
            self,
            for_critic: bool = True,
            lambda_gp: float = 10.0,
            reduction: str = "sum_over_batch_size",
            name: Optional[str] = None,
            **kwargs: Any
    ) -> None:
        super().__init__(reduction=reduction, name=name, **kwargs)
        self.for_critic = for_critic
        self.lambda_gp = lambda_gp
        self.wasserstein_loss = WassersteinLoss(for_critic=for_critic)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        """Compute the Wasserstein loss with gradient penalty.

        Note: This method computes only the Wasserstein component.
        The gradient penalty must be computed separately in the training loop
        and added to this loss.

        Args:
            y_true: Ground truth labels.
            y_pred: Predicted values from the critic.

        Returns:
            Per-sample Wasserstein loss component, same shape as ``y_pred``
            (so ``reduction="none"`` keeps the batch axis).
        """
        # DECISION plan-2026-11-11T131349-13b28b37/D-012
        # `.call`, not `__call__`: `__call__` reduces to a scalar, which made
        # `reduction="none"` return `()` and `sample_weight` scale the
        # aggregate (weighted/unweighted == mean(w) exactly). This loss's own
        # `__call__` does the weighting and the reduction exactly once.
        return self.wasserstein_loss.call(y_true, y_pred)

    def get_config(self) -> dict:
        """Get the configuration of the loss.

        Returns:
            Dictionary containing the loss configuration.
        """
        config = super().get_config()
        config.update({
            "for_critic": self.for_critic,
            "lambda_gp": self.lambda_gp,
        })
        return config

# ---------------------------------------------------------------------

def compute_gradient_penalty(
        critic: keras.Model,
        real_samples: tf.Tensor,
        fake_samples: tf.Tensor,
        lambda_gp: float = 10.0
) -> tf.Tensor:
    """Compute gradient penalty for WGAN-GP.

    This function computes the gradient penalty term used in WGAN-GP to enforce
    the Lipschitz constraint. It samples points along straight lines between
    real and fake samples and computes the gradient norm penalty.

    Args:
        critic: The critic (discriminator) model.
        real_samples: Tensor of real samples.
        fake_samples: Tensor of fake samples.
        lambda_gp: Gradient penalty coefficient.

    Returns:
        Gradient penalty loss.

    Example:
        >>> # In training loop
        >>> gp_loss = compute_gradient_penalty(critic, real_batch, fake_batch)
        >>> total_critic_loss = wasserstein_loss + gp_loss
    """
    # Get batch size
    batch_size = ops.shape(real_samples)[0]

    # Sample random points along lines between real and fake samples
    alpha_shape = [batch_size] + [1] * (len(real_samples.shape) - 1)
    alpha = keras.random.uniform(alpha_shape, minval=0.0, maxval=1.0)

    # Interpolate between real and fake samples
    interpolated = alpha * real_samples + (1 - alpha) * fake_samples

    # Compute gradients of critic output w.r.t. interpolated samples
    with tf.GradientTape() as tape:
        tape.watch(interpolated)
        critic_output = critic(interpolated, training=True)

    gradients = tape.gradient(critic_output, interpolated)

    # Compute gradient penalty
    # DECISION plan-2026-11-11T131349-13b28b37/D-012
    # Sum over EVERY non-batch axis: a fixed `[1, 2, 3]` raises at rank 2 and 3
    # and silently drops the trailing axes at rank 5 (0.003 against 0.229).
    norm_axes = tuple(range(1, len(gradients.shape)))
    gradient_norm = ops.sqrt(ops.sum(ops.square(gradients), axis=norm_axes))
    gradient_penalty = lambda_gp * ops.mean(ops.square(gradient_norm - 1.0))

    return gradient_penalty

# ---------------------------------------------------------------------

@register_dl_technique("dl_techniques.losses.wasserstein_loss")
class WassersteinDivergence(keras.losses.Loss):
    """Wasserstein divergence loss for comparing distributions.

    This loss computes the Wasserstein divergence between two probability
    distributions, which can be useful for distribution matching tasks
    beyond standard GAN training.

    Args:
        smooth_eps: Small epsilon value for numerical stability.
        reduction: Type of reduction to apply to loss.
        name: Optional name for the loss instance.

    Example:
        >>> loss = WassersteinDivergence()
        >>> # Use for distribution matching tasks
    """

    def __init__(
            self,
            smooth_eps: float = 1e-7,
            reduction: str = "sum_over_batch_size",
            name: Optional[str] = None,
            **kwargs: Any
    ) -> None:
        super().__init__(reduction=reduction, name=name, **kwargs)
        self.smooth_eps = smooth_eps

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        """Compute the Wasserstein divergence.

        Args:
            y_true: Target distribution.
            y_pred: Predicted distribution.

        Returns:
            Wasserstein divergence loss.
        """
        # Ensure non-negative values and normalize
        y_true = ops.maximum(y_true, self.smooth_eps)
        y_pred = ops.maximum(y_pred, self.smooth_eps)

        # Normalize to ensure they sum to 1
        y_true = y_true / (ops.sum(y_true, axis=-1, keepdims=True) + self.smooth_eps)
        y_pred = y_pred / (ops.sum(y_pred, axis=-1, keepdims=True) + self.smooth_eps)

        # Compute cumulative sums (simplified 1D Wasserstein)
        y_true_cumsum = ops.cumsum(y_true, axis=-1)
        y_pred_cumsum = ops.cumsum(y_pred, axis=-1)

        # Compute L1 distance between cumulative sums
        # W_1 is the sum (integral) of CDF differences, not the mean -- using
        # mean would scale W_1 by 1/K where K is the number of bins.
        wasserstein_dist = ops.sum(ops.abs(y_true_cumsum - y_pred_cumsum), axis=-1)

        return wasserstein_dist

    def get_config(self) -> dict:
        """Get the configuration of the loss.

        Returns:
            Dictionary containing the loss configuration.
        """
        config = super().get_config()
        config.update({
            "smooth_eps": self.smooth_eps,
        })
        return config

# ---------------------------------------------------------------------
# Utility functions for WGAN training
# ---------------------------------------------------------------------

def create_wgan_losses(lambda_gp: float = 10.0) -> tuple[WassersteinLoss, WassersteinLoss]:
    """Create critic and generator losses for WGAN.

    Args:
        lambda_gp: Gradient penalty coefficient. Accepted for API symmetry
            with ``create_wgan_gp_losses`` but not used in basic WGAN (no
            gradient penalty term).

    Returns:
        Tuple of (critic_loss, generator_loss).

    Example:
        >>> critic_loss, generator_loss = create_wgan_losses()
        >>> critic.compile(optimizer='adam', loss=critic_loss)
        >>> generator.compile(optimizer='adam', loss=generator_loss)
    """
    critic_loss = WassersteinLoss(for_critic=True)
    generator_loss = WassersteinLoss(for_critic=False)

    logger.info("Created WGAN losses (critic and generator)")
    return critic_loss, generator_loss

# ---------------------------------------------------------------------

def create_wgan_gp_losses(lambda_gp: float = 10.0) -> tuple[
    WassersteinGradientPenaltyLoss, WassersteinGradientPenaltyLoss]:
    """Create critic and generator losses for WGAN-GP.

    Args:
        lambda_gp: Gradient penalty coefficient.

    Returns:
        Tuple of (critic_loss, generator_loss).

    Example:
        >>> critic_loss, generator_loss = create_wgan_gp_losses(lambda_gp=10.0)
        >>> # Use in custom training loop with gradient penalty
    """
    critic_loss = WassersteinGradientPenaltyLoss(for_critic=True, lambda_gp=lambda_gp)
    generator_loss = WassersteinGradientPenaltyLoss(for_critic=False, lambda_gp=lambda_gp)

    logger.info(f"Created WGAN-GP losses with lambda_gp={lambda_gp}")
    return critic_loss, generator_loss

# ---------------------------------------------------------------------
