"""
Poincaré Ball Model Geometry Utilities.

This module provides stateless utility functions for Riemannian geometry operations
in the Poincaré Ball model of hyperbolic space. All operations are designed for
numerical stability following the principles outlined in Arevalo et al.

Mathematical Background:
    The Poincaré ball model (D^n_c, g) represents hyperbolic space as points
    within the open unit ball with Riemannian metric scaled by curvature c.

    Key operations:
    - Exponential map: Maps tangent vectors (Euclidean) to manifold (Hyperbolic)
    - Logarithmic map: Maps manifold points to tangent space
    - Möbius addition: Hyperbolic equivalent of vector addition
    - Projection: Ensures points remain within valid ball boundary

References:
    - Eq 17: Möbius Addition
    - Eq 19: Exponential and Logarithmic maps at origin
    - Appendix B: Numerical stability considerations
"""

import keras
import numpy as np
from typing import Any, Union

from dl_techniques.utils.dtype_policy import _dtype_facts

# ---------------------------------------------------------------------

# How many units-in-the-last-place of the compute dtype the boundary margin must
# span. Four is the smallest value that keeps `arctanh` finite in float16 for
# every representable radius while costing float32 nothing (in float32 the fixed
# `boundary_eps` is ~839x larger than 4 ULP and therefore still wins).
_BOUNDARY_ULP_SAFETY = 4.0

# ---------------------------------------------------------------------

class PoincareMath:
    """
    Stateless utility class for Poincaré Ball hyperbolic geometry operations.

    This class provides low-level primitives for working with hyperbolic embeddings,
    including exponential/logarithmic maps between Euclidean tangent space and the
    hyperbolic manifold, Möbius addition for geometric operations, and projection
    to ensure numerical stability.

    All methods are designed to be numerically stable through careful epsilon
    handling and boundary management.

    Attributes:
        eps: Small constant to prevent division by zero and NaN gradients.
        boundary_eps: Safety margin from ball boundary to prevent numerical issues.

    Example:
        ```python
        math_util = PoincareMath(eps=1e-5)

        # Map Euclidean vector to hyperbolic space
        euclidean_vector = ops.random.normal((32, 64))
        hyperbolic_point = math_util.exp_map_0(euclidean_vector, c=1.0)

        # Add bias in hyperbolic space
        bias = ops.random.normal((64,))
        bias_hyp = math_util.exp_map_0(bias, c=1.0)
        shifted = math_util.mobius_add(hyperbolic_point, bias_hyp, c=1.0)

        # Map back to Euclidean space
        tangent = math_util.log_map_0(shifted, c=1.0)
        ```
    """

    def __init__(self, eps: float = 1e-5) -> None:
        """
        Initialize Poincaré Ball math utilities.

        Args:
            eps: Epsilon value for numerical stability in division and square roots.
                Prevents NaN gradients when norms approach zero. Defaults to 1e-5.
        """
        self.eps = eps
        self.boundary_eps = 1e-4

    def safe_norm(
            self,
            x: keras.KerasTensor,
            axis: int = -1,
            keepdims: bool = False
    ) -> keras.KerasTensor:
        """
        Compute Euclidean norm with gradient-safe handling of zero vectors.

        The standard norm computation ||x|| = sqrt(sum(x^2)) produces NaN gradients
        when x=0 because d/dx sqrt(x)|_{x=0} is undefined. This method ensures
        the minimum norm is eps to maintain valid gradients everywhere.

        Args:
            x: Input tensor of shape (..., D).
            axis: Axis along which to compute the norm. Defaults to -1 (last axis).
            keepdims: Whether to keep the reduced dimension. Defaults to False.

        Returns:
            Tensor of norms with shape (..., 1) if keepdims=True, else (...).
            All values are guaranteed >= eps.

        Mathematical Operation:
            ||x|| = max(sqrt(sum(x_i^2)), eps)
        """
        _raw, floored = self.norm_and_floored_norm(x, axis=axis, keepdims=keepdims)
        return floored

    # DECISION plan-2026-08-14T233721-d4f9beb2/D-056
    # `safe_norm` FLOORS its result at `eps`, so a caller that then tests
    # `safe_norm(...) < eps` is testing `eps < eps` -- never true. That is
    # exactly what `exp_map_0` and `log_map_0` did, which made the documented
    # `tanh(x)/x -> 1` and `atanh(x)/x -> 1` limiting branches at the origin
    # DEAD: the stated protection was not the protection in force. This helper
    # returns BOTH norms so the branch test uses the RAW norm and the division
    # uses the floored one. DO NOT go back to a single return value and test the
    # result against `eps`.
    #
    # NOT part of this fix, and do not resurrect it: an earlier review claimed
    # this function produced NaN GRADIENTS at the origin. That claim was
    # WITHDRAWN after measurement -- TF 2.18's `tf.norm` backward returns 0, not
    # NaN, at the origin. The defect here is the dead branch, nothing else.
    # See decisions.md D-056.
    # (Amended by plan-2026-10-14T062616-81938e81/D-155: that "returns 0" holds
    # off XLA only. Under XLA the same backward IS NaN; see the D-155 anchor in
    # the body below.)
    def norm_and_floored_norm(
            self,
            x: keras.KerasTensor,
            axis: int = -1,
            keepdims: bool = False
    ) -> tuple:
        """Return ``(raw_norm, max(raw_norm, eps))`` for ``x``.

        Args:
            x: Input tensor of shape (..., D).
            axis: Axis along which to compute the norm. Defaults to -1.
            keepdims: Whether to keep the reduced dimension. Defaults to False.

        Returns:
            A 2-tuple. The FIRST element is the true Euclidean norm and is what
            a near-origin test must be compared against; the SECOND is that
            norm floored at ``self.eps`` and is what a division must use.

        Failure mode: none -- pure arithmetic, no raise, no state. Callers that
        need only the floored value should call :meth:`safe_norm`.
        """
        # DECISION plan-2026-10-14T062616-81938e81/D-155
        # The square root reads a SAFE argument, and `ops.norm` is NOT used. Do
        # NOT go back to `ops.norm(x)` or a bare `ops.sqrt(sum(x**2))`: at a
        # zero vector (every zero-initialised SHGCN bias, step 1) the floor and
        # the `where` in front send an upstream gradient of 0 into sqrt's
        # backward. TF's own SqrtGrad kernel returns 0 for dy == 0, but XLA
        # lowers it as 0.5 * dy / y = 0 * inf = NaN (measured on CPU and GPU),
        # so every SHGCN model trained under `jit_compile=True` (and `auto` on a
        # GPU) had a NaN loss from its second step. The forward is unchanged:
        # sqrt(1.0) is never selected where the squared norm is positive.
        squared = keras.ops.sum(keras.ops.square(x), axis=axis, keepdims=keepdims)
        positive = squared > 0.0
        norm = keras.ops.where(
            positive,
            keras.ops.sqrt(keras.ops.where(positive, squared, keras.ops.ones_like(squared))),
            keras.ops.zeros_like(squared),
        )
        return norm, keras.ops.maximum(norm, self.eps)

    @staticmethod
    def _as_compute_dtype(
            c: Union[float, keras.KerasTensor],
            reference: keras.KerasTensor
    ) -> keras.KerasTensor:
        """Return the curvature in the dtype of the tensor it will be combined with.

        A Python float or a float32 curvature tensor combined with a float16
        activation PROMOTES the whole expression to float32, which then meets a
        float16 tensor two statements later and raises ``cannot compute Mul as
        input #1 was expected to be a half tensor``. Casting `c` at entry keeps
        every derived quantity -- ``sqrt_c``, the ball radius and the boundary
        margin -- in the compute dtype.

        Args:
            c: Curvature parameter (c > 0), scalar or tensor.
            reference: The activation tensor whose dtype the result must match.

        Returns:
            `c` as a tensor of ``reference``'s dtype.
        """
        return keras.ops.cast(c, reference.dtype)

    def boundary_margin(
            self,
            dtype: Any,
            radius: Union[float, keras.KerasTensor]
    ) -> Union[float, keras.KerasTensor]:
        """Safety margin from the ball boundary, in units the dtype can represent.

        # DECISION plan-2026-08-19T163559-499b6f0e/D-027
        The margin is ``max(boundary_eps, 4 ULP(radius))`` and NOT the fixed
        ``self.boundary_eps``. Do NOT simplify this back to a constant, and do
        NOT "fix" a boundary problem by merely enlarging that constant: the
        defect this replaces was not that 1e-4 was too small in absolute terms,
        it was that 1e-4 is SMALLER THAN ONE ULP of the dtype. float16's ULP at
        1.0 is 9.765625e-04, **9.77x larger than the margin**, so
        ``(1/sqrt(c)) - 1e-4`` rounds back to exactly ``1/sqrt(c)``, the clamp in
        `log_map_0` becomes an identity and ``arctanh(1.0) = inf`` propagates as
        NaN through every downstream op. MEASURED before this fix: all three
        shipped `models/graph/shgcn` classes returned **100% NaN** under
        ``mixed_float16`` -- 96/96, 36/36 and 5/5 elements -- while float32 was
        green with ``arctanh`` reading 4.9521313 at the boundary. Any constant
        chosen without reference to the dtype is one precision change away from
        being void again. See decisions.md D-027.

        Args:
            dtype: The compute dtype the margin will be used in.
            radius: The ball radius ``1/sqrt(c)`` the margin is subtracted from.

        Returns:
            The margin, as a Python float when `radius` is a Python float and as
            a tensor otherwise.
        """
        # `getattr(dtype, "name", dtype)` rather than
        # `keras.backend.standardize_dtype`: the repo-wide Keras-2-residue guard
        # forbids `keras.backend.*` calls, and a backend tensor's dtype already
        # carries its own `.name`.
        standardized = getattr(dtype, "name", dtype)
        # `_dtype_facts` also knows bfloat16 (via ml_dtypes), which `np.finfo`
        # does not: a float32 fallback there left the margin 78x below the
        # bfloat16 ULP and `arctanh(1.0)` back at `inf`.
        ulp_at_one = float(_dtype_facts(standardized)[1].eps)

        # `np.finfo().eps` is the spacing at 1.0; the spacing at `radius` scales
        # with the magnitude, so a curvature far from 1.0 is covered too.
        spacing = ulp_at_one * keras.ops.maximum(keras.ops.abs(radius), 1.0)
        return keras.ops.maximum(
            keras.ops.cast(self.boundary_eps, standardized),
            keras.ops.cast(_BOUNDARY_ULP_SAFETY * spacing, standardized),
        )

    def project(
            self,
            x: keras.KerasTensor,
            c: Union[float, keras.KerasTensor]
    ) -> keras.KerasTensor:
        """
        Project points onto the Poincaré ball to ensure valid hyperbolic coordinates.

        The Poincaré ball with curvature c has radius 1/sqrt(c). Points must satisfy
        ||x|| < 1/sqrt(c) to be valid. This operation clamps points that exceed the
        boundary (minus a safety margin) back onto a valid radius.

        Critical for numerical stability before logarithmic map operations, which
        become singular at the boundary.

        Args:
            x: Hyperbolic points with shape (..., D).
            c: Curvature parameter (c > 0). Can be scalar or tensor.

        Returns:
            Projected points with shape (..., D), guaranteed to satisfy
            ||x|| <= (1/sqrt(c)) - boundary_eps.

        Mathematical Operation:
            For each point:
            - If ||x|| < max_radius: return x unchanged
            - If ||x|| >= max_radius: return x * (max_radius / ||x||)

            where max_radius = (1/sqrt(c)) - boundary_eps
        """
        norm_x = self.safe_norm(x, axis=-1, keepdims=True)
        radius = 1.0 / keras.ops.sqrt(self._as_compute_dtype(c, x))
        max_r = radius - self.boundary_margin(x.dtype, radius)

        cond = norm_x >= max_r
        projected = x * (max_r / norm_x)
        return keras.ops.where(cond, projected, x)

    def exp_map_0(
            self,
            v: keras.KerasTensor,
            c: Union[float, keras.KerasTensor]
    ) -> keras.KerasTensor:
        """
        Exponential map at the origin: Tangent space (Euclidean) → Manifold (Hyperbolic).

        Maps a vector from the flat tangent space at the origin to a point on the
        curved hyperbolic manifold. This is the fundamental operation for embedding
        Euclidean representations into hyperbolic space.

        The exponential map preserves the direction of v but distorts magnitude:
        points far from origin in tangent space get compressed near the ball boundary.

        Args:
            v: Tangent vectors (Euclidean) with shape (..., D).
            c: Curvature parameter (c > 0). Can be scalar or tensor.

        Returns:
            Hyperbolic points with shape (..., D), satisfying ||x|| < 1/sqrt(c).

        Mathematical Operation (Eq 19):
            x = tanh(sqrt(c) * ||v||) * (v / (sqrt(c) * ||v||))
              = (tanh(sqrt(c) * ||v||) / (sqrt(c) * ||v||)) * v

        Special case:
            As ||v|| → 0, we use the limit tanh(x)/x → 1, returning v unchanged.

        Note:
            This operation is differentiable and preserves the origin: exp_0(0) = 0.
        """
        sqrt_c = keras.ops.sqrt(self._as_compute_dtype(c, v))
        # The branch test uses the RAW norm; the division uses the floored one.
        # See the D-056 anchor on `norm_and_floored_norm`.
        raw_norm_v, norm_v = self.norm_and_floored_norm(v, axis=-1, keepdims=True)

        # DECISION plan-2026-08-19T163559-499b6f0e/D-061
        # The DOUBLE `where`. `ops.where` evaluates BOTH branches in the
        # backward pass, so a non-finite gradient in the branch that is NOT
        # selected still poisons the result via `0 * nan = nan`. At the origin
        # the floored norm is `eps = 1e-5`, which is SUBNORMAL in float16 (min
        # normal 6.10e-5); the derivative of `tanh(u)/u` carries a `1/u**2`
        # whose `u**2 ~ 1e-10` underflows to EXACTLY zero in half precision.
        # MEASURED on a zero bias vector: `d/d_theta` is `nan` under float16
        # and exactly `0.0` under float32, with the FORWARD finite in both --
        # `SHGCNNodeClassifier` produced 2 non-finite gradient norms of 8 under
        # `mixed_float16` (`curvature_theta` in both layers) while its float32
        # control was clean. Feeding a SAFE `1.0` into the discarded branch
        # makes the unselected gradient finite. The forward is unchanged
        # bit-for-bit: when `raw >= eps` this selects `norm_v` itself.
        # Do NOT collapse this back to a single `where`. See decisions.md D-061.
        safe_norm_v = keras.ops.where(
            raw_norm_v < self.eps, keras.ops.ones_like(norm_v), norm_v
        )
        scale = keras.ops.tanh(sqrt_c * safe_norm_v) / (sqrt_c * safe_norm_v)

        return keras.ops.where(raw_norm_v < self.eps, v, v * scale)

    def log_map_0(
            self,
            y: keras.KerasTensor,
            c: Union[float, keras.KerasTensor]
    ) -> keras.KerasTensor:
        """
        Logarithmic map at the origin: Manifold (Hyperbolic) → Tangent space (Euclidean).

        Inverse of the exponential map. Maps a point from the curved hyperbolic
        manifold to a vector in the flat tangent space at the origin. This enables
        efficient aggregation operations in Euclidean space.

        The logarithmic map expands distances: points near the boundary get mapped
        to large magnitude vectors in the tangent space.

        Args:
            y: Hyperbolic points with shape (..., D).
            c: Curvature parameter (c > 0). Can be scalar or tensor.

        Returns:
            Tangent vectors (Euclidean) with shape (..., D).

        Mathematical Operation (Eq 19):
            v = atanh(sqrt(c) * ||y||) * (y / (sqrt(c) * ||y||))
              = (atanh(sqrt(c) * ||y||) / (sqrt(c) * ||y||)) * y

        Special case:
            As ||y|| → 0, we use the limit atanh(x)/x → 1, returning y unchanged.

        Note:
            Input points are clamped to stay within valid ball radius to prevent
            atanh(1) = infinity. This operation inverts exp_map_0: log_0(exp_0(v)) = v.
        """
        sqrt_c = keras.ops.sqrt(self._as_compute_dtype(c, y))
        # The branch test uses the RAW norm; the division uses the floored one.
        # See the D-056 anchor on `norm_and_floored_norm`.
        raw_norm_y, norm_y = self.norm_and_floored_norm(y, axis=-1, keepdims=True)

        radius = 1.0 / sqrt_c
        max_r = radius - self.boundary_margin(y.dtype, radius)
        norm_y = keras.ops.minimum(norm_y, max_r)

        # The same double-`where` as `exp_map_0`; the argument is identical and
        # `arctanh(u)/u` carries the same `1/u**2` in its derivative. See the
        # D-061 anchor above and decisions.md D-061.
        # DECISION plan-2026-10-14T062616-81938e81/D-155
        # The discarded value here is HALF THE BALL RADIUS, not `exp_map_0`'s
        # 1.0. Do NOT copy the 1.0 back: `sqrt_c * 1.0 >= 1` whenever c >= 1
        # (SHGCN's learnable curvature starts at softplus(0.54) = 0.9992, under
        # 1 by 0.0008), and arctanh at or past 1 is inf/NaN with an infinite
        # derivative, so the unselected branch poisoned the gradient at the
        # origin (0 * NaN = NaN), in eager mode too. Half the radius gives
        # arctanh(0.5): finite for every c.
        safe_norm_y = keras.ops.where(
            raw_norm_y < self.eps, 0.5 * radius * keras.ops.ones_like(norm_y), norm_y
        )
        scale = keras.ops.arctanh(sqrt_c * safe_norm_y) / (sqrt_c * safe_norm_y)
        return keras.ops.where(raw_norm_y < self.eps, y, y * scale)

    def mobius_add(
            self,
            x: keras.KerasTensor,
            y: keras.KerasTensor,
            c: Union[float, keras.KerasTensor]
    ) -> keras.KerasTensor:
        """
        Möbius addition: Hyperbolic equivalent of vector addition in Euclidean space.

        In hyperbolic geometry, standard vector addition x + y doesn't preserve the
        metric structure. Möbius addition is the geometrically correct operation that
        accounts for the curvature of space.

        Used in sHGCN specifically for adding bias vectors to feature matrices in
        hyperbolic space, enabling the model to learn hierarchical transformations.

        Args:
            x: First hyperbolic points with shape (..., D).
            y: Second hyperbolic points with shape (..., D) or broadcastable shape
                like (1, D) for bias addition.
            c: Curvature parameter (c > 0). Can be scalar or tensor.

        Returns:
            Möbius sum (x ⊕_c y) with shape (..., D).

        Mathematical Operation (Eq 17):
            x ⊕_c y = [(1 + 2c<x,y> + c||y||²)x + (1 - c||x||²)y] /
                      [1 + 2c<x,y> + c²||x||²||y||²]

        where:
            <x,y> = sum(x_i * y_i) is the Euclidean inner product
            ||x||² = sum(x_i²) is the squared Euclidean norm

        Properties:
            - Commutative: x ⊕ y = y ⊕ x
            - Associative: (x ⊕ y) ⊕ z = x ⊕ (y ⊕ z)
            - Identity: x ⊕ 0 = x
            - Preserves the ball: if x,y in D^n_c, then x ⊕ y in D^n_c
        """
        c = self._as_compute_dtype(c, x)

        xy = keras.ops.sum(x * y, axis=-1, keepdims=True)
        x2 = keras.ops.sum(keras.ops.square(x), axis=-1, keepdims=True)
        y2 = keras.ops.sum(keras.ops.square(y), axis=-1, keepdims=True)

        den = 1.0 + 2.0 * c * xy + (c ** 2) * x2 * y2
        den = keras.ops.maximum(den, self.eps)

        coeff1 = 1.0 + 2.0 * c * xy + c * y2
        term1 = coeff1 * x

        coeff2 = 1.0 - c * x2
        term2 = coeff2 * y

        return (term1 + term2) / den

# ---------------------------------------------------------------------
