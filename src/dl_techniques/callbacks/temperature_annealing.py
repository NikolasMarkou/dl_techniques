"""
TemperatureAnnealingCallback — anneals the ``temperature`` parameter on
DARTS-style soft-selection layers across training epochs.

Provides cosine / linear / exponential
schedules that lower the temperature from ``t_init`` to ``t_final`` over
``total_epochs``. Compatible with both the legacy ``softplus_temperature=
False`` parameterization (raw value == temperature) and the canonical
``softplus_temperature=True`` parameterization (raw == log(exp(t) - 1)).

Targeted layers must expose a ``temperature`` attribute (a trainable
``keras.Variable``) and a ``softplus_temperature`` boolean attribute —
matches the contract of ``dl_techniques.layers.logic.*`` operators.
"""

import math
from typing import List, Optional

import keras

# ------------------------------------------------------------------------------
# local imports
# ------------------------------------------------------------------------------

from dl_techniques.callbacks._shared import SCHEDULES, interpolate_schedule, walk_layers
from dl_techniques.utils.logger import logger
from dl_techniques.utils.keras_registration import register_dl_technique

# ------------------------------------------------------------------------------

@register_dl_technique("dl_techniques.callbacks.temperature_annealing")
class TemperatureAnnealingCallback(keras.callbacks.Callback):
    """Anneal temperature on soft-selection layers across epochs.

    :param schedule: One of ``'cosine'``, ``'linear'``, ``'exp'``.
    :param t_init: Starting temperature (epoch 0).
    :param t_final: Final temperature (epoch ``total_epochs - 1``).
    :param total_epochs: Schedule length. Must be >= 1.
    :param layer_names: If provided, only these layer names are touched.
        Otherwise all layers with a ``temperature`` Variable are annealed.
        A run in which no layer matches logs one WARNING in ``on_train_begin``.

    The ``temperature`` variable of the logic operators is trainable. The callback
    ASSIGNS the scheduled value at every epoch start, so any move the optimizer made
    to it during the previous epoch is discarded (measured: 2.166 at an epoch end
    against a scheduled 2.0). Freezing it is a decision for ``layers/logic`` and is
    deferred.
    """

    SCHEDULES = SCHEDULES

    def __init__(
        self,
        schedule: str = "cosine",
        t_init: float = 5.0,
        t_final: float = 0.1,
        total_epochs: int = 50,
        layer_names: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        if schedule not in self.SCHEDULES:
            raise ValueError(
                f"schedule must be one of {sorted(self.SCHEDULES)}; got {schedule!r}."
            )
        for name, val in (("t_init", t_init), ("t_final", t_final)):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"{name} must be a finite positive float, got {val!r}")
        if isinstance(total_epochs, bool) or not isinstance(total_epochs, int) or total_epochs < 1:
            raise ValueError("total_epochs must be a positive integer.")
        self.schedule = schedule
        self.t_init = float(t_init)
        self.t_final = float(t_final)
        self.total_epochs = int(total_epochs)
        self.layer_names = layer_names

    # ------------------------------------------------------------------
    def _temperature_at(self, epoch: int) -> float:
        return interpolate_schedule(
            self.schedule, self.t_init, self.t_final, epoch, self.total_epochs
        )

    def _iter_target_layers(self):
        if self.model is None:
            return
        for layer in walk_layers(self.model):
            if self.layer_names is not None and layer.name not in self.layer_names:
                continue
            if getattr(layer, "temperature", None) is None:
                continue
            yield layer

    def _set_layer_temperature(self, layer, value: float) -> None:
        """Assign the temperature, honoring softplus_temperature mode."""
        soft = bool(getattr(layer, "softplus_temperature", False))
        if soft:
            # softplus_inv(y) = log(exp(y) - 1), computed stably.
            # For large y: expm1(y) ~ exp(y), so log(expm1(y)) ~ y.
            # For small y: use the direct formula.
            if value > 20.0:
                raw = value
            else:
                raw = math.log(math.expm1(value))
        else:
            raw = value
        layer.temperature.assign(raw)

    # ------------------------------------------------------------------
    def on_train_begin(self, logs: Optional[dict] = None) -> None:
        # Counted once per run: a layer_names typo is otherwise a silent dead knob.
        matched = set()
        for layer in self._iter_target_layers():
            matched.add(layer.name)
        if self.layer_names is not None:
            for name in self.layer_names:
                if name not in matched:
                    logger.warning(
                        f"TemperatureAnnealingCallback: layer '{name}' not found in model; "
                        f"available matching layers: {sorted(matched) if matched else 'none'}"
                    )
        if not matched:
            logger.warning(
                "TemperatureAnnealingCallback: no layer matched "
                f"(layer_names={self.layer_names!r}); the schedule changes nothing."
            )

    def on_epoch_begin(self, epoch: int, logs: Optional[dict] = None) -> None:
        t = self._temperature_at(epoch)
        touched = 0
        for layer in self._iter_target_layers():
            self._set_layer_temperature(layer, t)
            touched += 1
        if touched > 0:
            logger.debug(
                f"TemperatureAnnealingCallback: epoch {epoch} -> t={t:.4f} "
                f"applied to {touched} layer(s)."
            )

    def get_config(self) -> dict:
        return {
            "schedule": self.schedule,
            "t_init": self.t_init,
            "t_final": self.t_final,
            "total_epochs": self.total_epochs,
            "layer_names": self.layer_names,
        }

# ------------------------------------------------------------------------------

