"""A config field that nothing compiles is a dead knob: the config half of the guard.

``BaseTimeSeriesTrainingConfig.multistep_loss`` is opt-in and defaults to ``None``; with a value set,
``build_multistep_loss()`` builds the named aggregation and a typo raises at config time. These arms pin that config
knob (``train.common.timeseries``).

The other half of this file (plan 0cf2bb0d, D-049) held the TRAINERS: that each of the ``nbeats``, ``prism``, ``xlstm`` and ``ets``
trainers' ``_build_model`` CALLS ``build_multistep_loss`` and binds the result (an AST arm, not a substring search), that ``tirex``
deliberately does not, and that each wired trainer's CLI exposed ``--multistep-loss`` and ``--multistep-h``, defaulted them off,
forwarded them to the config and refused an unknown aggregation. All five trainers were deleted in plan 0cf2bb0d (run configs through
``python -m train time_series_forecasting``, whose ``loss_args.name`` offers ``mae``, ``mse`` and ``mase``, not the multistep family);
the arms went with them, each subject being a function of a deleted file. Nothing under ``src/train`` consumes
``multistep_loss`` any more (``adaptive_ema`` and ``deepar`` inherit the field and never read it, as before): the knob is
config-only until a trainer reads it again, and the arms below keep the config half true.
"""

import pytest

from dl_techniques.losses.multistep_loss import MultistepLoss
from train.common.timeseries import BaseTimeSeriesTrainingConfig

# ---------------------------------------------------------------------
# The config knob itself
# ---------------------------------------------------------------------

def test_default_is_a_no_op():
    assert BaseTimeSeriesTrainingConfig().build_multistep_loss() is None


@pytest.mark.parametrize("aggregation", ["mseh", "tmse", "gtmse", "msce"])
def test_builds_the_named_aggregation(aggregation):
    config = BaseTimeSeriesTrainingConfig(multistep_loss=aggregation, multistep_h=6)
    loss = config.build_multistep_loss()
    assert isinstance(loss, MultistepLoss)
    assert loss.aggregation == aggregation
    assert loss.h == 6


def test_h_defaults_to_the_full_horizon():
    loss = BaseTimeSeriesTrainingConfig(multistep_loss="tmse").build_multistep_loss()
    assert loss.h is None


def test_a_typo_raises_at_config_time_not_at_compile_time():
    """Catching this after the data pipeline is built wastes the whole run."""
    with pytest.raises(ValueError, match="Unknown multistep_loss"):
        BaseTimeSeriesTrainingConfig(multistep_loss="gtmes")


def test_a_bad_h_raises():
    with pytest.raises(ValueError, match="multistep_h"):
        BaseTimeSeriesTrainingConfig(multistep_loss="tmse", multistep_h=0)
