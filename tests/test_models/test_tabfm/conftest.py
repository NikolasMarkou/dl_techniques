"""Fixtures of the TabFM model tests.

Every numeric claim in this directory was measured on CPU in true float32, so TF32
matmul is scoped off for each module (a no-op on CPU, the real regime on a TF32-capable
GPU) through the repo's single writer of that flag, ``tests.numerics``.
"""

import pytest

from tests.numerics import true_float32_matmul


@pytest.fixture(scope="module", autouse=True)
def _true_float32_matmul():
    """Run each test module with TF32 matmul off, and restore it afterwards."""
    with true_float32_matmul():
        yield
