"""Guard: every activation in the package compiles under a jit and agrees with eager.

``model.fit`` runs a traced graph, not eager Python, so a layer with a Python loop on a
tensor value, a dynamic shape read or a policy-dependent branch can be right in a notebook
and fail to lower in training (guide rule L-39). The audit that asked for this test reported
a JAX ``jit`` failure for several layers (B2); it does not reproduce on the TensorFlow
backend, which is the only one installed in ``.venv`` (measured by plan-2026-12-09T143156-1f87a838:
every subject passes eager, ``jit_compile`` predict and fit).
The test stays as a permanent smoke over the whole registry.

Two arms:

* **TensorFlow XLA**, always: each subject is called eagerly and under
  ``tf.function(jit_compile=True)``, through the directory's ``assert_xla_matches_eager``.
  XLA raises instead of falling back, so a graph XLA cannot lower fails the test.
* **JAX**, ``pytest.importorskip("jax")``: the same call in a subprocess started with
  ``KERAS_BACKEND=jax`` and ``jit_compile=True`` (the Keras backend is fixed at import, so
  it cannot be switched in this process). NOT VERIFIED here: JAX is not installed. The
  subprocess driver is exercised on the TensorFlow backend by
  ``test_the_backend_driver_runs`` so a typo in it cannot hide behind the skip.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from .registry_subjects import build_subject, sample_input, subject_params

#: Twenty times the largest eager-versus-XLA deviation measured over the 35 subjects of the day this file was written (the registry has grown since)
#: (4.8e-07, ``monotonicity``), and far below any
#: formula difference.
_ATOL = 1e-5

_REPO = Path(__file__).resolve().parents[3]
_SRC = _REPO / "src"

_DRIVER = """
import json, sys
import keras
import numpy as np
from tests.test_layers.test_activations.registry_subjects import (
    SUBJECT_IDS, build_subject, sample_input,
)

failures = {}
for subject_id in SUBJECT_IDS:
    try:
        layer = build_subject(subject_id)
        x = sample_input(subject_id)
        model = keras.Sequential([keras.Input(x.shape[1:]), layer])
        model.compile(optimizer="sgd", loss="mse", jit_compile=True)
        out = model.predict(x, verbose=0)
        if not np.all(np.isfinite(out)):
            raise ValueError("non-finite output")
        model.fit(x, np.zeros_like(out), epochs=1, batch_size=4, verbose=0)
    except Exception as error:  # report every subject, not just the first
        failures[subject_id] = f"{type(error).__name__}: {str(error)[:200]}"
print("RESULT " + json.dumps({"backend": keras.backend.backend(), "failures": failures}))
"""


@pytest.mark.parametrize("subject_id", subject_params("test_the_activation_compiles_under_xla"))
def test_the_activation_compiles_under_xla(subject_id, assert_xla_matches_eager):
    layer = build_subject(subject_id)
    assert_xla_matches_eager(layer, sample_input(subject_id), atol=_ATOL, label=subject_id)


def _run_driver(backend: str) -> dict:
    env = dict(os.environ)
    env["KERAS_BACKEND"] = backend
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["MPLBACKEND"] = "Agg"
    env["PYTHONPATH"] = os.pathsep.join([str(_SRC), str(_REPO)])
    done = subprocess.run(
        [sys.executable, "-c", _DRIVER],
        env=env,
        cwd=str(_REPO),
        capture_output=True,
        text=True,
        timeout=900,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, f"driver printed no result (exit {done.returncode}):\n{done.stderr[-2000:]}"
    return json.loads(lines[-1][len("RESULT "):])


def test_the_backend_driver_runs():
    """The subprocess driver the JAX arm uses, run on the backend that is installed."""
    result = _run_driver("tensorflow")
    assert result["backend"] == "tensorflow"
    assert result["failures"] == {}, result["failures"]


def test_every_activation_compiles_under_jax():
    pytest.importorskip("jax")
    result = _run_driver("jax")
    assert result["backend"] == "jax"
    assert result["failures"] == {}, result["failures"]

