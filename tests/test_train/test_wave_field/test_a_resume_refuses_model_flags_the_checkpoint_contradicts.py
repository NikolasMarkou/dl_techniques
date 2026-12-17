"""A resumed wave-field run refuses a model flag that its checkpoint contradicts.

``--resume`` trains the checkpoint's own model and never calls the model factory,
so ``--num-layers``, ``--num-heads``, ``--field-size`` and
``--coupling-probability-type`` cannot change it. Each is refused when it differs
from the checkpoint's value, before a dataset is loaded or a directory is created,
and accepted when it is equal or left out.

Every checkpoint is a ``.keras`` file saved here, in the two forms the trainer
resumes from: a bare ``WaveFieldLLM`` and the ``CausalLanguageModel`` wrapper around
one. Each claim is driven through both entry points, ``main()`` and a
``TrainingConfig`` passed to ``train_wave_field_llm``. Nothing trains, and every
``save_dir`` is under ``tmp_path``.
"""

import json
import sys
import zipfile

import keras
import pytest

from dl_techniques.models.language.wave_field.model import WaveFieldLLM
from train.wave_field import pretrain as wf

from .._trainer_run_harness import _StubModel, run_trainer

FORMS = ("bare", "wrapper")
ENTRIES = ("cli", "python")

FLAGS = {
    "coupling_probability_type": "--coupling-probability-type",
    "num_layers": "--num-layers",
    "num_heads": "--num-heads",
    "field_size": "--field-size",
}

#: What the saved checkpoints hold. The coupling type is the non-default one, so a
#: flag that was left out but read as "softmax" shows up as a refusal.
SAVED = {
    "coupling_probability_type": "square_root_simplex",
    "num_layers": 1,
    "num_heads": 2,
    "field_size": 64,
}

#: One value per flag that differs from ``SAVED``.
OTHER = {
    "coupling_probability_type": "softmax",
    "num_layers": 6,
    "num_heads": 8,
    "field_size": 999,
}


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    """``{form: path}``: one small model, saved bare and in its wrapper."""
    root = tmp_path_factory.mktemp("checkpoints")
    wrapper = wf.create_wave_field_llm_model(wf.TrainingConfig(
        model_variant="tiny", vocab_size=128, max_seq_length=32, **SAVED,
    ))
    paths = {}
    for form, model in (("bare", wrapper.backbone), ("wrapper", wrapper)):
        paths[form] = str(root / f"{form}.keras")
        model.save(paths[form])
    return paths


@pytest.fixture(scope="module")
def older_checkpoint(tmp_path_factory):
    """A softmax checkpoint whose config has no ``coupling_probability_type`` key,
    as every checkpoint saved before that argument existed."""
    root = tmp_path_factory.mktemp("older")
    model = WaveFieldLLM.from_variant(
        "tiny", vocab_size=128, max_seq_len=32, depth=1, num_heads=2, field_size=64,
    )
    model.build((1, 32))
    saved, older = root / "saved.keras", root / "older.keras"
    model.save(saved)
    with zipfile.ZipFile(saved) as source, zipfile.ZipFile(older, "w") as target:
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename == "config.json":
                archive = json.loads(data)
                del archive["config"]["coupling_probability_type"]
                data = json.dumps(archive).encode()
            target.writestr(item, data)
    assert keras.models.load_model(older).coupling_probability_type == "softmax"
    return str(older)


class _Reached(Exception):
    """The run got to a step that a refused resume must never reach."""


@pytest.fixture
def nothing_may_start(monkeypatch):
    """Fail the test if the run loads anything or asks for its run directory."""
    for name in (
        "create_tokenizer",
        "load_train_val_datasets",
        "load_model_from_checkpoint",
        "create_nlp_callbacks",  # creates the run directory
    ):
        def reached(*args, _name=name, **kwargs):
            raise _Reached(_name)

        monkeypatch.setattr(wf, name, reached)


def _resume(monkeypatch, entry, path, save_dir, fields):
    """Start a run resumed from ``path`` with ``fields`` given, through ``entry``."""
    if entry == "python":
        return wf.train_wave_field_llm(wf.TrainingConfig(
            resume_from=path, save_dir=str(save_dir), **fields,
        ))
    argv = ["pretrain", "--resume", path, "--save-dir", str(save_dir)]
    for field, value in fields.items():
        argv += [FLAGS[field], str(value)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(wf, "setup_gpu", lambda **kwargs: None)
    return wf.main()


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("field", sorted(FLAGS))
def test_a_flag_that_differs_is_refused_before_any_data_or_directory(
    monkeypatch, tmp_path, nothing_may_start, checkpoints, field, form, entry,
):
    with pytest.raises(ValueError) as refusal:
        _resume(
            monkeypatch, entry, checkpoints[form], tmp_path / "save",
            {field: OTHER[field]},
        )

    message = str(refusal.value)
    assert FLAGS[field] in message
    assert f"asked for {OTHER[field]!r}" in message
    assert f"the checkpoint has {SAVED[field]!r}" in message
    assert list(tmp_path.iterdir()) == [], "a refused resume created a directory"


def test_one_refusal_names_every_flag_that_differs_and_no_other(
    monkeypatch, tmp_path, nothing_may_start, checkpoints,
):
    fields = {**OTHER, "num_heads": SAVED["num_heads"]}
    with pytest.raises(ValueError) as refusal:
        _resume(monkeypatch, "python", checkpoints["wrapper"], tmp_path / "save", fields)

    message = str(refusal.value)
    for field in ("coupling_probability_type", "num_layers", "field_size"):
        assert FLAGS[field] in message
    assert FLAGS["num_heads"] not in message


def test_a_flag_is_refused_when_no_model_config_can_be_read(
    monkeypatch, tmp_path, nothing_may_start,
):
    path = tmp_path / "unreadable.keras"
    path.write_bytes(b"not a zip archive")
    with pytest.raises(ValueError, match="--num-layers.*no WaveFieldLLM config"):
        _resume(monkeypatch, "python", str(path), tmp_path / "save", {"num_layers": 1})
    assert list(tmp_path.iterdir()) == [path], "a refused resume created a directory"


def _run_without_training(monkeypatch, tmp_path, start):
    """Run ``start()`` with data, callbacks and ``fit`` stubbed out and the real
    checkpoint loader in place. Returns ``(fit calls on the loaded model,
    config.json)``."""
    results_dir = tmp_path / "run"
    results_dir.mkdir()
    loaded_fit = _StubModel()
    real_load = wf.load_model_from_checkpoint

    def load(path):
        model, step = real_load(path)
        model.fit = loaded_fit.fit
        return model, step

    monkeypatch.setattr(wf, "load_model_from_checkpoint", load)
    run_trainer(
        monkeypatch, wf, lambda config, model_factory: start(), None, results_dir,
    )
    recorded = json.loads((results_dir / "config.json").read_text())
    return loaded_fit.fit_calls, recorded


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("fields", [{}, SAVED], ids=["no_flags", "matching_flags"])
def test_a_resume_runs_and_records_the_checkpoints_coupling_type(
    monkeypatch, tmp_path, checkpoints, fields, form, entry,
):
    fit_calls, recorded = _run_without_training(
        monkeypatch, tmp_path,
        lambda: _resume(monkeypatch, entry, checkpoints[form], tmp_path / "save", fields),
    )
    assert fit_calls == 1
    assert recorded["coupling_probability_type"] == "square_root_simplex"


def test_a_checkpoint_saved_before_the_argument_existed_resumes_as_softmax(
    monkeypatch, tmp_path, older_checkpoint,
):
    fit_calls, recorded = _run_without_training(
        monkeypatch, tmp_path,
        lambda: _resume(monkeypatch, "python", older_checkpoint, tmp_path / "save", {}),
    )
    assert fit_calls == 1
    assert recorded["coupling_probability_type"] == "softmax"


def test_a_checkpoint_saved_before_the_argument_existed_refuses_the_other_type(
    monkeypatch, tmp_path, nothing_may_start, older_checkpoint,
):
    with pytest.raises(ValueError, match="the checkpoint has 'softmax'"):
        _resume(
            monkeypatch, "python", older_checkpoint, tmp_path / "save",
            {"coupling_probability_type": "square_root_simplex"},
        )
    assert list(tmp_path.iterdir()) == [], "a refused resume created a directory"


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_fresh_run_without_the_flag_is_softmax(monkeypatch, tmp_path, entry):
    results_dir = tmp_path / "run"
    results_dir.mkdir()
    built = []
    real_train = wf.train_wave_field_llm

    def start(config, model_factory):
        def factory(resolved):
            built.append(resolved.coupling_probability_type)
            return model_factory(resolved)

        if entry == "python":
            fresh = wf.TrainingConfig(save_dir=str(tmp_path / "save"))
            return real_train(fresh, model_factory=factory)
        monkeypatch.setattr(
            sys, "argv", ["pretrain", "--save-dir", str(tmp_path / "save")],
        )
        monkeypatch.setattr(wf, "setup_gpu", lambda **kwargs: None)
        monkeypatch.setattr(
            wf, "train_wave_field_llm",
            lambda parsed: real_train(parsed, model_factory=factory),
        )
        return wf.main()

    run_trainer(monkeypatch, wf, start, None, results_dir)

    assert built == ["softmax"]
    recorded = json.loads((results_dir / "config.json").read_text())
    assert recorded["coupling_probability_type"] == "softmax"
