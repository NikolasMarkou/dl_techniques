"""``resume_interrupted=true`` for ``object_detection``, with a REAL SIGKILL and a mid-epoch backup: a resume trains on another stream and never replays.

A detection run has two pieces of state a restart could get wrong: the infinite train stream (a resumed ``fit`` starts a fresh iterator, which would replay
epoch 0's order and flips) and the instrument's inputs (the selection stream, which a resume must not move: the same weights would score another AP50). The loss
holds no state, so unlike a DINO run there is nothing else to restore, and ``checkpoint_args.backup_every_steps`` is ACCEPTED (D-046): this file is the proof
that the key resumes. One chain of two child processes (``_detection_child.py``, the marker protocol of ``test_backup_every_steps.run_child``, which SIGKILLs
the RECORDED PID at a ``@@AT`` marker) on 2 epochs of 3 batches with ``backup_every_steps=2``: process 1 is killed after 2 batches of epoch 1, right after a
mid-epoch copy (``completed_steps = 3 + 2``), process 2 resumes, runs the ONE batch the copy had not taken and finishes. What this file pins:

* **a resume must not replay**: process 2 trains on the stream ``DetectionBatches.with_stream`` gives for exactly the count its copy held, not on process 1's;
* **a resume must not leak**: the selection images are the same in both processes (the split follows the split seed, never the stream seed);
* **the weights and the step are the copy's**: process 2 starts at step 5 from weights that are neither the initial ones nor the end of epoch 0;
* **epoch zero is read once**: the resumed process reads it from the sidecar and never builds a clone, and the summary states the first process's number;
* **the CSV has one row per epoch** with the monitor and its twin, and the first process's row is kept as it was;
* ``resume_stream`` returns a stream and not ``data``, and keeps what the sequence checks.

NOT checked: a resumed run is not the unkilled run's trajectory (``resume_stream_exact`` is false), a GPU, a kill during a weight write
(``test_backup_every_steps``). The tests write only under ``tmp_path``.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from train.api import recipes, registry
from train.api.config import validate
from train.api.tasks import register_builtin_tasks
from train.api.tasks.object_detection import ObjectDetectionConfig, ObjectDetectionTrainer
from train.common.seed import set_seeds

from . import _detection_world as W
from . import _resume_protocol as protocol
from ._resume_protocol import csv_rows

CHILD = Path(__file__).resolve().parent / "_detection_child.py"

EPOCHS = W.TASK_EPOCHS
#: Batches of one epoch: the world's 12 fit images over the batch of 4 (asserted against the data by the first test).
STEPS = W.N_FIT // W.TASK_BATCH
KILL = (1, 2)
BACKUP = 2
#: ``completed_steps`` of the resume: epoch 0 and the two batches of epoch 1 the copy holds.
COMPLETED = STEPS + BACKUP
FIRST = 3        # the batches whose digest is compared
MARGIN, FLOOR = -1.0, 0


class Chain(protocol.ResumeChain):
    child_script = CHILD
    first = FIRST

    def __init__(self, root, name, mapping):
        super().__init__(root, name)
        self._mapping = mapping

    def mapping(self):
        return dict(self._mapping)

    def child_spec(self):
        return {"margin": MARGIN, "floor": FLOOR}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("detection_resume")
    built = W.write_world(root / "coco")
    W.built_cache(built, root / "cache")
    with pytest.MonkeyPatch.context() as patch:
        W.patch_the_recipe(patch, margin=MARGIN, floor=FLOOR)
        patch.setattr(registry, "MODELS", {})
        patch.setattr(registry, "TASKS", {})
        recipes.register_builtin_models()
        register_builtin_tasks()
        yield built, root


def request(world, **changes):
    built, root = world
    asked = W.task_request(built, root / "cache", "unused", **{"checkpoint_args.backup_every_steps": BACKUP, **changes})
    del asked["out"]
    return asked


def build(world, tmp_path):
    """``(trainer, resolved config, context, data)`` of this request in THIS process, seeded as the run seeds before it builds its data."""
    config = validate(ObjectDetectionConfig, {**request(world), "out": str(tmp_path / "expected")})
    trainer = ObjectDetectionTrainer(config)
    family, variant = registry.parse_model_name(config.model, task=trainer.task)
    resolved, context = trainer._resolve(trainer.describe_data(config), family, variant)
    set_seeds(resolved.seed)
    return trainer, resolved, context, trainer.build_data(resolved, context)


def stream_digests(ds):
    return [hashlib.sha256(np.asarray(images).tobytes()).hexdigest() for images, _ in ds.take(FIRST)]


@pytest.fixture(scope="module")
def chain(world, tmp_path_factory):
    """Kill inside epoch 1 after 2 batches (right after a mid-epoch copy), resume, finish: two processes."""
    run = Chain(tmp_path_factory.mktemp("resume_detection"), "object_detection", request(world))
    run.go("p1", f"@@AT {KILL[0]} {KILL[1]}", stop_at=list(KILL))
    run.go("p2", "@@DONE", resume=True)
    trainer, resolved, context, data = build(world, run.root)
    run.expected = {None: stream_digests(data.train_ds)}
    set_seeds(resolved.seed)
    run.expected[COMPLETED] = stream_digests(data.with_stream(COMPLETED).train_ds)
    run.data = data
    return run


def test_the_sizes_the_chain_counts_are_the_datas(chain):
    assert chain.data.steps_per_epoch == STEPS and chain.data.n_train == W.N_FIT and chain.data.n_select == W.N_SELECT


def test_the_kill_lands_between_two_batches_of_epoch_one_and_the_resume_starts_there(chain):
    last = chain.lines("batch", "p1")[-1]
    assert (last["epoch"], last["batch"]) == (KILL[0], KILL[1] - 1) and not chain.lines("train_end", "p1")
    epochs = {label: [row["epoch"] for row in chain.lines("epoch_begin", label)] for label in ("p1", "p2")}
    assert epochs == {"p1": [0, 1], "p2": [1]}


def test_the_step_count_is_absolute_and_a_resume_runs_only_the_batches_the_copy_had_not_taken(chain):
    begin = {(row["label"], row["epoch"]): row["iterations"] for row in chain.lines("epoch_begin")}
    assert begin == {("p1", 0): 0, ("p1", 1): STEPS, ("p2", 1): COMPLETED}, "the copy holds 2 batches of epoch 1: the step is 3 + 2, not the epoch's start"
    assert [row["iterations"] for row in chain.lines("train_end")] == [EPOCHS * STEPS]
    assert len([row for row in chain.lines("batch", "p2") if row["epoch"] == 1]) == STEPS - BACKUP, "the batch the copy had not taken, and no other"
    assert len(chain.lines("batch")) == EPOCHS * STEPS, "no batch was lost: the kill came right after a copy"
    for row in chain.lines("batch"):
        # `batch` counts from 0 in the resumed epoch, and the optimizer step starts at the copy's (the one batch of process 2 is step 5, batch 0 of its fit)
        start = COMPLETED if (row["label"], row["epoch"]) == ("p2", 1) else row["epoch"] * STEPS
        assert row["before"] == start + row["batch"], row


def test_the_csv_has_one_row_per_epoch_with_the_monitor_and_its_twin_and_the_first_rows_are_kept(chain):
    final = csv_rows(chain.run / "training_log.csv")
    assert [row["epoch"] for row in final] == [str(e) for e in range(EPOCHS)]
    assert {"val_map50", "val_map5095", "val_loss"} <= set(final[0]) and all(np.isfinite(float(row["val_map50"])) for row in final)
    assert [row["epoch"] for row in chain.after["p1"]["csv"]] == ["0"] and final[:1] == chain.after["p1"]["csv"], "a resume rewrote a finished epoch's row"


def test_the_summary_says_the_run_resumed_finished_and_names_the_killed_epoch_and_the_fresh_stream(chain):
    summary = json.loads((chain.run / "results_summary.json").read_text())
    assert summary["resumed_after_epochs"] == KILL[0] and summary["epochs_run"] == EPOCHS and summary["status"] == "ok" and summary["success"] is True
    assert (chain.run / "final_model.keras").is_file() and (chain.run / "best_model.keras").is_file() and summary["best_checkpoint_load_error"] is None
    assert any("fresh stream" in note and "resumed after epoch" in note for note in summary["notes"]), summary["notes"]
    assert any(f"epoch {KILL[0]} was killed after {BACKUP} of its {STEPS} batches" in note for note in summary["notes"]), summary["notes"]


def test_the_batch_process_two_trains_is_not_a_batch_of_process_one_and_is_the_stream_of_its_settled_count(chain):
    one, two = chain.digests("p1"), chain.digests("p2")
    assert len(one) == FIRST and len(set(one)) == FIRST and len(two) == STEPS - BACKUP, "the control: real batches (process 2 trains the one batch its copy had not taken)"
    assert not set(one) & set(two), "no replay"
    assert one == chain.expected[None][:len(one)]
    assert two == chain.expected[COMPLETED][:len(two)], "process 2 did not train on the stream of the steps its copy held"      # M: `resume_stream` returns `data`
    assert chain.expected[None] != chain.expected[COMPLETED]


def test_the_selection_images_are_the_same_in_every_process_and_are_the_datas(chain):
    rows = {row["label"]: row["rows"] for row in chain.lines("select")}
    assert set(rows) == {"p1", "p2"} and rows["p1"] == rows["p2"] == sorted(chain.data.select_ids.tolist())


def test_the_weights_and_the_step_a_resume_starts_from_are_the_mid_epoch_copys(chain):
    started = {row["label"]: row for row in chain.lines("restored")}
    ended = {row["epoch"]: row for row in chain.lines("epoch_state", "p1")}
    assert set(ended) == {0}, "process 1 was killed inside epoch 1"
    assert started["p2"]["iterations"] == COMPLETED and started["p1"]["iterations"] == 0
    assert started["p2"]["weights"] not in (started["p1"]["weights"], ended[0]["weights"]), "neither the initial weights nor the end of epoch 0"


def test_epoch_zero_is_read_once_and_a_resume_reads_it_from_the_sidecar(chain):
    first, second = (chain.root / "p1.log").read_text(errors="replace"), (chain.root / "p2.log").read_text(errors="replace")
    assert "epoch zero (the BatchNorm-calibrated clone" in first and "epoch zero (the BatchNorm-calibrated clone" not in second
    summary = json.loads((chain.run / "results_summary.json").read_text())
    assert summary["epoch_zero"]["map50"] == chain.after["p1"]["sidecar"]["initial"]["metrics"]["map50"]


def test_resume_stream_returns_a_stream_that_is_not_the_fresh_one_and_keeps_what_the_sequence_checks(world, tmp_path):
    trainer, resolved, context, data = build(world, tmp_path)
    replacement = trainer.resume_stream(resolved, data, COMPLETED)
    assert replacement is not data and replacement.train_ds is not data.train_ds, "None or `data` would be the replay"
    assert (replacement.steps_per_epoch, replacement.n_train, replacement.n_select, replacement.n_test) == (
        data.steps_per_epoch, data.n_train, data.n_select, data.n_test)
    assert replacement.seed == data.seed and replacement.stream_seed != data.stream_seed
    assert replacement.select_ids.tolist() == data.select_ids.tolist() and replacement.cache_digest == data.cache_digest
    set_seeds(resolved.seed)
    assert stream_digests(replacement.train_ds) != stream_digests(data.train_ds)
    assert trainer.resume_order and "fresh stream" in trainer.resume_order and trainer.resume_stream_exact is False
