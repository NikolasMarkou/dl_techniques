"""
``train.neural_hmm.compare_parameterizations``: the square-root against softmax experiment,
and ``train.neural_hmm.room_figures``, which its ``--figures`` flag calls.

* the room and its walks are the paper's, and each data stream is reproducible;
* a held-out walk with a triple unseen in training is refused before any fit;
* the clone-block reduction has the likelihood of the full ``K``-state HMM;
* the numpy scorer agrees with ``inference.forward_log_likelihood``;
* the metrics read 100% on the true model and less on a model with two poses merged;
* the rate selection and the pre-registered bar follow their written rules;
* a run resumes fit by fit and refuses another configuration;
* a tiny run goes end to end, writing only under its ``--output-dir``;
* ``--figures`` draws that run into ``visualizations/`` without training and without changing any
  other file, the numbers in its titles equal an independent scoring of the saved fits, and a
  directory it cannot draw is refused before anything is written.
"""

import hashlib
import json
import pathlib
import shutil
from typing import Any, Dict, List

import keras
import numpy as np
import pytest
from scipy.spatial import procrustes

from dl_techniques.models.probabilistic.neural_hmm import inference
from dl_techniques.utils.dtype_policy import mask_sentinel
from train.neural_hmm import compare_parameterizations as cp
from train.neural_hmm import hmm_figures as hf
from train.neural_hmm import room_figures as rf

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def _random_model(support: np.ndarray, clones: int, seed: int = 0):
    """Return ``(keep, supported, p)`` with random rows on the support."""
    keep, supported = cp.clone_masks(support, clones)
    p = np.random.default_rng(seed).uniform(0.05, 1.0, keep.shape) * keep
    return keep, supported, p / p.sum(axis=-1, keepdims=True)


def _walk(steps: int = 3000, seed: int = 3, room: cp.Room = None) -> cp.Walk:
    return cp.sample_walk(room or cp.Room(), steps, np.random.default_rng(seed))


# ---------------------------------------------------------------------
# The room and the walks
# ---------------------------------------------------------------------


class TestRoom:
    def test_eighty_poses_and_nine_symbols(self):
        room = cp.Room()
        assert room.n_poses == 80
        assert sorted(set(room.symbol_of.tolist())) == list(range(9))

    def test_poses_per_symbol(self):
        counts = np.bincount(cp.Room().symbol_of, minlength=9)
        # corners NW NE SW SE, walls N S W E, interior
        assert counts.tolist() == [4, 4, 4, 4, 12, 12, 8, 8, 24]

    def test_only_the_six_interior_cells_share_the_ninth_symbol(self):
        room = cp.Room()
        cells = {pose // 4 for pose in np.flatnonzero(room.symbol_of == 8)}
        assert cells == {row * 5 + col for row in (1, 2) for col in (1, 2, 3)}

    def test_turns_cycle_the_four_headings_in_place(self):
        room = cp.Room()
        for action in (0, 1):
            pose = np.arange(80)
            seen = [pose]
            for _ in range(4):
                pose = room.successor[action, pose]
                seen.append(pose)
                assert (pose // 4 == np.arange(80) // 4).all()
            assert (seen[4] == seen[0]).all()
            assert all((seen[i] != seen[0]).all() for i in (1, 2, 3))
        assert (room.successor[1, room.successor[0]] == np.arange(80)).all()

    def test_forward_is_blocked_exactly_at_the_walls(self):
        room = cp.Room()
        for row in range(4):
            for col in range(5):
                for heading, (down, right) in enumerate(cp.HEADINGS):
                    pose = (row * 5 + col) * 4 + heading
                    target = (row + down, col + right)
                    if 0 <= target[0] < 4 and 0 <= target[1] < 5:
                        assert room.successor[2, pose] == (target[0] * 5 + target[1]) * 4 + heading
                    else:
                        assert room.successor[2, pose] == pose


class TestWalks:
    def test_a_walk_follows_the_room(self):
        room = cp.Room()
        walk = _walk(500)
        assert len(walk.poses) == len(walk.symbols) == 501 and len(walk.actions) == 500
        assert (walk.poses[1:] == room.successor[walk.actions, walk.poses[:-1]]).all()
        assert (walk.symbols == room.symbol_of[walk.poses]).all()

    def test_a_stream_is_reproducible_and_the_streams_differ(self):
        def draw(seed, tag, w):
            return cp.sample_walk(cp.Room(), 400, cp.stream(seed, tag, w)).poses

        base = draw(42, cp.STREAM_TRAIN, 0)
        assert (base == draw(42, cp.STREAM_TRAIN, 0)).all()
        for other in ((42, cp.STREAM_TRAIN, 1), (43, cp.STREAM_TRAIN, 0), (42, cp.STREAM_VALIDATION, 0),
                      (42, cp.STREAM_TEST, 0)):
            assert (base != draw(*other)).any(), other

    def test_the_held_out_walks_do_not_depend_on_how_many_walks_are_trained(self):
        one, three = cp.prepare_walks(42, 1), cp.prepare_walks(42, 3)
        assert (one.validation.poses == three.validation.poses).all()
        assert (one.test.poses == three.test.poses).all()
        assert (one.train[0].poses == three.train[0].poses).all()
        assert (three.train[0].poses != three.train[1].poses).any()
        assert (one.validation.poses != one.test.poses).any()

    def test_the_walk_lengths_are_the_protocols(self):
        walks = cp.prepare_walks(42, 1)
        assert len(walks.train[0].actions) == 20_000
        assert len(walks.validation.actions) == len(walks.test.actions) == 4_000

    def test_chunks_are_windows_of_the_walk(self):
        walk = _walk(300)
        codes = cp.draw_chunks(walk, 50, np.random.default_rng(1))
        assert codes.shape == (50, 33) and codes.dtype == np.int32
        windows = {
            tuple(cp.encode(walk.actions[None, s:s + 32], walk.symbols[None, s:s + 33])[0]) for s in range(300 - 31)
        }
        assert all(tuple(row) in windows for row in codes)

    def test_a_code_carries_the_action_and_both_symbols(self):
        codes = cp.encode(np.array([[2, 0]]), np.array([[8, 3, 5]]))
        assert codes.tolist() == [[8 * 9 + 8, 2 * 81 + 8 * 9 + 3, 0 * 81 + 3 * 9 + 5]]
        assert (codes % 9).tolist() == [[8, 3, 5]]


class TestTheTripleRefusal:
    def test_a_walk_inside_the_support_is_accepted(self):
        walk = _walk()
        cp.refuse_unseen_triples(cp.transition_support(walk), walk, "test")

    def test_the_unseen_triple_is_named(self):
        walk = _walk()
        support = cp.transition_support(walk)
        action, before, after = walk.actions[7], walk.symbols[7], walk.symbols[8]
        support[action, before, after] = False
        first = int(np.flatnonzero(~support[walk.actions, walk.symbols[:-1], walk.symbols[1:]])[0])
        with pytest.raises(ValueError) as error:
            cp.refuse_unseen_triples(support, walk, "validation")
        message = str(error.value)
        assert "validation walk" in message
        assert f"symbol {walk.symbols[first]}, action {cp.ACTIONS[walk.actions[first]]}" in message
        assert f"symbol {walk.symbols[first + 1]}" in message and f"at step {first + 1}" in message

    def test_no_fit_and_no_directory_before_the_refusal(self, monkeypatch, tmp_path):
        monkeypatch.setattr(cp, "TRAIN_STEPS", 5)
        monkeypatch.setattr(cp, "run_fit", lambda *a, **k: pytest.fail("a fit started"))
        with pytest.raises(ValueError, match="which the training walk never shows"):
            cp.main(["--output-dir", str(tmp_path / "run"), "--walks", "1"])
        assert not (tmp_path / "run").exists()


class TestCloneMasks:
    def test_a_clone_may_reach_exactly_the_clones_of_the_symbols_seen(self):
        support = cp.transition_support(_walk(150))
        keep, supported = cp.clone_masks(support, 2)
        for a in range(3):
            for source in range(18):
                row = support[a, source // 2]
                assert supported[a, source] == row.any()
                if row.any():
                    assert (keep[a, source] == np.repeat(row, 2)).all()

    def test_a_row_without_support_is_reported_and_buildable(self):
        support = cp.transition_support(_walk())
        support[2, 4] = False
        keep, supported = cp.clone_masks(support, 2)
        assert not supported[2, 8:10].any() and supported.sum() == supported.size - 2
        assert keep[2, 8:10].all()


# ---------------------------------------------------------------------
# The reduction, the model and the scorer
# ---------------------------------------------------------------------


def _full_form(p: np.ndarray, actions: np.ndarray, symbols: np.ndarray, clones: int, dtype: str):
    """Return ``(log_pi, log_A, log_emit, mask)`` of the unreduced ``K``-state problem."""
    batch, length = actions.shape
    k = 9 * clones
    off = mask_sentinel(dtype)
    with np.errstate(divide="ignore"):
        log_p = np.where(p > 0, np.log(p), off)
    log_A = np.zeros((batch, length + 1, k, k))
    log_A[:, 1:] = log_p[actions]
    emits = np.arange(k)[None, None, :] // clones == symbols[:, :, None]
    log_emit = np.where(emits, 0.0, off)
    log_pi = np.where(emits[:, 0], -np.log(clones), off)
    mask = np.ones((batch, length + 1))
    return tuple(x.astype(dtype) for x in (log_pi, log_A, log_emit, mask))


class TestTheBlockReduction:
    CLONES = 3

    def _problem(self):
        room = cp.Room(3, 3)
        walk = _walk(4000, room=room)
        keep, _, p = _random_model(cp.transition_support(walk), self.CLONES)
        starts = np.array([11, 402])
        steps = starts[:, None] + np.arange(10)
        return p, walk.actions[steps[:, :-1]], walk.symbols[steps]

    def test_it_has_the_likelihood_of_the_full_hmm(self):
        p, actions, symbols = self._problem()
        full = keras.ops.convert_to_numpy(inference.forward_log_likelihood(
            *_full_form(p, actions, symbols, self.CLONES, "float64")))
        with np.errstate(divide="ignore"):
            log_p = np.where(p > 0, np.log(p), mask_sentinel("float64"))
        blocks = cp.gather_blocks(
            keras.ops.convert_to_tensor(log_p, dtype="float64"), cp.encode(actions, symbols), self.CLONES)
        reduced = keras.ops.convert_to_numpy(inference.forward_log_likelihood(
            np.full((2, self.CLONES), -np.log(self.CLONES)), blocks, np.zeros((2, 10, self.CLONES)), np.ones((2, 10))))
        assert blocks.shape == (2, 10, 3, 3)
        assert full.dtype == reduced.dtype == np.float64
        assert np.isfinite(full).all() and (full > -100).all()
        np.testing.assert_allclose(reduced, full, atol=1e-10, rtol=0)

    def test_the_numpy_scorer_has_the_likelihood_of_forward_log_likelihood(self):
        p, actions, symbols = self._problem()
        library = keras.ops.convert_to_numpy(inference.forward_log_likelihood(
            *_full_form(p, actions, symbols, self.CLONES, "float32")))
        np.testing.assert_allclose(cp.filter_clones(p, actions, symbols)[1], library, atol=1e-4, rtol=0)

    def test_the_numpy_beliefs_are_the_librarys_filtering_beliefs(self):
        p, actions, symbols = self._problem()
        library = keras.ops.convert_to_numpy(inference.filtering_beliefs(
            *_full_form(p, actions, symbols, self.CLONES, "float64"))).reshape(2, 10, 9, self.CLONES)
        inside = np.take_along_axis(library, symbols[:, :, None, None], axis=2)[:, :, 0]
        np.testing.assert_allclose(cp.filter_clones(p, actions, symbols)[0], inside, atol=1e-10, rtol=0)


@pytest.mark.parametrize("arm", cp.ARMS)
class TestTheModel:
    CLONES = 2

    def _model(self, arm: str, lam: float = 0.0):
        walk = _walk()
        keep, _ = cp.clone_masks(cp.transition_support(walk), self.CLONES)
        p = cp.initial_probabilities(keep, np.random.default_rng(5))
        model = cp.CloneHMM(keep, self.CLONES, arm, lam=lam)
        model.build((None, 33))
        cp.assign_probabilities(model, p, keep)
        return model, keep, p, cp.draw_chunks(walk, 8, np.random.default_rng(2))

    def test_both_arms_start_at_the_drawn_probabilities(self, arm):
        model, keep, p, _ = self._model(arm)
        read = cp.probabilities_of(model, keep)
        assert (read[~keep] == 0).all()
        np.testing.assert_allclose(read, p, atol=1e-5, rtol=0)

    def test_the_numpy_probabilities_are_the_layers(self, arm):
        model, keep, _, _ = self._model(arm)
        layer = model.transitions[1]
        log_A = keras.ops.convert_to_numpy(layer(np.zeros((1, 1, 1), "float32"))[1])[0, 0]
        np.testing.assert_allclose(cp.probabilities_of(model, keep)[1], np.exp(log_A), atol=1e-6, rtol=0)

    def test_the_loss_is_nats_per_predicted_observation(self, arm):
        model, keep, _, codes = self._model(arm)
        symbols = codes % 9
        actions = codes[:, 1:] // 81
        expected = -cp.filter_clones(cp.probabilities_of(model, keep), actions, symbols)[1].mean() / 32
        loss = float(model.compute_loss(x=codes, y_pred=model(codes)))
        assert loss == pytest.approx(expected, abs=1e-4)

    def test_lam_adds_the_entropy_of_the_mean_filtering_belief(self, arm):
        model, keep, _, codes = self._model(arm)
        plain = float(model.compute_loss(x=codes, y_pred=model(codes)))
        model.lam = 0.7
        with_entropy = float(model.compute_loss(x=codes, y_pred=model(codes)))
        symbols = codes % 9
        beliefs = cp.filter_clones(cp.probabilities_of(model, keep), codes[:, 1:] // 81, symbols)[0]
        mass = np.zeros((9, self.CLONES))
        np.add.at(mass, symbols.reshape(-1), beliefs.reshape(-1, self.CLONES))
        mean = mass.reshape(-1) / mass.sum()
        entropy = -(mean[mean > 0] * np.log(mean[mean > 0])).sum()
        assert entropy > 1.0
        assert with_entropy - plain == pytest.approx(0.7 * entropy, abs=1e-3)

    def test_saved_weights_load_into_a_fresh_model(self, arm, tmp_path):
        model, keep, _, _ = self._model(arm)
        model.save_weights(tmp_path / "fit.weights.h5")
        fresh = cp.CloneHMM(keep, self.CLONES, arm)
        fresh.build((None, 33))
        assert (cp.probabilities_of(fresh, keep) != cp.probabilities_of(model, keep)).any()
        fresh.load_weights(tmp_path / "fit.weights.h5")
        np.testing.assert_array_equal(cp.probabilities_of(fresh, keep), cp.probabilities_of(model, keep))


class TestTheSharedStart:
    def test_rows_are_distributions_on_the_support_and_no_entry_is_below_the_floor(self):
        keep, _ = cp.clone_masks(cp.transition_support(_walk()), 32)
        p = cp.initial_probabilities(keep, np.random.default_rng(0))
        np.testing.assert_allclose(p.sum(axis=-1), 1.0, atol=1e-12, rtol=0)
        assert (p[~keep] == 0).all()
        assert p[keep].min() >= 0.99e-30
        # The floor is reached: at a concentration of 2.5 / n some draws fall below it.
        assert (p[keep] < 1.01e-30).any()
        assert (np.float32(2.0) * np.sqrt(p[keep]).astype(np.float32) > 0).all()

    def test_it_is_a_function_of_the_stream(self):
        keep, _ = cp.clone_masks(cp.transition_support(_walk()), 2)
        first = cp.initial_probabilities(keep, cp.stream(42, cp.STREAM_INIT, 1))
        assert (first == cp.initial_probabilities(keep, cp.stream(42, cp.STREAM_INIT, 1))).all()
        assert (first != cp.initial_probabilities(keep, cp.stream(42, cp.STREAM_INIT, 2))).any()


class TestProbabilitiesFromWeights:
    keep = np.array([[True, True, False], [True, True, True]])

    def test_square_root_reads_the_squares_whatever_the_sign(self):
        u = np.array([[-1.0, 3.0, 9.0], [0.0, -2.0, 0.0]])
        p = cp.probabilities_from_weights(u, self.keep, "square_root")
        np.testing.assert_allclose(p, [[0.1, 0.9, 0.0], [0.0, 1.0, 0.0]], atol=1e-15, rtol=0)

    def test_an_all_zero_row_is_uniform_over_its_allowed_entries(self):
        p = cp.probabilities_from_weights(np.zeros((2, 3)), self.keep, "square_root")
        np.testing.assert_allclose(p, [[0.5, 0.5, 0.0], [1 / 3, 1 / 3, 1 / 3]], atol=1e-15, rtol=0)

    def test_softmax_masks_before_it_normalizes(self):
        z = np.array([[0.0, np.log(3.0), 50.0], [0.0, 0.0, 0.0]])
        p = cp.probabilities_from_weights(z, self.keep, "softmax")
        np.testing.assert_allclose(p, [[0.25, 0.75, 0.0], [1 / 3, 1 / 3, 1 / 3]], atol=1e-15, rtol=0)


# ---------------------------------------------------------------------
# The metrics
# ---------------------------------------------------------------------


def _pose_model(room: cp.Room, clones: int, clones_of: Dict[int, List[int]]) -> np.ndarray:
    """Return the true model: the clones of a pose move uniformly into the clones of its successor."""
    p = np.zeros((3, 9 * clones, 9 * clones))
    for pose, sources in clones_of.items():
        for a in range(3):
            targets = clones_of[int(room.successor[a, pose])]
            p[a][np.ix_(sources, targets)] = 1.0 / len(targets)
    return p


def _even_clones(room: cp.Room, clones: int = 24) -> Dict[int, List[int]]:
    """Split the 24 clones of each symbol evenly over the 24, 12, 8 or 4 poses that show it."""
    clones_of: Dict[int, List[int]] = {}
    for symbol in range(9):
        poses = np.flatnonzero(room.symbol_of == symbol)
        for pose, share in zip(poses, np.split(np.arange(clones) + symbol * clones, len(poses))):
            clones_of[int(pose)] = share.tolist()
    return clones_of


class TestTheMetrics:
    @pytest.fixture(scope="class")
    def walks(self):
        return cp.prepare_walks(42, 1)

    def test_the_true_model_recovers_every_transition(self, walks):
        clones_of = _even_clones(walks.room)
        p = _pose_model(walks.room, 24, clones_of)
        metrics = cp.recovery_metrics(p, np.ones((3, 216), bool), walks.room, walks.test)
        assert metrics["active_clones"] == 216
        assert metrics["pairs"] == metrics["pairs_recovered"] == 648
        assert metrics["recovered"] == 1.0 and metrics["exact"] is True
        assert metrics["pairs_without_support"] == 0

    def test_the_true_model_scores_the_floor(self, walks):
        # Each pose owns the same share of its symbol's clones, so the uniform belief over
        # clones is the uniform belief over poses.
        p = _pose_model(walks.room, 24, _even_clones(walks.room))
        floor = cp.floor_bits(walks.room, walks.test)
        assert 0.005 < floor < 0.03
        assert cp.nll_bits(p, walks.test) == pytest.approx(floor, abs=1e-12)

    def test_two_poses_merged_into_one_clone_are_not_exact(self, walks):
        room = walks.room
        clones_of = _even_clones(room)
        first, second = np.flatnonzero(room.symbol_of == 8)[:2]
        p = _pose_model(room, 24, clones_of)
        merged, dropped = clones_of[int(first)][0], clones_of[int(second)][0]
        # Every arrival at the second pose's clone goes to the first pose's clone instead.
        p[:, :, merged] += p[:, :, dropped]
        p[:, :, dropped] = 0.0
        p[:, merged] = 0.5 * (p[:, merged] + p[:, dropped])
        p[:, dropped] = 0.0
        p[:, dropped, merged] = 1.0
        metrics = cp.recovery_metrics(p, np.ones((3, 216), bool), room, walks.test)
        assert 0 < metrics["pairs_recovered"] < metrics["pairs"]
        assert 0.5 < metrics["recovered"] < 1.0 and metrics["exact"] is False

    def test_a_pair_without_support_is_counted_and_not_recovered(self, walks):
        p = _pose_model(walks.room, 24, _even_clones(walks.room))
        supported = np.ones((3, 216), bool)
        supported[2, 8 * 24] = False
        metrics = cp.recovery_metrics(p, supported, walks.room, walks.test)
        assert metrics["pairs"] == 648 and metrics["pairs_without_support"] == 1
        assert metrics["pairs_recovered"] == 647 and metrics["exact"] is False

    def test_a_row_without_support_is_not_credited_with_clone_zero(self):
        """An all-masked row has argmax 0, and clone 0 may carry the right label."""
        room = cp.Room()
        corner = 0  # pose 0: north-west corner facing north, blocked forward, so its own successor
        walk = cp.Walk(np.full(6, corner), np.full(5, 2), np.zeros(6, dtype=np.int64))
        p = np.zeros((3, 9, 9))
        p[2, 0, 0] = 1.0
        supported = np.zeros((3, 9), bool)
        supported[2, 0] = True
        metrics = cp.recovery_metrics(p, supported, room, walk)
        assert metrics == {"active_clones": 1, "pairs": 3, "pairs_recovered": 1, "pairs_without_support": 2,
                           "recovered": 1 / 3, "exact": False}

    def test_one_unit_of_mass_is_not_in_use(self):
        room = cp.Room()
        walk = cp.Walk(np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(1, dtype=np.int64))
        metrics = cp.recovery_metrics(np.ones((3, 9, 9)), np.ones((3, 9), bool), room, walk)
        assert metrics["active_clones"] == 0 and metrics["pairs"] == 0
        assert metrics["recovered"] == 0.0 and metrics["exact"] is False

    def test_a_walk_no_path_allows_scores_infinity(self, walks):
        assert cp.nll_bits(np.zeros((3, 18, 18)), walks.test) == float("inf")


# ---------------------------------------------------------------------
# Selection and the bar
# ---------------------------------------------------------------------


def _row(phase: str, walk: int, arm: str, rate: float, lam: float = 0.0, *, val: float = 1.0,
         recovered: float = 0.5, nonfinite: bool = False) -> Dict[str, Any]:
    return {
        "phase": phase, "walk": walk, "arm": arm, "rate": rate, "lam": lam, "nonfinite": nonfinite,
        "val_nll_bits": None if nonfinite else val, "test_nll_bits": None if nonfinite else val + 0.01,
        "recovered": recovered, "exact": recovered == 1.0, "active_clones": 100, "pairs": 300,
        "pairs_recovered": int(300 * recovered), "pairs_without_support": 0,
        "val_floor_bits": 0.016, "test_floor_bits": 0.015,
    }


def _grid(recovered: Dict[str, List[float]], walks: int = 5) -> List[Dict[str, Any]]:
    """A full grid whose middle rate has the best validation NLL and holds ``recovered``."""
    return [
        _row("grid", w, arm, rate, val=0.1 if i == 1 else 0.5,
             recovered=recovered[arm][w] if i == 1 else 0.999)
        for w in range(walks) for arm in cp.ARMS for i, rate in enumerate(cp.RATES[arm])
    ]


class TestSelectionAndTheBar:
    def test_one_rate_per_arm_by_the_mean_over_the_walks(self):
        rows = []
        for w in range(5):
            # 0.2 wins on four walks and loses badly on the fifth; 0.6 has the best mean.
            rows.append(_row("grid", w, "square_root", 0.2, val=5.0 if w == 4 else 0.10))
            rows.append(_row("grid", w, "square_root", 0.6, val=0.20))
            rows.append(_row("grid", w, "square_root", 2.0, val=0.90))
        assert cp.select_rates(rows, 5)["square_root"]["rate"] == 0.6

    def test_a_rate_with_one_non_finite_fit_does_not_count(self):
        rows = []
        for w in range(5):
            rows.append(_row("grid", w, "softmax", 0.03, val=0.40))
            rows.append(_row("grid", w, "softmax", 0.1, val=0.01, nonfinite=w == 2))
            rows.append(_row("grid", w, "softmax", 0.3, val=0.30))
        selection = cp.select_rates(rows, 5)["softmax"]
        assert selection["rate"] == 0.3 and set(selection["mean_val_nll_bits"]) == {"0.03", "0.3"}

    def test_no_rate_is_selected_while_a_fit_is_missing(self):
        rows = _grid({arm: [0.5] * 5 for arm in cp.ARMS})
        selection = cp.select_rates(rows[1:], 5)
        assert selection["square_root"]["rate"] is None and not selection["square_root"]["complete"]
        assert selection["softmax"]["rate"] == 0.1

    def test_four_walks_with_more_meet_the_bar(self):
        summary = cp.summarize(_grid({"square_root": [1, 1, 1, 1, 0.2], "softmax": [0.8] * 5}), 5)
        assert summary["bar"]["outcome"] == "MET" and summary["bar"]["walks_with_more"] == 4

    def test_a_tie_is_not_more(self):
        summary = cp.summarize(_grid({"square_root": [1, 1, 1, 0.8, 0.2], "softmax": [0.8] * 5}), 5)
        assert summary["bar"]["more_per_walk"] == [True, True, True, False, False]
        assert summary["bar"]["outcome"] == "MISSED"

    def test_the_bar_reads_the_selected_rate_of_each_arm(self):
        # The rates that were not selected recover 0.999 everywhere and must not be read.
        summary = cp.summarize(_grid({"square_root": [0.9] * 5, "softmax": [0.5] * 5}), 5)
        assert summary["arms"]["square_root"]["rate"] == 0.6 and summary["arms"]["softmax"]["rate"] == 0.1
        assert summary["arms"]["square_root"]["mean"]["recovered"] == pytest.approx(0.9)
        assert summary["bar"]["walks_with_more"] == 5

    def test_the_bar_is_not_evaluated_on_another_number_of_walks(self):
        summary = cp.summarize(_grid({arm: [0.5] * 3 for arm in cp.ARMS}, walks=3), 3)
        assert summary["bar"]["outcome"] == "NOT_EVALUATED"

    def test_the_bar_is_not_evaluated_without_a_selection(self):
        summary = cp.summarize(_grid({arm: [0.5] * 5 for arm in cp.ARMS})[1:], 5)
        assert summary["bar"]["outcome"] == "NOT_EVALUATED" and "square_root" in summary["bar"]["reason"]

    def test_the_consolidation_table(self):
        rows = _grid({arm: [0.5] * 5 for arm in cp.ARMS})
        rate = 0.6 * cp.CONSOLIDATION_RATE_FRACTION
        rows += [_row("consolidation", w, "square_root", rate, lam, recovered=0.7 if lam else 0.6)
                 for w in range(5) for lam in (0.1, 0.0)]
        table = cp.summarize(rows, 5)["consolidation"]
        assert table["complete"] and table["rate"] == pytest.approx(0.06)
        assert table["table"]["before"]["mean"]["recovered"] == pytest.approx(0.5)
        assert table["table"]["lam0.1"]["mean"]["recovered"] == pytest.approx(0.7)
        assert table["table"]["lam0"]["mean"]["recovered"] == pytest.approx(0.6)
        assert not cp.summarize(rows[:-1], 5)["consolidation"]["complete"]


# ---------------------------------------------------------------------
# The run directory
# ---------------------------------------------------------------------


class TestResume:
    @pytest.fixture
    def fitted(self, monkeypatch) -> List[Any]:
        """Replace the fit by a stub and return the list of specs it was called with."""
        calls: List[Any] = []

        def fake(spec, walks, args, weights_path, label):
            calls.append(spec)
            return {**_row(spec.phase, spec.walk, spec.arm, spec.rate, spec.lam), "wall_seconds": 0.0}

        monkeypatch.setattr(cp, "run_fit", fake)
        return calls

    def test_a_second_run_fits_nothing(self, fitted, tmp_path):
        argv = ["--output-dir", str(tmp_path), "--walks", "2"]
        cp.main(argv)
        assert len(fitted) == 2 * 6 + 2 * 2
        fitted.clear()
        cp.main(argv)
        assert fitted == []

    def test_only_the_missing_fit_runs_again(self, fitted, tmp_path):
        argv = ["--output-dir", str(tmp_path), "--walks", "2"]
        cp.main(argv)
        rows = (tmp_path / "rows.jsonl").read_text().splitlines(keepends=True)
        (tmp_path / "rows.jsonl").write_text("".join(rows[:3] + rows[4:]))
        fitted.clear()
        cp.main(argv)
        assert [spec.key for spec in fitted] == [cp.row_key(json.loads(rows[3]))]

    def test_a_row_cut_short_by_a_kill_is_dropped_and_its_fit_runs_again(self, fitted, tmp_path):
        argv = ["--output-dir", str(tmp_path), "--walks", "1"]
        cp.main(argv)
        text = (tmp_path / "rows.jsonl").read_text()
        (tmp_path / "rows.jsonl").write_text(text[:-40])
        fitted.clear()
        cp.main(argv)
        assert len(fitted) == 1
        assert len(cp.read_rows(tmp_path)) == 8

    @pytest.mark.parametrize("change", (["--updates", "50"], ["--seed", "7"], ["--clones-per-symbol", "4"],
                                        ["--walks", "2"], ["--pilot"]))
    def test_another_configuration_is_refused(self, fitted, tmp_path, change):
        cp.main(["--output-dir", str(tmp_path), "--walks", "1"])
        before = (tmp_path / "rows.jsonl").read_bytes()
        fitted.clear()
        argv = ["--output-dir", str(tmp_path), "--walks", "1", *change]
        with pytest.raises(ValueError, match="holds a run with another configuration"):
            cp.main(argv)
        assert fitted == [] and (tmp_path / "rows.jsonl").read_bytes() == before

    def test_rows_without_a_config_are_refused(self, fitted, tmp_path):
        (tmp_path / "rows.jsonl").write_text("")
        with pytest.raises(ValueError, match="no config.json"):
            cp.main(["--output-dir", str(tmp_path), "--walks", "1"])

    def test_no_consolidation_without_a_finite_square_root_rate(self, monkeypatch, tmp_path):
        calls: List[Any] = []

        def fake(spec, walks, args, weights_path, label):
            calls.append(spec)
            bad = spec.arm == "square_root"
            return {**_row(spec.phase, spec.walk, spec.arm, spec.rate, spec.lam, nonfinite=bad), "wall_seconds": 0.0}

        monkeypatch.setattr(cp, "run_fit", fake)
        summary = cp.main(["--output-dir", str(tmp_path), "--walks", "1"])
        assert {spec.phase for spec in calls} == {"grid"} and len(calls) == 6
        assert "consolidation" not in summary and summary["selection"]["square_root"]["rate"] is None


class TestSpecs:
    def _args(self, *argv: str):
        return cp._build_parser().parse_args(["--output-dir", "unused", *argv])

    def test_the_default_grid_is_thirty_fits_of_two_thousand_updates(self):
        specs = cp.grid_specs(self._args())
        assert len(specs) == len({spec.key for spec in specs}) == len({spec.filename for spec in specs}) == 30
        assert {spec.updates for spec in specs} == {2000} and {spec.start_from for spec in specs} == {None}

    def test_consolidation_continues_from_the_square_root_fit_of_the_same_walk(self):
        args = self._args()
        specs = cp.consolidation_specs(args, 0.6)
        assert len(specs) == len({spec.filename for spec in specs}) == 10
        for spec in specs:
            assert spec.arm == "square_root" and spec.updates == 1000
            assert spec.rate == pytest.approx(0.06) and spec.lam in (0.1, 0.0)
            assert spec.start_from.name == f"grid_w{spec.walk}_square_root_0.6_lam0.weights.h5"

    def test_the_pilot_runs_the_middle_rates_and_one_short_entropy_fit(self):
        specs = cp.pilot_specs(self._args("--pilot"))
        assert [(s.walk, s.arm, s.lam, s.updates) for s in specs] == [
            (0, "square_root", 0.0, 2000), (0, "softmax", 0.0, 2000), (0, "square_root", 0.1, 100)]
        assert [s.rate for s in specs] == pytest.approx([0.6, 0.1, 0.06])
        assert specs[2].start_from.name == specs[0].filename


# ---------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------


class TestEndToEnd:
    def test_a_tiny_run_writes_its_rows_and_its_summary(self, tmp_path):
        out = tmp_path / "run"
        summary = cp.main(["--output-dir", str(out), "--clones-per-symbol", "2", "--updates", "20", "--walks", "1"])
        rows = cp.read_rows(out)
        assert [(r["phase"], r["arm"], r["lam"], r["updates"]) for r in rows] == (
            [("grid", "square_root", 0.0, 20)] * 3 + [("grid", "softmax", 0.0, 20)] * 3
            + [("consolidation", "square_root", 0.1, 10), ("consolidation", "square_root", 0.0, 10)])
        for row in rows:
            assert not row["nonfinite"], row
            assert row["val_nll_bits"] > row["val_floor_bits"] > 0
            assert row["test_nll_bits"] > row["test_floor_bits"] > 0
            assert 0 <= row["recovered"] <= 1 and row["active_clones"] <= 18
            assert row["head"] and "CUDA_VISIBLE_DEVICES" in row["device"]
        assert len(list((out / "fits").glob("*.weights.h5"))) == 8
        assert summary == json.loads((out / "summary.json").read_text())
        assert summary["consolidation"]["complete"] and summary["bar"]["outcome"] == "NOT_EVALUATED"
        assert {p.name for p in out.iterdir()} == {"config.json", "fits", "rows.jsonl", "summary.json"}
        assert {p.name for p in tmp_path.iterdir()} == {"run"}
        assert REPO_ROOT / "results" not in out.resolve().parents

    def test_the_pilot_records_timing_and_no_score(self, tmp_path):
        summary = cp.main(["--output-dir", str(tmp_path), "--pilot", "--clones-per-symbol", "2", "--updates", "6"])
        rows = cp.read_rows(tmp_path)
        assert [(r["arm"], r["lam"], r["updates"]) for r in rows] == [
            ("square_root", 0.0, 6), ("softmax", 0.0, 6), ("square_root", 0.1, 3)]
        scores = {"val_nll_bits", "test_nll_bits", "recovered", "exact", "active_clones", "pairs_recovered"}
        for row in rows:
            assert not scores & row.keys()
            assert row["seconds_per_update"] > 0 and row["peak_rss_mib"] > 0
        assert summary["all_finite"] and summary["projected_hours"]["total"] > 0


@pytest.mark.parametrize("flag,value", (("--updates", "1"), ("--walks", "0"), ("--clones-per-symbol", "0")))
def test_a_count_out_of_range_exits_2(flag, value, tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cp.main(["--output-dir", str(tmp_path / "run"), flag, value])
    assert exit_info.value.code == 2
    assert flag in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


# ---------------------------------------------------------------------
# The figures of a finished run
# ---------------------------------------------------------------------


def test_every_symbol_of_the_room_maps_has_its_own_color_and_none_is_grey():
    colors = rf.SYMBOL_COLORS
    assert len({tuple(c) for c in colors}) == len(colors) == len(rf.SYMBOL_NAMES)
    assert (np.ptp(colors, axis=1) > 0.1).all(), colors


class TestCloneDiagnostics:
    @pytest.fixture(scope="class")
    def walks(self):
        return cp.prepare_walks(42, 1)

    def test_on_the_true_model_a_clone_is_labelled_with_its_pose(self, walks):
        clones_of = _even_clones(walks.room)
        p = _pose_model(walks.room, 24, clones_of)
        found = cp.clone_diagnostics(p, np.ones((3, 216), bool), walks.room, walks.test)
        pose_of = np.empty(216, dtype=np.int64)
        for pose, clones in clones_of.items():
            pose_of[clones] = pose
        assert (found["in_use"] == np.arange(216)).all()
        assert (found["label"] == pose_of).all()
        assert found["status"].shape == (3, 216) and (found["status"] == 1).all()
        # One unit of filtering mass per observation.
        assert found["occupancy"].shape == (216,)
        assert found["occupancy"].sum() == pytest.approx(len(walks.test.symbols), abs=1e-6)

    def test_on_a_merged_model_the_statuses_are_what_recovery_metrics_counts(self, walks):
        clones_of = _even_clones(walks.room)
        p = _pose_model(walks.room, 24, clones_of)
        first, second = np.flatnonzero(walks.room.symbol_of == 8)[:2]
        merged, dropped = clones_of[int(first)][0], clones_of[int(second)][0]
        p[:, :, merged] += p[:, :, dropped]
        p[:, :, dropped] = 0.0
        p[:, merged] = 0.5 * (p[:, merged] + p[:, dropped])
        p[:, dropped] = 0.0
        p[:, dropped, merged] = 1.0
        supported = np.ones((3, 216), bool)
        supported[2, 0] = False
        found = cp.clone_diagnostics(p, supported, walks.room, walks.test)
        metrics = cp.recovery_metrics(p, supported, walks.room, walks.test)
        status = found["status"]
        assert status[2, list(found["in_use"]).index(0)] == -1
        assert {-1, 0, 1} == set(np.unique(status).tolist())
        assert int((status == 1).sum()) == metrics["pairs_recovered"]
        assert int((status == -1).sum()) == metrics["pairs_without_support"] == 1
        assert status.size == metrics["pairs"] and len(found["in_use"]) == metrics["active_clones"]


#: 5 times the cell-centroid Procrustes disparity of the true 80-pose graph, measured when the
#: test was written (9.185e-4).
ROOM_DISPARITY_BOUND = 5 * 9.185e-4


def _room_disparity(successor: np.ndarray) -> float:
    """Return how far the layout of a deterministic 80-clone model is from the 4 x 5 room."""
    p = np.zeros((3, 80, 80))
    for action in range(3):
        p[action, np.arange(80), successor[action]] = 1.0
    points = hf.kamada_kawai_layout(rf.clone_graph(p, np.ones((3, 80), bool), np.arange(80)))
    centroids = points.reshape(20, 4, 2).mean(axis=1)
    truth = np.array([(cell % 5, -(cell // 5)) for cell in range(20)], dtype=float)
    return procrustes(truth, centroids)[2]


class TestTheRoomLayout:
    def test_the_true_transitions_lay_out_as_the_room(self):
        assert _room_disparity(cp.Room().successor) < ROOM_DISPARITY_BOUND

    def test_shuffled_transitions_do_not(self):
        permutation = np.random.default_rng(0).permutation(80)
        assert _room_disparity(cp.Room().successor[:, permutation]) > ROOM_DISPARITY_BOUND


class TestTheCloneGraph:
    def test_edges_are_the_most_likely_moves_between_nodes(self):
        p = np.zeros((3, 5, 5))
        p[:, :, 4] = 0.1
        p[0, 0, 1] = 0.9  # a turn 0 -> 1
        p[2, 1, 2] = 0.9  # forward 1 -> 2
        p[2, 2, 2] = 0.9  # a self-loop
        p[2, 0, 1] = 0.9  # forward 0 -> 1: the shorter turn keeps the edge
        p[1, 2, 3] = 0.9  # towards clone 3, which is not a node
        p[1, 0, 2] = 0.9  # a turn 0 -> 2 that the support excludes
        supported = np.ones((3, 5), bool)
        supported[1, 0] = False
        inf = np.inf
        np.testing.assert_array_equal(
            rf.clone_graph(p, supported, np.array([0, 1, 2])),
            [[inf, rf.TURN_LENGTH, inf], [rf.TURN_LENGTH, inf, 1.0], [inf, 1.0, inf]])


class TestRoomFigureParts:
    @pytest.mark.parametrize("part,whole,text", (
        (430, 432, "99.5%"), (9999, 10000, "99.9%"), (446, 603, "73.9%"), (2, 3, "66.6%"),
        (384, 384, "100.0%"), (0, 0, "0.0%"),
    ))
    def test_a_percentage_is_rounded_down(self, part, whole, text):
        assert rf.percent(part, whole) == text

    def test_a_pose_is_fully_recovered_only_if_every_clone_of_it_is(self):
        fit = {
            "label": np.array([7, 7, 3, 9, 5]), "in_use": np.array([0, 1, 2, 4]),  # clone 3 is not in use
            "status": np.array([[1, 1, 1, 1], [1, 0, 1, 1], [1, 1, -1, 1]], dtype=np.int8),
        }
        full, covered = rf.fully_recovered(fit, 12)
        assert np.flatnonzero(covered).tolist() == [3, 5, 7]
        assert [np.flatnonzero(row).tolist() for row in full] == [[3, 5, 7], [3, 5], [5, 7]]

    def test_the_wedges_tile_the_room_on_the_side_the_agent_faces(self):
        area = 0.0
        for pose in range(80):
            cell, heading = divmod(pose, 4)
            centre = np.array([cell % 5 + 0.5, 3 - cell // 5 + 0.5])
            down, right = cp.HEADINGS[heading]
            ahead, to_the_right = np.array([right, -down]), np.array([-down, -right])
            sideways = {}
            for action, name in enumerate(cp.ACTIONS):
                triangle = rf.wedge(pose, action)
                np.testing.assert_allclose(triangle[0], centre, atol=1e-12)
                np.testing.assert_allclose((triangle[1:] - centre) @ ahead, 0.5, atol=1e-12)
                sideways[name] = float(((triangle[1:] - centre) @ to_the_right).mean())
                (ax, ay), (bx, by) = triangle[1] - centre, triangle[2] - centre
                area += abs(ax * by - ay * bx) / 2
            assert sideways["left"] < -0.3 < sideways["forward"] + 1e-9 < 0.3 < sideways["right"], (pose, sideways)
        assert area == pytest.approx(20.0, abs=1e-9)

    def test_the_bar_of_a_five_walk_run_is_in_the_suptitle(self):
        summary = cp.summarize(_grid({"square_root": [1, 1, 1, 1, 0.2], "softmax": [0.8] * 5}), 5)
        titles = rf.per_walk_titles(rf.per_walk_numbers(summary))
        assert "pre-registered bar MET" in titles["suptitle"] and "on 4 of 5 walks" in titles["suptitle"]
        assert titles["recovered"].endswith("mean 80.0% to 84.0%")

    def test_an_arm_with_a_non_finite_fit_has_no_mean_in_its_title(self):
        summary = cp.summarize(_grid({arm: [0.5] * 5 for arm in cp.ARMS}), 5)
        summary["arms"]["softmax"]["mean"] = {"all_finite": False}
        titles = rf.per_walk_titles(rf.per_walk_numbers(summary))
        assert titles["test_nll_bits"].endswith("mean not finite to 0.1100")

    def test_a_summary_without_a_selected_rate_is_refused_by_name(self):
        summary = cp.summarize(_grid({arm: [0.5] * 5 for arm in cp.ARMS})[1:], 5)
        with pytest.raises(ValueError, match="selects the rates.*'square_root': None"):
            rf.columns(summary)


def _hashes(run: pathlib.Path) -> Dict[str, str]:
    """Return the sha256 of every file of a run outside its ``visualizations/``."""
    return {
        path.relative_to(run).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in run.rglob("*") if path.is_file() and path.relative_to(run).parts[0] != "visualizations"
    }


def _strict_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text(), parse_constant=lambda name: pytest.fail(f"non-JSON constant {name}"))


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory) -> pathlib.Path:
    """A tiny finished run of two walks, not yet drawn. Tests that write copy it first."""
    out = tmp_path_factory.mktemp("figures") / "run"
    cp.main(["--output-dir", str(out), "--clones-per-symbol", "2", "--updates", "20", "--walks", "2"])
    return out


@pytest.fixture(scope="module")
def drawn_run(finished_run):
    """``(run, hashes before --figures, payload)`` of one ``--figures`` call that may not train."""
    run = finished_run.parent / "drawn"
    shutil.copytree(finished_run, run)
    before = _hashes(run)
    with pytest.MonkeyPatch.context() as patch:
        for name in ("run_fit", "read_rows", "open_run", "_run_missing", "_write_json"):
            def forbidden(*args, _name=name, **kwargs):
                raise AssertionError(f"--figures called {_name}")
            patch.setattr(cp, name, forbidden)
        payload = cp.main(["--output-dir", str(run), "--figures"])
    return run, before, payload


class TestFigures:
    KEYS = ("softmax", "square_root", "consolidated")

    @pytest.fixture(scope="class")
    def scored(self, drawn_run):
        """Per column and walk: ``(row, recovery_metrics of the reloaded fit, p, supported)``."""
        run = drawn_run[0]
        summary = json.loads((run / "summary.json").read_text())
        sq, soft = summary["selection"]["square_root"]["rate"], summary["selection"]["softmax"]["rate"]
        fits = {"softmax": ("grid", "softmax", soft, 0.0), "square_root": ("grid", "square_root", sq, 0.0),
                "consolidated": ("consolidation", "square_root", sq * 0.1, 0.1)}
        rows = {cp.row_key(row): row for row in map(json.loads, (run / "rows.jsonl").read_text().splitlines())}
        walks = cp.prepare_walks(42, 2)
        out = {}
        for key, (phase, arm, rate, lam) in fits.items():
            out[key] = []
            for w in range(2):
                keep, supported = cp.clone_masks(walks.support[w], 2)
                model = cp.CloneHMM(keep, 2, arm)
                model.build((None, 33))
                model.load_weights(run / "fits" / f"{phase}_w{w}_{arm}_{rate:g}_lam{lam:g}.weights.h5")
                p = cp.probabilities_of(model, keep)
                row = rows[(phase, w, arm, rate, lam)]
                out[key].append((row, cp.recovery_metrics(p, supported, walks.room, walks.test), p, supported))
        return walks, out

    def test_it_writes_the_three_figures_and_their_json(self, drawn_run):
        run, _, payload = drawn_run
        names = {"room_maps.png", "room_errors.png", "per_walk.png"}
        assert {p.name for p in (run / "visualizations").iterdir()} == names | {"figures.json"}
        for name in names:
            assert (run / "visualizations" / name).read_bytes().startswith(b"\x89PNG")
        stored = _strict_json(run / "visualizations" / "figures.json")
        assert stored == payload
        assert stored["written"] == sorted(names) and stored["failed"] == {} and stored["not_applicable"] == {}
        assert set(stored["numbers"]) == set(stored["titles"]) == {"room_maps", "room_errors", "per_walk"}

    def test_it_changes_nothing_else_in_the_run(self, drawn_run):
        run, before, _ = drawn_run
        assert len(before) == 3 + 16
        assert _hashes(run) == before
        assert {p.name for p in run.iterdir()} == {"config.json", "fits", "rows.jsonl", "summary.json", "visualizations"}

    @pytest.mark.parametrize("key", KEYS)
    def test_the_map_numbers_are_the_rows_and_the_scorer(self, drawn_run, scored, key):
        _, _, payload = drawn_run
        row, metrics, _, _ = scored[1][key][0]
        numbers = payload["numbers"]["room_maps"]["columns"][key]
        for source in (row, metrics):
            assert numbers["pairs_recovered"] == source["pairs_recovered"]
            assert numbers["pairs"] == source["pairs"]
            assert numbers["clones_in_use"] == source["active_clones"]
        tenths = 1000 * row["pairs_recovered"] // row["pairs"]
        assert (f"{row['pairs_recovered']} of {row['pairs']} transitions recovered ({tenths // 10}.{tenths % 10}%)\n"
                f"{row['active_clones']} clones in use") in payload["titles"]["room_maps"]

    @pytest.mark.parametrize("key", KEYS)
    def test_the_error_numbers_are_an_independent_count_over_the_walks(self, drawn_run, scored, key):
        _, _, payload = drawn_run
        walks, fits = scored
        expected = np.zeros((3, 80), dtype=int)
        ever = set()
        for _, _, p, supported in fits[key]:
            beliefs = cp.filter_clones(p, walks.test.actions[None], walks.test.symbols[None])[0][0]
            mass = np.zeros((18, 80))
            for t, (symbol, pose) in enumerate(zip(walks.test.symbols, walks.test.poses)):
                mass[symbol * 2:symbol * 2 + 2, pose] += beliefs[t]
            in_use = [k for k in range(18) if mass[k].sum() > 1.0]
            label = mass.argmax(axis=1)
            for pose in {int(label[k]) for k in in_use}:
                ever.add(pose)
                for a in range(3):
                    expected[a, pose] += all(
                        supported[a, k] and label[p[a, k].argmax()] == walks.room.successor[a, pose]
                        for k in in_use if label[k] == pose)
        numbers = payload["numbers"]["room_errors"]
        assert numbers["walks"] == 2
        column = numbers["columns"][key]
        assert column["walks_recovered"] == expected.tolist()
        assert column["poses_never_in_use"] == sorted(set(range(80)) - ever)
        count = int((expected == 2).sum())
        assert column["cells_recovered_in_all_walks"] == count
        assert f"fully recovered in all 2 walks: {count} of 240" in payload["titles"]["room_errors"]

    def test_the_per_walk_numbers_are_the_summarys(self, drawn_run):
        run, _, payload = drawn_run
        summary = json.loads((run / "summary.json").read_text())
        numbers = payload["numbers"]["per_walk"]
        assert numbers["test_floor_bits"] == summary["floor"]["test_bits"]
        assert numbers["bar"]["outcome"] == summary["bar"]["outcome"] == "NOT_EVALUATED"
        for key in ("recovered", "test_nll_bits", "active_clones"):
            for arm in cp.ARMS:
                assert numbers["values"][key][arm] == [fit[key] for fit in summary["arms"][arm]["walks"]]
                assert numbers["means"][key][arm] == summary["arms"][arm]["mean"][key]
        title = payload["titles"]["per_walk"]
        assert f"pre-registered bar NOT_EVALUATED: {summary['bar']['reason']}" in title
        nll = [summary["arms"][arm]["mean"]["test_nll_bits"] for arm in ("softmax", "square_root")]
        assert f"mean {nll[0]:.4f} to {nll[1]:.4f}" in title

    def test_an_unfinished_last_row_is_ignored_and_left_in_the_file(self, finished_run, tmp_path):
        run = tmp_path / "run"
        shutil.copytree(finished_run, run)
        with (run / "rows.jsonl").open("a") as out:
            out.write('{"phase": "grid", "walk": 0, "ar')
        before = _hashes(run)
        payload = cp.main(["--output-dir", str(run), "--figures"])
        assert payload["failed"] == {}
        assert _hashes(run) == before

    def test_a_missing_fit_fails_the_two_figures_that_read_fits_and_no_other(self, finished_run, tmp_path):
        run = tmp_path / "run"
        shutil.copytree(finished_run, run)
        rate = json.loads((run / "summary.json").read_text())["selection"]["softmax"]["rate"]
        (run / "fits" / f"grid_w1_softmax_{rate:g}_lam0.weights.h5").unlink()
        payload = cp.main(["--output-dir", str(run), "--figures"])
        assert set(payload["failed"]) == {"room_maps", "room_errors"}
        assert all(f"grid_w1_softmax_{rate:g}_lam0.weights.h5" in reason for reason in payload["failed"].values())
        assert payload["written"] == ["per_walk.png"] and set(payload["numbers"]) == {"per_walk"}
        assert _strict_json(run / "visualizations" / "figures.json") == payload

    def test_a_figure_that_fails_on_a_rerun_is_not_listed_as_written(self, drawn_run, tmp_path):
        run = tmp_path / "run"
        shutil.copytree(drawn_run[0], run)
        rate = json.loads((run / "summary.json").read_text())["selection"]["softmax"]["rate"]
        (run / "fits" / f"grid_w1_softmax_{rate:g}_lam0.weights.h5").unlink()
        payload = cp.main(["--output-dir", str(run), "--figures"])
        assert set(payload["failed"]) == {"room_maps", "room_errors"}
        stale = {"room_maps.png", "room_errors.png"}
        assert stale <= {p.name for p in (run / "visualizations").iterdir()}  # nothing is deleted
        assert payload["written"] == ["per_walk.png"]
        assert _strict_json(run / "visualizations" / "figures.json") == payload

    def test_a_fit_that_does_not_count_what_its_row_says_is_not_drawn(self, finished_run, tmp_path):
        run = tmp_path / "run"
        shutil.copytree(finished_run, run)
        rows = [json.loads(line) for line in (run / "rows.jsonl").read_text().splitlines()]
        rate = json.loads((run / "summary.json").read_text())["selection"]["softmax"]["rate"]
        row = next(r for r in rows if (r["walk"], r["arm"], r["rate"]) == (0, "softmax", rate))
        row["pairs_recovered"] += 1
        (run / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        payload = cp.main(["--output-dir", str(run), "--figures"])
        assert set(payload["failed"]) == {"room_maps", "room_errors"}
        assert f"records {row['pairs_recovered']} and {row['active_clones']}" in payload["failed"]["room_maps"]


class TestFiguresRefusals:
    def _refused(self, run: pathlib.Path, capsys, message: str, *extra: str) -> None:
        before = _hashes(run)
        with pytest.raises(SystemExit) as exit_info:
            cp.main(["--output-dir", str(run), "--figures", *extra])
        assert exit_info.value.code == 2
        assert message in capsys.readouterr().err
        assert _hashes(run) == before and not (run / "visualizations").exists()

    @pytest.fixture
    def run(self, finished_run, tmp_path) -> pathlib.Path:
        shutil.copytree(finished_run, tmp_path / "run")
        return tmp_path / "run"

    def test_a_directory_that_does_not_exist(self, tmp_path, capsys):
        self._refused(tmp_path / "absent", capsys, "config.json does not exist")
        assert not (tmp_path / "absent").exists()

    @pytest.mark.parametrize("name", ("config.json", "summary.json"))
    def test_a_run_without_its_config_or_summary(self, run, capsys, name):
        (run / name).unlink()
        self._refused(run, capsys, f"{name} does not exist")

    @pytest.mark.parametrize("key,value", (("train_steps", 19_999), ("in_use_mass", 2.0), ("radius", 1.0)))
    def test_a_run_of_another_protocol(self, run, capsys, key, value):
        config = json.loads((run / "config.json").read_text())
        (run / "config.json").write_text(json.dumps({**config, key: value}))
        self._refused(run, capsys, f"another protocol ({key}: stored {value!r}")

    def test_a_pilot_run(self, run, capsys):
        config = json.loads((run / "config.json").read_text())
        (run / "config.json").write_text(json.dumps({**config, "pilot": True}))
        self._refused(run, capsys, "holds a pilot run")

    @pytest.mark.parametrize("extra", (
        ("--seed", "42"), ("--clones-per-symbol", "2"), ("--updates=2000",), ("--walks", "2"), ("--pilot",),
    ), ids=lambda extra: extra[0].split("=")[0])
    def test_a_run_setting_given_on_the_command_line(self, run, capsys, extra):
        self._refused(run, capsys, f"drop {extra[0].split('=')[0]}", *extra)
