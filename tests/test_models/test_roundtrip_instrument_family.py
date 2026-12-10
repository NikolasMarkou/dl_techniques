"""
The three named round-trip instruments, for EVERY ``models/`` package.

Rules R-063 (round trip on VALUES with ``rtol=0``), R-072 (build parity by
relative weight path + a no-sub-layer-config sibling), R-073 (weight-VALUE
comparison at ``atol=0.0`` before the loaded model's first call) and R-135 (all
three present, per package) were charged against essentially the whole of
``models/`` -- ~290 cells, the single largest block the audit left open, and
R-072 was measured absent in **73 of 73** packages.

They are one family and they are instrumented once. The assertions live in
``roundtrip_instrument_oracle.py``; the per-package build/input pairs live in
``precision_arm_subjects.py`` beside the precision, XLA and float64 arms; this
file is the parameterization that joins them plus the tables of what was
MEASURED per package.

What the family found, rather than merely instrumented
------------------------------------------------------
* **The substance of R-063/R-073 passes everywhere.** 72 subjects, weight-value
  delta across a save/load cycle **exactly ``0.000000e+00``** in every one. The
  charge was that the comparison was never MADE, and that was correct.
* **``depth_anything`` has 46 of 152 weights on a colliding relative path** --
  its frozen teacher is a ``clone_model`` of the student and ``clone_model``
  bakes the STUDENT's name into the clone. Pinned below rather than repaired:
  the name is fixed at clone time, and every alternative (rebuilding the clone
  from a renamed config) changes how the teacher is constructed.
* **17 packages built sub-layers with no explicit ``name=``**, so two instances
  of the same builder disagreed by weight path and R-072 could not be asserted
  at all. Five were repaired at three shared sites (D-081); twelve were pinned
  by name. plan-2026-10-11T170958-dc4d2202 D-014 then named the sub-layers of
  ``mamba``, ``nam``, ``qwen`` and ``tree_transformer`` (shared MoE, Mamba,
  Mamba2 and TreeTransformer layers) and deleted their ``AUTONAME_STEMS`` and
  ``RELOAD_PATH_DRIFT`` entries; seven stems remain pinned below.
* Two readings were the INSTRUMENT and are recorded in the oracle: a
  ``split("/", 1)[-1]`` "relative" path that pairs nothing after a reload, and
  a ``yolo12`` weight snapshot taken before a ``training=True`` forward, which
  read a 3.56e+00 delta against a true 0.0.
"""

import pytest

from .model_package_discovery import DOC_ONLY_PACKAGES, package_names
from .precision_arm_subjects import (
    NO_HEAD_SIBLINGS,
    ROUNDTRIP_NA,
    roundtrip_charged,
    roundtrip_subject,
)
from .roundtrip_instrument_oracle import (
    assert_build_parity,
    assert_disabled_component_has_no_weights,
    assert_roundtrip_output_values,
    assert_weights_restored_before_first_call,
    measure_build_parity,
    measure_roundtrip,
)


#: Packages whose weight PATHS drift across a save/load cycle, and by how many
#: weights. Auto-generated layer names re-number in the loading process, so the
#: donor and the reloaded model agree on count, shapes and order but not on
#: names. Pinned EXACTLY: a package that grows new drift fires, and one that
#: repairs its drift fires too.
RELOAD_PATH_DRIFT = {
    "SAM": 82,
    # A NESTED ``keras.Sequential`` / functional sub-model is a second, distinct
    # mechanism: the donor's variables carry the sub-model's name
    # (``tiny_encoder/enc_conv_1/kernel``) and the RELOADED model's do not
    # (``enc_conv_1/kernel``), even though every layer here has an explicit
    # ``name=``. That is Keras' deserialization, not a naming defect, and it is
    # why these three do not shrink to zero when their layers are named.
    "detr": 4,
    "vq_vae": 8,
    "vq_vae_rotation": 8,
    "darkir": 24,
    "fractalnet": 42,
    "latent_gmm_registration": 20,
    "tabm": 5,
}

#: Packages that build a sub-layer with NO explicit ``name=``, and the layer
#: stems that therefore re-number per process. Every drifting path must be
#: covered by one of these stems, and every stem must still match a drifting
#: path -- a repair must DELETE its entry in the same commit.
AUTONAME_STEMS = {
    "SAM": ("image_encoder_vi_t", "mask_decoder", "prompt_encoder",
            "two_way_transformer"),
    "darkir": ("layer_normalization",),
    # `fractal_stage`'s conv blocks embed the auto-name counter in their OWN
    # name (`conv_block_conv` vs `conv_block_3_conv`), so the drifting segment
    # is not a plain `<stem>_<n>` -- the stem below matches the common prefix.
    "fractalnet": ("conv_block",),
    "latent_gmm_registration": ("dense",),
    "lm_pretraining": ("bert",),
    "tabm": ("n_linear", "scale_ensemble", "tab_m_backbone"),
}

#: Packages where two weights share a relative path, with the MEASURED count. Empty:
#: ``DepthAnything`` was the one entry (46 of 152 placeholder weights, 175 of 410 with the DINOv2
#: encoder), because its frozen teacher was built by ``clone_model`` under the student's name and
#: outside any name scope; the teacher is now ``frozen_<student name>`` and built under a name scope of
#: that name (D-055), so no two weights share a path and ``load_weights(by_name)`` and by-name
#: checkpoints address both encoders.
PATH_COLLISIONS = {}

#: Packages whose forward is NOT deterministic, with the bound the output arm
#: is held to. ``"calibrate"`` means the bound is the model's OWN call-to-call
#: spread (asserted non-zero, so it cannot be switched on for a deterministic
#: model), times ``CALIBRATION_FACTOR``.
STOCHASTIC_OUTPUT = {
    # Samples z at inference: the SAME model called twice differs by more than
    # any edit does (measured 7.45e-01 self against a 1.15e+00 round trip).
    "vae": "calibrate",
    "sd3_mmdit": "calibrate",
    "relgt": "calibrate",
    # Samples z AND u at inference, so a reproduction is sampled twice over, and
    # the latent `t` is amplified by the topographic product's `1/sqrt(energy)`.
    # MEASURED: self spread 5.24e+07 on `t` against 1.00e+00 on the
    # reconstruction -- the sigmoid saturates, so the visible image looks nearly
    # stable while the latent underneath is not -- and the round trip moved
    # `t` by 4.49e+07, a ratio of 0.86 against that self spread. The oracle
    # takes the MAX over leaves, so the latent's 5.24e+07 is the calibration
    # base and `CALIBRATION_FACTOR` has ample headroom over 0.86.
    #
    # The number is enormous because the oracle PERTURBS every weight including
    # the non-trainable window stack, and the product divides by the energy that
    # stack defines. It is a property of the instrument, not of the model: an
    # unperturbed instance's self spread is O(1) on the reconstruction.
    "topographic_vae": "calibrate",
    # ``vq_vae`` used to sit here at a fixed 1e-8 ("its own two calls agree to
    # 9.31e-10, a float32 reduction-order difference"), and ``vq_vae_rotation``
    # flaked at 0.0 for the same reason. Neither is stochastic: the shared test
    # codec's transposed convs ran cuDNN backward-data, whose timing autotuner
    # can pick the non-deterministic engine 25 after an earlier subject warmed
    # it (D-083). The codec now upsamples with forward convs and both are held
    # to the exact default.
}

#: The measured round-trip/self-spread ratios are 1.54 (``vae``), 0.88
#: (``sd3_mmdit``) and 0.65 (``relgt``); 3.0 is ~2x the worst. A fourth, 1.21
#: (``nano_vlm_world_model``), went with that package's deletion on 2026-08-24.
#: The WEIGHT arm stays at ``atol=0.0`` for all three, so the strict guard
#: against a lost weight is not the one being relaxed here.
CALIBRATION_FACTOR = 3.0

#: Packages whose ``.build(shape)`` half of the parity arm is skipped, and why.
EXPLICIT_BUILD_SKIP = {
    "SAM": ("its inputs are a dict of ragged shapes; a single input_shape "
            "cannot be derived from them"),
}

#: Marker substrings for the R-072(b) sibling arm -- the head weights that must
#: be ABSENT when ``include_top=False``. Each is asserted to match at least one
#: weight in the enabled instance, so a typo cannot make the arm vacuous.
NO_HEAD_MARKERS = {
    "cbam": "classifier/",
    # CliffordNet gained include_top in 929fd7619 (2026-10-26) with no sibling:
    # 4 head weights (pooled_norm gamma/beta, classifier kernel/bias) in the
    # enabled nano build, 0 under include_top=False.
    "cliffordnet": "classification_head/",
    "convnext": "classifier/",
    "coshnet": "classifier/",
    "dino": "classifier/",
    "fastvlm": "classification_head/",
    "fractalnet": "classifier/",
    "mobilenet": "classifier/",
    "resnet": "classifier/",
    "squeezenet": "conv10/",
    "swin_transformer": "classifier/",
    # TabFM's ICL decoder (plan-2026-12-09T083124-23afd826 step 10): 4 weights
    # (fc1/fc2 kernel and bias) in the enabled build, 0 under include_top=False.
    "tabfm": "icl_decoder/",
    "vit": "head/",
    "vit_hmlp": "head/",
    "vit_siglip": "head/",
    "beit": "mean_pooling_classification_head/",
    "depth_anything": "depth_head/",
    # FFTNet's default task head (plan-2026-10-14T062616-81938e81 step 10.1).
    "fftnet": "classification_head/",
    # The restoration models' tails (plan-2026-10-14T062616-81938e81 step 6.1):
    # SCUNet's and DarkIR's are an EnhancementHead with block_dims=() (1 and 2
    # weights); PFT-SR's light variant ends in its official
    # 'pixelshuffledirect' conv (2 weights).
    "scunet": "enhancement_head/",
    "darkir": "enhancement_head/",
    "pft_sr": "upsample_conv/",
    # The language classes' in-model task head (``layers/heads/nlp``
    # ``TASK_HEAD_NAME``). MEASURED 2026-10-11: 8 weights under ``task_head/``
    # in every enabled build, 0 in every headless one.
    "bert": "task_head/",
    "distilbert": "task_head/",
    "fnet": "task_head/",
    "gemma": "task_head/",
    "gpt2": "task_head/",
    "hnet": "task_head/",
    "mamba": "task_head/",
    "modern_bert": "task_head/",
    "qwen": "task_head/",
    "topolm": "task_head/",
    "tree_transformer": "task_head/",
    "wave_field": "task_head/",
    "zamba2": "task_head/",
    # plan-2026-10-14T062616-81938e81 step 12 Part C (D-079): AlexNet's
    # fc6-fc8 stack is the shared ClassificationHead, DeepSORT's top is its
    # cosine classifier. RADConvNet's head, a ConvNeXt-style LayerNorm + Dense, is
    # the shared ClassificationHead too.
    "alexnet": "classification_head/",
    "deepsort": "cosine_head/",
    "rad_convnet": "classification_head/",
}


_ROUNDTRIP_CACHE = {}


def _report(name):
    """One :func:`measure_roundtrip` per package, shared by the R-063 and R-073
    arms. They are two sides of ONE save/load cycle; running it twice doubles a
    72-package family's cost and lets the halves disagree about what they saw."""
    if name not in _ROUNDTRIP_CACHE:
        build, make_inputs, kwargs = roundtrip_subject(name)
        _ROUNDTRIP_CACHE[name] = measure_roundtrip(build, make_inputs, **kwargs)
    return _ROUNDTRIP_CACHE[name]


def _input_shape(make_inputs):
    """A ``build()`` shape derived from the subject's own inputs."""
    import numpy as np

    def one(value):
        return (None,) + np.asarray(value).shape[1:]

    sample = make_inputs()
    if isinstance(sample, dict):
        return {key: one(value) for key, value in sample.items()}
    if isinstance(sample, (list, tuple)):
        return [one(value) for value in sample]
    return one(sample)


# ===========================================================================
# Coverage -- R-135
# ===========================================================================

#: Subject keys in :mod:`precision_arm_subjects` that name a package GROUP
#: rather than a leaf package, mapped to the leaf their builder ACTUALLY builds.
#: Verified by reading the builders, not by name similarity:
#: ``_b_sam`` -> ``test_sam.test_correctness.build_reduced_sam``, which imports
#: ``dl_techniques.models.vision_language.sam.sam1.model.SAM``; ``_b_time_series``
#: -> ``create_nbeats_model``.
#:
#: The keys are deliberately NOT renamed here. They are the parametrized ids of
#: the precision, XLA and float64 arms across several other modules, and
#: re-keying them would churn node ids repo-wide for a label change. The mapping
#: is what makes this coverage test comparable against a LEAF population.
SUBJECT_KEY_IS_A_GROUP = {
    "SAM": "sam1",
    "time_series": "nbeats",
}

#: Leaf packages with NO round-trip subject and no impossibility ruling -- the
#: population grew and the instrument did not follow. Distinct from
#: :data:`ROUNDTRIP_NA`, which is a ruling that no round trip EXISTS to make;
#: every entry here is work that is owed.
#:
#: All eight were invisible before 2026-08-25: the pre-restructure coverage walk
#: was one level deep, so the pre-restructure ``SAM`` directory and the
#: ``time_series`` directory each counted as ONE package and their children were
#: never population members. Building
#: eight subjects is a models-conformance job, not the path-and-prose repair
#: that exposed them (plan-2026-08-24-8fd4f20d, pre-mortem trigger 1), so they
#: are recorded rather than absorbed. Pinned exactly by
#: ``test_the_unsubjected_set_does_not_grow`` -- a NEW package landing here is a
#: package that never got instrumented, which is the decay this table exists to
#: make loud.
ROUNDTRIP_NO_SUBJECT_YET = {
    "sam2": "no subject; the SAM subject builds sam1 (see SUBJECT_KEY_IS_A_GROUP)",
    "sam3": "no subject; the SAM subject builds sam1 (see SUBJECT_KEY_IS_A_GROUP)",
    "adaptive_ema": "no subject; the time_series subject builds nbeats",
    "deepar": "no subject; the time_series subject builds nbeats",
    "mdn": "no subject; the time_series subject builds nbeats",
    "prism": "no subject; the time_series subject builds nbeats",
    "tirex": "no subject; the time_series subject builds nbeats",
    "xlstm": "no subject; the time_series subject builds nbeats",
    # Added 2026-09-04: `bit_diffusion` landed with no round-trip subject.
    # Its `DiTXA.call()` takes a dict with `x_t`/`t`/`y`/`x_cond`/`direction`
    # (and optional `cond_mask`) for a bridge process mixing both forward and
    # reverse directions in one batch -- unlike every other subject in this
    # family, a MINIMAL correct instance needs a verified `direction`
    # encoding and `x_cond` shape, not just small dims. Owed work, not ruled
    # impossible.
    "bit_diffusion": "no subject yet; DiTXA's dict call contract needs its own study",
}


def test_the_unsubjected_set_does_not_grow():
    """The owed-work table is a CEILING, and its members must be real packages.

    A floor would let the family quietly stop instrumenting new packages; an
    unchecked table would let it name packages that no longer exist.
    """
    on_disk = set(package_names())
    unknown = sorted(set(ROUNDTRIP_NO_SUBJECT_YET) - on_disk)
    assert not unknown, f"ROUNDTRIP_NO_SUBJECT_YET names non-packages: {unknown}"
    assert len(ROUNDTRIP_NO_SUBJECT_YET) == 9, (
        "eight packages were owed a round-trip subject on 2026-08-25, plus "
        "`bit_diffusion` added 2026-09-04; found "
        f"{len(ROUNDTRIP_NO_SUBJECT_YET)}. Growing this set means a package "
        "joined models/ without an instrument; shrinking it means one was "
        "written -- update the count in the same commit either way."
    )


def test_every_model_package_has_a_roundtrip_subject():
    """R-135 is a COVERAGE row: all three instruments, per package.

    The subject registry is asserted set-equal to the packages on disk, so a
    new ``models/`` package joins the family the day it lands and an existing
    one cannot leave it by having its ``_sub`` line deleted.

    ``on_disk`` used to be a one-level ``os.listdir`` of ``models/``. After the
    family restructure that listing returns the eleven *family* directories, so
    it now comes from the shared leaf walk in ``model_package_discovery``.
    """
    on_disk = set(package_names())
    covered = (
        {SUBJECT_KEY_IS_A_GROUP.get(key, key) for key in roundtrip_charged()}
        | set(ROUNDTRIP_NA)
        | set(ROUNDTRIP_NO_SUBJECT_YET)
        # No model code, so nothing to round-trip; exact by name, and
        # test_package_api_contract.TestDocOnlyPackagesHoldNoCode keeps it true.
        | set(DOC_ONLY_PACKAGES)
    )
    assert sorted(on_disk - covered) == [], (
        f"models/ packages with no round-trip subject and no stated reason: "
        f"{sorted(on_disk - covered)}")
    assert sorted(covered - on_disk) == [], (
        f"subjects naming a package that does not exist: "
        f"{sorted(covered - on_disk)}")
    # Re-derive with:
    #   .venv/bin/python -c "from tests.test_models.model_package_discovery \
    #       import package_names; print(len(package_names()))"
    # 79 leaf packages (was 73 pre-restructure; the count rose because the
    # second-level nestings -- sam1/2/3, darkir, pw_fnet, scunet, pft_sr,
    # superpoint, power_sampling -- are now reached, while the 11 family
    # containers are excluded).
    #
    # 88 as of 2026-09-04: nine packages landed since -- bit_diffusion, colbert,
    # dit, ets, levjepa and four since removed.
    #
    # 89 as of 2026-09-08: `doc_res` landed under
    # `models/vision/image_restoration/`. It joined with a REAL subject
    # (`precision_arm_subjects._b_doc_res`), not a `ROUNDTRIP_NO_SUBJECT_YET`
    # entry -- which is why that table's own count assertion above is
    # unchanged at 9. Both numbers are re-derived, never incremented from the
    # one written here.
    #
    # 107 as of 2026-10-16 (plan-2026-10-14T062616-81938e81 step 12, D-079),
    # re-derived with the command above. This test was red from at least
    # c39e444a3 on its FIRST assertion (11 packages with no subject), so the
    # count line below it was never reached and its 89 had gone stale.
    #
    # 109 as of 2026-10-19 (plan-2026-10-14T062616-81938e81 step 2.6): the
    # user's `timestral` (6d757c6a6, a real subject, `_b_timestral`) and the
    # doc-only `metaformer` directory (087ee882a, see DOC_ONLY_PACKAGES in
    # model_package_discovery). Re-derived with the command above.
    #
    # 110 as of 2026-10-23 (plan-2026-10-23T085907-617e21bb step 4): the
    # `cliffordlm` leaf under `models/language/` (CliffordNetLM moved out of
    # `vision/cliffordnet/`), with a real subject (`_b_cliffordlm`). Re-derived
    # with the command above.
    #
    # 106 as of 2026-10-27: the `embeddings_experimental` family (ascii_bert,
    # ascii_clifford_bert, ascii_convnext_bert, shared) was removed.
    #
    # 107 as of 2026-12-09 (plan-2026-12-09T083124-23afd826 step 10, D-020),
    # MEASURED, not incremented. In a pristine worktree of `c79d89a65^` the
    # command above prints 105 (the 106 above was already one too high); the
    # two empty leaf `__init__.py` files `tabfm/` and `tabicl/` came in with
    # `c79d89a65`, giving 107, and the commits of this plan filled `tabfm`
    # (a real subject, `_b_tabfm`, plus its no-head sibling) without adding a
    # directory. `tabicl` is COMMITTED but still an empty `__init__.py` with no
    # subject (D-003, D-009): it is the one package the coverage assertion
    # above names, so that assertion stays RED until `tabicl` is decided. The
    # count was re-derived with the command above in a pristine worktree of
    # `a20bb1b9c` (`dl_techniques.__file__` printed under
    # `/tmp/tabfm-pristine-a20bb1b9c`).
    assert len(on_disk) == 107, f"expected 107 packages, found {len(on_disk)}"


def test_every_waiver_table_names_only_real_subjects():
    """No table may carry an entry for a package that left the family."""
    known = set(roundtrip_charged())
    for label, table in (("RELOAD_PATH_DRIFT", RELOAD_PATH_DRIFT),
                         ("AUTONAME_STEMS", AUTONAME_STEMS),
                         ("PATH_COLLISIONS", PATH_COLLISIONS),
                         ("STOCHASTIC_OUTPUT", STOCHASTIC_OUTPUT),
                         ("EXPLICIT_BUILD_SKIP", EXPLICIT_BUILD_SKIP),
                         ("NO_HEAD_MARKERS", NO_HEAD_MARKERS)):
        unknown = sorted(set(table) - known)
        assert not unknown, f"{label} names unknown subjects: {unknown}"


def test_the_no_head_sibling_set_is_the_include_top_set():
    """R-072(b)'s subject set is DERIVED, not chosen.

    Every model class that accepts ``include_top`` must have a sibling builder,
    and every sibling builder must have a marker. A package that gains the knob
    therefore joins the arm without anyone remembering to add it.
    """
    import inspect

    import keras

    with_knob = set()
    for name in roundtrip_charged():
        build, _make_inputs, _kwargs = roundtrip_subject(name)
        keras.utils.set_random_seed(0)
        model = build()
        if "include_top" in inspect.signature(type(model).__init__).parameters:
            with_knob.add(name)

    assert with_knob == set(NO_HEAD_SIBLINGS), (
        f"include_top classes without a sibling: "
        f"{sorted(with_knob - set(NO_HEAD_SIBLINGS))}; siblings for classes "
        f"without the knob: {sorted(set(NO_HEAD_SIBLINGS) - with_knob)}")
    assert set(NO_HEAD_MARKERS) == set(NO_HEAD_SIBLINGS), (
        "every sibling needs a marker")


# ===========================================================================
# R-063 -- the round trip compares output VALUES, rtol=0
# ===========================================================================

@pytest.mark.parametrize("name", roundtrip_charged())
def test_the_roundtrip_compares_output_values(name):
    report = _report(name)
    bound = STOCHASTIC_OUTPUT.get(name)
    if bound == "calibrate":
        assert_roundtrip_output_values(
            report,
            atol=CALIBRATION_FACTOR * report["self_max_delta"],
            calibrate=True)
    elif bound is not None:
        assert_roundtrip_output_values(report, atol=bound)
    else:
        # The default, and the measured state of 67 of the 72 packages: the
        # forward is deterministic and the round trip is EXACT.
        assert report["self_max_delta"] == 0.0, (
            f"{name} is not deterministic (self spread "
            f"{report['self_max_delta']:.6e}) but is not declared in "
            "STOCHASTIC_OUTPUT")
        assert_roundtrip_output_values(report, atol=0.0)


# ===========================================================================
# R-073 -- weight VALUES at atol=0.0, before the loaded model's first call
# ===========================================================================

@pytest.mark.parametrize("name", roundtrip_charged())
def test_the_weights_are_restored_before_the_first_call(name):
    report = _report(name)
    assert_weights_restored_before_first_call(
        report,
        atol=0.0,
        allow_positional_match=name in RELOAD_PATH_DRIFT,
        expect_path_collisions=PATH_COLLISIONS.get(name, 0),
    )
    expected_drift = RELOAD_PATH_DRIFT.get(name, 0)
    assert report["n_path_mismatch"] == expected_drift, (
        f"{name} weight-path drift across the reload is "
        f"{report['n_path_mismatch']}, pinned at {expected_drift}")


# ===========================================================================
# R-072(a) -- build parity by relative weight path
# ===========================================================================

@pytest.mark.parametrize("name", roundtrip_charged())
def test_the_builder_has_build_parity(name):
    build, make_inputs, kwargs = roundtrip_subject(name)
    input_shape = (None if name in EXPLICIT_BUILD_SKIP
                   else _input_shape(make_inputs))
    report = measure_build_parity(build, make_inputs,
                                  input_shape=input_shape, **kwargs)
    assert_build_parity(report,
                        autoname_stems=AUTONAME_STEMS.get(name, ()),
                        expect_path_collisions=PATH_COLLISIONS.get(name, 0))


# ===========================================================================
# R-072(b) -- the no-sub-layer-config sibling
# ===========================================================================

@pytest.mark.parametrize("name", sorted(NO_HEAD_SIBLINGS))
def test_a_disabled_head_builds_no_head_weights(name):
    build, make_inputs, kwargs = roundtrip_subject(name)
    assert_disabled_component_has_no_weights(
        build, NO_HEAD_SIBLINGS[name], make_inputs,
        marker=NO_HEAD_MARKERS[name], **kwargs)
