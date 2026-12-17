"""
Test suite for the mixtures factory (create_mixture_layer + helpers).

Closes the coverage gap flagged in review-iter-1 WARNING #2: the factory was
the user-requested deliverable but had zero test coverage, and the D-001 latent
bug surfaced precisely via create_mixture_layer('gmm', n_components=4).
"""

import pytest
import keras

import dl_techniques.layers.mixtures as mixtures
from dl_techniques.layers.mixtures import (
    RBFLayer,
    KMeansLayer,
    GMMLayer,
    MeanShiftLayer,
    EMeansLayer,
    MIXTURE_REGISTRY,
    create_mixture_layer,
    create_mixture_from_config,
    get_mixture_info,
    validate_mixture_config,
)


class TestCreateMixtureLayer:

    @pytest.mark.parametrize("mtype,kwargs,cls", [
        ("rbf", {"units": 8}, RBFLayer),
        ("kmeans", {"n_clusters": 4}, KMeansLayer),
        ("gmm", {"n_components": 4}, GMMLayer),
        ("emeans", {"n_clusters": 4, "alpha0": 0.5, "total_steps": 10}, EMeansLayer),
    ])
    def test_create_each_type_with_defaults(self, mtype, kwargs, cls) -> None:
        """Each prototype layer with an initializer alias builds with its DEFAULT 'orthonormal' initializer (D-001 regression)."""
        layer = create_mixture_layer(mtype, **kwargs)
        assert isinstance(layer, cls)

    def test_name_passthrough(self) -> None:
        layer = create_mixture_layer("gmm", n_components=3, name="my_gmm")
        assert layer.name == "my_gmm"

    def test_unknown_kwargs_filtered(self) -> None:
        """Unknown kwargs are filtered out, not passed to the constructor."""
        layer = create_mixture_layer("gmm", n_components=4, not_a_real_param=123)
        assert isinstance(layer, GMMLayer)

    def test_kwargs_override_defaults(self) -> None:
        layer = create_mixture_layer("gmm", n_components=4, temperature=0.5)
        assert layer.temperature == 0.5

    def test_gmm_square_root_mixing_reaches_the_layer(self) -> None:
        # The factory is non-strict: without the registry entries this builds softmax.
        layer = create_mixture_layer(
            "gmm", n_components=3, mixture_parameterization="square_root", mixture_coordinate_radius=1.5,
        )
        layer.build((None, 4))
        assert layer.mixture_parameterization == "square_root"
        assert layer.mixture_coordinate_radius == 1.5
        assert layer.mixture_logits.name == "mixture_coordinates"

    def test_gmm_radius_under_softmax_raises(self) -> None:
        with pytest.raises(ValueError, match="not read under"):
            create_mixture_layer("gmm", n_components=3, mixture_coordinate_radius=1.5)

    def test_unknown_type_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown mixture type|Failed to create"):
            create_mixture_layer("not_a_type", units=4)

    def test_missing_required_param_raises(self) -> None:
        with pytest.raises(ValueError):
            create_mixture_layer("gmm")  # n_components missing


class TestValidateMixtureConfig:

    def test_valid_passes(self) -> None:
        validate_mixture_config("gmm", n_components=4)  # no raise

    def test_unknown_type(self) -> None:
        with pytest.raises(ValueError, match="Unknown mixture type"):
            validate_mixture_config("bogus", n_components=4)

    def test_missing_required(self) -> None:
        with pytest.raises(ValueError, match="Required parameters missing"):
            validate_mixture_config("kmeans")

    @pytest.mark.parametrize("kwargs,msg", [
        ({"n_components": 0}, "positive"),
        ({"n_components": 4, "temperature": 0.0}, "temperature must be positive"),
        ({"n_components": 4, "variance_floor": 0.0}, "variance_floor must be positive"),
        ({"n_components": 4, "isometric_regularizer_strength": -1.0}, "non-negative"),
        ({"n_components": 4, "output_mode": "bad"}, "output_mode must be"),
    ])
    def test_invalid_params_raise(self, kwargs, msg) -> None:
        with pytest.raises(ValueError, match=msg):
            validate_mixture_config("gmm", **kwargs)


class TestCreateFromConfigAndInfo:

    def test_create_from_config(self) -> None:
        layer = create_mixture_from_config({"type": "gmm", "n_components": 5})
        assert isinstance(layer, GMMLayer)
        assert layer.n_components == 5

    def test_create_from_config_missing_type(self) -> None:
        with pytest.raises(ValueError, match="must include 'type'"):
            create_mixture_from_config({"n_components": 4})

    def test_create_from_config_not_dict(self) -> None:
        with pytest.raises(ValueError, match="must be a dictionary"):
            create_mixture_from_config(["gmm"])

    def test_get_mixture_info_keys(self) -> None:
        info = get_mixture_info()
        assert set(info.keys()) == {"rbf", "kmeans", "gmm", "mean_shift", "emeans"}
        for key in ("rbf", "kmeans", "gmm", "mean_shift", "emeans"):
            assert "class" in info[key]
            assert "required_params" in info[key]

    def test_registry_classes(self) -> None:
        assert MIXTURE_REGISTRY["rbf"]["class"] is RBFLayer
        assert MIXTURE_REGISTRY["kmeans"]["class"] is KMeansLayer
        assert MIXTURE_REGISTRY["gmm"]["class"] is GMMLayer
        assert MIXTURE_REGISTRY["mean_shift"]["class"] is MeanShiftLayer
        assert MIXTURE_REGISTRY["emeans"]["class"] is EMeansLayer

    def test_the_package_exports_exactly_these_names(self) -> None:
        """Nothing else in the tree pins ``mixtures.__all__``: an added, dropped or
        duplicated name is caught here."""
        assert sorted(mixtures.__all__) == sorted([
            "RBFLayer",
            "KMeansLayer",
            "GMMLayer",
            "MeanShiftLayer",
            "EMeansLayer",
            "assign_clusters",
            "fit_emeans",
            "resolve_emeans_recipe",
            "MixtureType",
            "MIXTURE_REGISTRY",
            "create_mixture_layer",
            "create_mixture_from_config",
            "get_mixture_info",
            "validate_mixture_config",
        ])
        for name in mixtures.__all__:
            assert hasattr(mixtures, name), name


# ------------------------------------------------------- diagnostics (step 5)

class TestFactoryDiagnostics:
    """Guards for the factory's diagnostic surface: registry isolation, the
    dropped-kwarg warning, the `_KERAS_BASE_PARAMS` lockstep pin, and the
    import-time registry/Literal consistency check.
    """

    def test_get_mixture_info_cannot_corrupt_the_registry(self) -> None:
        """A5: `get_mixture_info()` hands out a DEEP copy.

        Pre-fix the outer dict was `.copy()`-ed, so `optional_params` was the
        SAME object as the module global and a caller reading the "info" dict
        could silently re-default every subsequent `create_mixture_layer` call
        in the process.
        """
        sentinel = 999.0
        original = MIXTURE_REGISTRY["gmm"]["optional_params"]["temperature"]

        info = get_mixture_info()
        info["gmm"]["optional_params"]["temperature"] = sentinel

        assert MIXTURE_REGISTRY["gmm"]["optional_params"]["temperature"] == original, (
            "get_mixture_info() aliased the module-global MIXTURE_REGISTRY: mutating "
            "the returned nested dict changed the registry itself."
        )
        assert create_mixture_layer("gmm", n_components=4).temperature == original

    def test_get_mixture_info_preserves_class_identity(self) -> None:
        """A5's counter-risk: the deep copy must NOT clone the layer classes.

        `create_mixture_from_config` and Keras serializable registration both
        key on class IDENTITY, so a copied class would be a worse bug than the
        aliasing it fixes.
        """
        info = get_mixture_info()
        assert info["rbf"]["class"] is RBFLayer
        assert info["kmeans"]["class"] is KMeansLayer
        assert info["gmm"]["class"] is GMMLayer
        assert info["emeans"]["class"] is EMeansLayer

    def test_unknown_kwarg_warns_but_still_returns_a_layer(self, caplog) -> None:
        """B1 + H-2: the drop is ANNOUNCED, never rejected.

        `plans/SYSTEM.md:185,253` record a deliberate cross-plan decision that
        this factory stays NON-STRICT (unlike `ffn`/`norms`/`embedding`/
        `attention`). Both halves are load-bearing: a layer comes back, AND one
        warning names the misspelled key.
        """
        import logging

        with caplog.at_level(logging.WARNING, logger="dl"):
            layer = create_mixture_layer("gmm", n_components=8, temperture=0.5)

        assert isinstance(layer, GMMLayer), (
            "H-2: the mixtures factory must not raise on an unknown kwarg."
        )
        assert layer.temperature == 1.0  # the registry default, unchanged

        warnings = [
            record for record in caplog.records
            if record.levelno == logging.WARNING and "temperture" in record.message
        ]
        assert len(warnings) == 1, (
            f"expected exactly one warning naming the dropped key 'temperture', "
            f"got {len(warnings)}: {[r.message for r in caplog.records]}"
        )

    def test_keras_base_param_set_matches_the_norms_factory(self) -> None:
        """E7 (regression pin, GREEN on arrival — not a RED proof).

        `mixtures/factory.py:_KERAS_BASE_PARAMS` is a deliberate copy of the
        `norms` one (its own comment says so). Zero drift measured today; this
        pins it, mirroring
        `tests/test_layers/test_activations/test_activation_factory.py`'s
        `test_keras_base_param_set_matches_the_norms_factory`.
        """
        from dl_techniques.layers.mixtures.factory import _KERAS_BASE_PARAMS
        from dl_techniques.layers.norms.factory import (
            _KERAS_BASE_PARAMS as norms_base_params,
        )
        assert _KERAS_BASE_PARAMS == norms_base_params

    def test_registry_and_literal_agree(self) -> None:
        """B5: the shipped `MixtureType` Literal and the registry keys agree."""
        from typing import get_args
        from dl_techniques.layers.mixtures.factory import MixtureType

        assert set(get_args(MixtureType)) == set(MIXTURE_REGISTRY.keys())

    @pytest.mark.parametrize("literal_types,registry_keys,fragment", [
        (("rbf", "kmeans", "gmm", "ghost"), ("rbf", "kmeans", "gmm"), "ghost"),
        (("rbf", "kmeans"), ("rbf", "kmeans", "gmm"), "gmm"),
    ])
    def test_the_consistency_check_actually_fires(
        self, literal_types, registry_keys, fragment
    ) -> None:
        """B5's own RED: the import-time check must reject a real mismatch.

        Exercised through the extracted pure function so no module global is
        perturbed for the rest of the session. `RuntimeError`, not `assert` --
        a bare `assert` is stripped by `python -O`, which would make the check
        silently absent in exactly the deployment that runs optimized.
        """
        from dl_techniques.layers.mixtures.factory import (
            _check_registry_literal_consistency,
        )

        _check_registry_literal_consistency(("rbf",), ("rbf",))  # no raise

        with pytest.raises(RuntimeError, match=fragment):
            _check_registry_literal_consistency(literal_types, registry_keys)


class TestValidOutputModesIsDeclaredOnce:
    """B4 regression pins for the per-class ``VALID_OUTPUT_MODES`` frozensets.

    These are **regression pins, not RED proofs**: they describe a refactor
    (four hand-maintained copies of two sets collapsed to one declaration per
    owning class), not a behaviour change, so most of them were green before
    the refactor too and are labelled as such in ``verification.md``. The one
    thing that measurably changed is covered by
    ``test_the_factory_learns_the_legal_set_from_the_class``.
    """

    @pytest.mark.parametrize("cls,expected", [
        (GMMLayer, {'assignments', 'mixture'}),
        (KMeansLayer, {'assignments', 'mixture'}),
        (RBFLayer, {'basis', 'normalized'}),
        (EMeansLayer, {'assignments', 'mixture', 'indices'}),
    ])
    def test_each_class_declares_its_own_legal_set(self, cls, expected) -> None:
        assert isinstance(cls.VALID_OUTPUT_MODES, frozenset)
        assert set(cls.VALID_OUTPUT_MODES) == expected

    def test_the_two_vocabularies_stay_disjoint(self) -> None:
        """`plan-2026-07-20T160907-7de371a1/D-003`'s actual invariant.

        RBF reuses the kwarg NAME only. If these ever become one set, the
        factory starts accepting 'mixture' for an RBF layer (and the RBF
        constructor then rejects it), which is the regression D-003 exists to
        prevent. Pinning inequality is what keeps the D-012 refactor honest.
        """
        assert RBFLayer.VALID_OUTPUT_MODES != GMMLayer.VALID_OUTPUT_MODES
        assert RBFLayer.VALID_OUTPUT_MODES.isdisjoint(GMMLayer.VALID_OUTPUT_MODES)
        assert GMMLayer.VALID_OUTPUT_MODES == KMeansLayer.VALID_OUTPUT_MODES

    @pytest.mark.parametrize("mtype", sorted(MIXTURE_REGISTRY.keys()))
    def test_the_factory_learns_the_legal_set_from_the_class(self, mtype) -> None:
        """The drift guard: the factory's accepted set IS the class's set.

        Before B4 the factory could only learn a type's legal modes from a
        hardcoded ``if mixture_type == 'rbf'`` branch, so a fourth registered
        type was silently validated against GMM's vocabulary. This asserts by
        exercise, not by reading the source: every legal value is accepted and
        every value legal for the OTHER vocabulary is rejected.
        """
        cls = MIXTURE_REGISTRY[mtype]['class']
        base = {"rbf": {"units": 8}, "kmeans": {"n_clusters": 4},
                "gmm": {"n_components": 4}, "mean_shift": {},
                "emeans": {"n_clusters": 4, "alpha0": 0.5, "total_steps": 10}}[mtype]

        for mode in sorted(cls.VALID_OUTPUT_MODES):
            validate_mixture_config(mtype, output_mode=mode, **base)

        foreign = (
            {'assignments', 'mixture', 'basis', 'normalized', 'indices'}
            - set(cls.VALID_OUTPUT_MODES)
        )
        for mode in sorted(foreign):
            with pytest.raises(ValueError, match="output_mode must be one of"):
                validate_mixture_config(mtype, output_mode=mode, **base)

    @pytest.mark.parametrize("mtype,base", [
        ("rbf", {"units": 8}),
        ("kmeans", {"n_clusters": 4}),
        ("gmm", {"n_components": 4}),
        ("emeans", {"n_clusters": 4, "alpha0": 0.5, "total_steps": 10}),
    ])
    def test_an_illegal_mode_raises_through_both_entry_points(self, mtype, base) -> None:
        """Direct constructor AND ``create_mixture_layer``, offending value named."""
        cls = MIXTURE_REGISTRY[mtype]['class']

        with pytest.raises(ValueError, match="nonsense"):
            cls(output_mode="nonsense", **base)

        with pytest.raises(ValueError, match="nonsense"):
            create_mixture_layer(mtype, output_mode="nonsense", **base)

        # ...and the message names the legal set, sorted, so it is stable across runs.
        legal = str(sorted(cls.VALID_OUTPUT_MODES)).replace("[", r"\[").replace("]", r"\]")
        with pytest.raises(ValueError, match=f"output_mode must be one of {legal}"):
            create_mixture_layer(mtype, output_mode="nonsense", **base)


# --------------------------------------------- one validation rule (B-04)

class TestTheFactoryAndTheConstructorsAgree:
    """B-04: every parameter had two hand-maintained validators that disagreed.

    Measured, pre-fix:

    =============================================  =============================
    call                                           result
    =============================================  =============================
    ``create_mixture_layer('kmeans', n_clusters=4,
    units=-1)``                                   ``ValueError`` -- although
                                                   D-009 says an unknown key is
                                                   warned and dropped
    ``RBFLayer(np.int64(4))`` vs the factory       constructor accepts, factory
                                                   raises
    ``validate_mixture_config('rbf', units=4,
    gamma_init='x')``                              ``TypeError``, not the
                                                   documented ``ValueError``
    ``create_mixture_from_config({'type': ['kmeans'],
    'n_clusters': 2})``                           ``TypeError: unhashable type``,
                                                   escaping the wrapper
    ``create_mixture_layer('mean_shift',
    output_mode='x')``                            "output_mode must be one of []"
    ``validate_mixture_config('mean_shift',
    step_size=3.0)`` / ``bandwidth=0.005``        accepted by the factory's own
                                                   validator, refused by the layer
    =============================================  =============================

    The factory now delegates to ``cls.validate_config``, so there is one rule.
    """

    # (mixture_type, kwargs, message core the CONSTRUCTOR uses)
    BAD_ARGUMENTS = [
        ("kmeans", {"n_clusters": 0}, "n_clusters must be a positive integer"),
        ("kmeans", {"n_clusters": True}, "n_clusters must be a positive integer"),
        ("kmeans", {"n_clusters": 4, "temperature": 0.0}, "temperature must be positive"),
        ("kmeans", {"n_clusters": 4, "temperature": float("nan")}, "temperature must be positive"),
        ("kmeans", {"n_clusters": 4, "momentum": 1.5}, "momentum must be in [0, 1)"),
        ("kmeans", {"n_clusters": 4, "centroid_lr": 0.0}, "centroid_lr must be in (0, 1]"),
        ("kmeans", {"n_clusters": 4, "repulsion_strength": -0.1},
         "repulsion_strength must be non-negative"),
        ("kmeans", {"n_clusters": 4, "min_distance": 0.0}, "min_distance must be positive"),
        ("kmeans", {"n_clusters": 4, "output_mode": "bogus"}, "output_mode must be one of"),
        ("kmeans", {"n_clusters": 4, "cluster_axis": [1.0]}, "cluster_axis entries must be integers"),
        ("gmm", {"n_components": 0}, "n_components must be a positive integer"),
        ("gmm", {"n_components": 4, "temperature": -1.0}, "temperature must be positive"),
        ("gmm", {"n_components": 4, "variance_floor": 0.0}, "variance_floor must be positive"),
        ("gmm", {"n_components": 4, "isometric_regularizer_strength": -1.0},
         "isometric_regularizer_strength must be non-negative"),
        ("gmm", {"n_components": 4, "covariance_type": "bogus"}, "covariance_type must be one of"),
        ("gmm", {"n_components": 4, "covariance_rank": 0},
         "covariance_rank must be a positive integer"),
        ("rbf", {"units": 0}, "units must be positive"),
        ("rbf", {"units": 4, "gamma_init": 0.0}, "gamma_init must be positive"),
        ("rbf", {"units": 4, "repulsion_strength": -1.0},
         "repulsion_strength must be non-negative"),
        ("rbf", {"units": 4, "safety_margin": -1.0}, "safety_margin must be non-negative"),
        ("rbf", {"units": 4, "output_mode": "bogus"}, "output_mode must be one of"),
        ("mean_shift", {"num_steps": 0}, "num_steps must be a positive integer"),
        ("mean_shift", {"bandwidth": 0.005}, "bandwidth must lie in"),
        ("mean_shift", {"step_size": 3.0}, "step_size must be a number in (0, 2)"),
        ("mean_shift", {"kernel": "laplace"}, "kernel must be one of"),
        ("emeans", {"n_clusters": 0, "alpha0": 0.5, "total_steps": 10},
         "n_clusters must be a positive integer"),
        ("emeans", {"n_clusters": 4, "alpha0": 1.5, "total_steps": 10}, "alpha0 must be in (0, 1]"),
        ("emeans", {"n_clusters": 4, "alpha0": 0.5, "total_steps": 0},
         "total_steps must be a positive integer"),
        ("emeans", {"n_clusters": 4, "alpha0": 0.5, "total_steps": 10, "unused_threshold": -1.0},
         "unused_threshold must be None or non-negative"),
        ("emeans", {"n_clusters": 4, "alpha0": 0.5, "total_steps": 10, "spherical": 1},
         "spherical must be a bool"),
        ("emeans", {"n_clusters": 4, "alpha0": 0.5, "total_steps": 10, "assignment_block": 0},
         "assignment_block must be a positive integer"),
        ("emeans", {"n_clusters": 4, "alpha0": 0.5, "total_steps": 10, "output_mode": "bogus"},
         "output_mode must be one of"),
        ("emeans", {"n_clusters": 4, "alpha0": 0.5, "total_steps": 10, "cluster_axis": [1.0]},
         "cluster_axis entries must be integers"),
        ("emeans", {"n_clusters": 4, "alpha0": 0.5, "total_steps": 10, "random_seed": 1.5},
         "random_seed must be None or an integer"),
    ]

    @pytest.mark.parametrize(
        "mixture_type,kwargs,core", BAD_ARGUMENTS,
        ids=[f"{t}:{sorted(k)}" for t, k, _ in BAD_ARGUMENTS],
    )
    def test_the_constructor_and_the_factory_say_the_same_thing(self, mixture_type, kwargs, core):
        cls = MIXTURE_REGISTRY[mixture_type]["class"]

        with pytest.raises(ValueError) as constructor:
            cls(**kwargs)
        with pytest.raises(ValueError) as factory:
            create_mixture_layer(mixture_type, **kwargs)

        assert core in str(constructor.value), (
            f"the constructor message lost the core {core!r}: {constructor.value}"
        )
        assert core in str(factory.value), (
            f"the factory message lost the constructor's core {core!r}: {factory.value}"
        )

    @pytest.mark.parametrize(
        "mixture_type,kwargs,core", BAD_ARGUMENTS,
        ids=[f"{t}:{sorted(k)}" for t, k, _ in BAD_ARGUMENTS],
    )
    def test_the_standalone_validator_raises_the_same_core(self, mixture_type, kwargs, core):
        with pytest.raises(ValueError) as validator:
            validate_mixture_config(mixture_type, **kwargs)
        assert core in str(validator.value)


class TestTheFactoryDropsWhatTheTypeDoesNotTake:
    """D-009: an unknown keyword is WARNED and DROPPED, never raised on."""

    @pytest.mark.parametrize("mixture_type,kwargs", [
        ("kmeans", {"n_clusters": 4, "units": -1}),
        ("kmeans", {"n_clusters": 4, "num_steps": 0}),
        ("gmm", {"n_components": 4, "units": -1}),
        ("rbf", {"units": 4, "n_clusters": -1}),
        ("mean_shift", {"n_clusters": 4, "momentum": 5.0}),
        ("emeans", {"n_clusters": 4, "alpha0": 0.5, "total_steps": 10, "temperature": -1.0}),
    ])
    def test_a_kwarg_of_another_type_warns_and_is_dropped(self, mixture_type, kwargs, caplog):
        import logging

        with caplog.at_level(logging.WARNING, logger="dl"):
            layer = create_mixture_layer(mixture_type, **kwargs)

        assert layer is not None
        dropped = [
            record for record in caplog.records
            if record.levelno == logging.WARNING and "DROPPING" in record.message
        ]
        assert len(dropped) == 1, (
            f"expected exactly one drop warning, got {len(dropped)}: "
            f"{[r.message for r in caplog.records]}"
        )

    def test_the_standalone_validator_also_drops_it(self) -> None:
        # No raise: `units` is not a kmeans parameter.
        validate_mixture_config("kmeans", n_clusters=4, units=-1)


class TestTheFactoryRaisesValueErrorNotTypeError:
    """The docstring promises ValueError; two paths used to raise TypeError."""

    def test_a_non_numeric_gamma_init_is_a_value_error(self) -> None:
        with pytest.raises(ValueError):
            validate_mixture_config("rbf", units=4, gamma_init="x")

    def test_an_unhashable_type_is_a_value_error(self) -> None:
        with pytest.raises(ValueError):
            create_mixture_from_config({"type": ["kmeans"], "n_clusters": 2})

    def test_a_non_string_type_is_a_value_error(self) -> None:
        with pytest.raises(ValueError):
            create_mixture_layer(None, n_clusters=2)


# ------------------------------------------------- the registry is read-only (B-11)

class TestTheRegistryCannotBeMutated:
    """B-11: ``MIXTURE_REGISTRY`` is exported and mutable process-wide.

    ``MIXTURE_REGISTRY['gmm']['optional_params']['temperature'] = 999.0`` made the next
    ``create_mixture_layer('gmm', ...)`` return ``temperature == 999.0`` for the rest of
    the process. D-010 closed that hole for ``get_mixture_info()`` only; the registry
    object itself is in ``__all__``.

    The freeze must keep the registry a real ``dict`` (the repo-wide drift guard asserts
    ``isinstance(optional_params, dict)``) and must keep ``get_mixture_info()`` a deep
    PLAIN copy (``copy.deepcopy`` of a ``MappingProxyType`` raises).
    """

    def test_a_nested_default_cannot_be_reassigned(self) -> None:
        with pytest.raises(TypeError):
            MIXTURE_REGISTRY["gmm"]["optional_params"]["temperature"] = 999.0
        assert create_mixture_layer("gmm", n_components=2).temperature == 1.0

    def test_a_top_level_key_cannot_be_reassigned(self) -> None:
        with pytest.raises(TypeError):
            MIXTURE_REGISTRY["gmm"] = {}
        with pytest.raises(TypeError):
            MIXTURE_REGISTRY["new_type"] = {}

    def test_a_top_level_key_cannot_be_deleted(self) -> None:
        with pytest.raises(TypeError):
            del MIXTURE_REGISTRY["gmm"]
        assert "gmm" in MIXTURE_REGISTRY

    def test_the_required_params_list_cannot_be_edited(self) -> None:
        with pytest.raises(TypeError):
            MIXTURE_REGISTRY["rbf"]["required_params"].append("units")
        with pytest.raises(TypeError):
            MIXTURE_REGISTRY["rbf"]["required_params"][0] = "n_clusters"
        assert MIXTURE_REGISTRY["rbf"]["required_params"] == ["units"]

    def test_the_bulk_mutators_are_refused(self) -> None:
        for call in (
            lambda: MIXTURE_REGISTRY.update({"x": 1}),
            lambda: MIXTURE_REGISTRY.pop("gmm"),
            lambda: MIXTURE_REGISTRY.popitem(),
            lambda: MIXTURE_REGISTRY.clear(),
            lambda: MIXTURE_REGISTRY.setdefault("x", 1),
            lambda: MIXTURE_REGISTRY["gmm"].update({"class": None}),
        ):
            with pytest.raises(TypeError):
                call()

    def test_it_still_reads_like_a_dict(self) -> None:
        """The drift guard and the factory must not have to change."""
        assert isinstance(MIXTURE_REGISTRY, dict)
        assert isinstance(MIXTURE_REGISTRY["gmm"], dict)
        assert isinstance(MIXTURE_REGISTRY["gmm"]["optional_params"], dict)
        assert isinstance(MIXTURE_REGISTRY["rbf"]["required_params"], list)
        assert set(MIXTURE_REGISTRY) == {"rbf", "kmeans", "gmm", "mean_shift", "emeans"}
        assert MIXTURE_REGISTRY["rbf"]["class"] is RBFLayer
        assert dict(MIXTURE_REGISTRY["gmm"]["optional_params"])["temperature"] == 1.0

    def test_get_mixture_info_returns_plain_containers(self) -> None:
        info = get_mixture_info()
        assert type(info) is dict
        assert type(info["gmm"]) is dict
        assert type(info["gmm"]["optional_params"]) is dict
        assert type(info["rbf"]["required_params"]) is list
        assert info["rbf"]["class"] is RBFLayer

        # And the copy is still independent of the registry.
        info["gmm"]["optional_params"]["temperature"] = 999.0
        assert MIXTURE_REGISTRY["gmm"]["optional_params"]["temperature"] == 1.0

    def test_a_config_round_trip_still_works(self) -> None:
        layer = create_mixture_from_config({"type": "gmm", "n_components": 3})
        assert isinstance(layer, GMMLayer) and layer.n_components == 3
