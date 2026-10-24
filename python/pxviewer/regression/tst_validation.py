"""The MolProbity validation registry and its six validators.

Each validator gets at least a smoke assertion on 1ubq. Three of them build restraints and
need a monomer library (rotamers, cablam, rama_z); the other three (ramachandran, cbetadev,
omegalyze) run off the hierarchy alone.
"""

from __future__ import absolute_import, division, print_function

import sys

from libtbx.test_utils import raises

from pxviewer import validation
from pxviewer.regression.tst_utils import (data_path, _exercise_selected,
    have, skip)

if not have("iotbx.data_manager"):
    skip("iotbx.data_manager not available")

#: Every validator that must be registered, in the stable (sorted-by-key) order.
EXPECTED_KEYS = ["cablam", "cbetadev", "omegalyze", "rama_z", "ramachandran", "rotamers"]

#: Validators that need a monomer library (restraints) to run.
NEEDS_MONOMER_LIB = set(["rotamers", "cablam", "rama_z"])

RAMA_COLUMNS = ["chain", "resid", "res", "phi", "psi", "type", "score"]

_cache = []


def model():
    """1UBQ, read once per process."""
    if not _cache:
        from iotbx.data_manager import DataManager

        dm = DataManager()
        dm.process_model_file(data_path("1ubq.pdb"))
        _cache.append(dm.get_model())
    return _cache[0]


def runnable(key, module):
    """Whether this validator can run here, reporting why if not."""
    if not have(module):
        print("  skipping %s: %s not available" % (key, module))
        return False
    if key in NEEDS_MONOMER_LIB:
        from pxviewer.geometry import monomer_library_available

        if not monomer_library_available():
            print("  skipping %s: no monomer library" % key)
            return False
    return True


def smoke(key):
    """Run one validator on 1ubq and assert the shared result invariants."""
    spec = dict((s.key, s) for s in validation.validators())[key]
    result = spec.run(model())
    assert isinstance(result, validation.ValidationResult)
    assert result.key == key
    assert result.title == spec.title
    assert result.columns                                  # a non-empty header
    assert all(len(row) == len(result.columns) for row in result.rows)
    # Markup is a list of kinemage primitives, each a dict with kind + color.
    assert isinstance(result.markup, list)
    assert all(m["kind"] in set(["vectors", "dots", "balls", "triangles"])
               and len(m["color"]) == 3 for m in result.markup)
    assert isinstance(result.summary, str) and result.summary
    return result


# --- registry ----------------------------------------------------------------


def exercise_validators_list_all_six_in_stable_order():
    assert [spec.key for spec in validation.validators()] == EXPECTED_KEYS


def exercise_channel_for_is_distinct_per_validator():
    channels = dict((key, validation.channel_for(key)) for key in EXPECTED_KEYS)
    # One distinct channel each, all clear of the probe2 channels (0 and 1).
    assert len(set(channels.values())) == len(EXPECTED_KEYS)
    assert min(channels.values()) >= validation.CHANNEL_BASE
    # Channels follow the stable validator order from CHANNEL_BASE.
    assert channels == dict(
        (key, validation.CHANNEL_BASE + i) for i, key in enumerate(EXPECTED_KEYS))


# --- per-validator smoke tests -----------------------------------------------


def exercise_ramachandran_on_ubiquitin():
    if not runnable("ramachandran", "mmtbx.validation.ramalyze"):
        return
    result = smoke("ramachandran")
    assert result.columns == RAMA_COLUMNS
    assert len(result.rows) == 74


def exercise_rotamers_on_ubiquitin():
    if not runnable("rotamers", "mmtbx.validation.rotalyze"):
        return
    result = smoke("rotamers")
    assert "rotamer" in result.columns
    assert result.rows                        # 1ubq has side chains to score


def exercise_cbetadev_on_ubiquitin():
    if not runnable("cbetadev", "mmtbx.validation.cbetadev"):
        return
    result = smoke("cbetadev")
    assert "deviation" in result.columns
    assert result.rows


def exercise_omegalyze_on_ubiquitin():
    if not runnable("omegalyze", "mmtbx.validation.omegalyze"):
        return
    result = smoke("omegalyze")
    assert "omega" in result.columns
    assert result.rows


def exercise_cablam_on_ubiquitin():
    if not runnable("cablam", "mmtbx.validation.cablam"):
        return
    result = smoke("cablam")
    assert "cablam" in result.columns
    assert result.rows


def exercise_rama_z_on_ubiquitin():
    if not runnable("rama_z", "mmtbx.validation.rama_z"):
        return
    result = smoke("rama_z")
    # Whole-model metric: the four fixed regions, and no per-residue markup.
    assert result.columns == ["region", "z_score", "std_err"]
    assert result.markup == []
    assert [row[0] for row in result.rows] == ["Helix", "Sheet", "Loop", "Whole"]


def exercise_one_validator_raising_loses_only_itself():
    """run_all must isolate failures: before m06, a single crashing validator
    (rama_z on a too-small model) discarded every computed result and the job
    reported success with an empty tab. A raised validator becomes an
    error-carrying result in place; the rest still answer."""
    structure = model()
    key = "cbetadev"
    specs = dict((s.key, s) for s in validation.validators())
    spec = specs[key]

    def boom(m):
        raise RuntimeError("simulated validator crash")

    validation._REGISTRY[key] = spec._replace(run=boom)
    try:
        results = validation.run_all(structure)
    finally:
        validation._REGISTRY[key] = spec

    by_key = dict((r.key, r) for r in results)
    assert len(results) == len(EXPECTED_KEYS)          # nothing dropped
    bad = by_key[key]
    assert bad.error and "simulated" in bad.error      # the crash is carried
    assert "failed" in bad.summary
    assert bad.key == key and bad.title == spec.title  # the tab still exists
    for r in results:
        if r.key != key:
            assert not r.error, (r.key, r.error)       # survivors are clean


def exercise_every_validator_labels_its_tab_and_explains_its_columns():
    """Two things a results table cannot supply for itself.

    A short tab label, because eight sub-tabs across the panel elide to "Cbeta devi..."
    otherwise; and one sentence saying what the numbers *are*. A column of "0.041" or
    "26.39" is unreadable without knowing whether it is Angstrom, degrees, a percentage
    of a reference distribution or a standard deviation -- and every one of those units
    is in play across these six validators. Registry-driven, so a validator added later
    cannot ship a table of bare numbers.
    """
    structure = model()
    for result in validation.run_all(structure):
        assert result.tab, "%s has no short tab label" % result.key
        assert len(result.tab) <= 12, (result.key, result.tab)
        assert isinstance(result.notes, str) and len(result.notes) > 40, (
            "%s does not say what its columns mean" % result.key)
        # The sentence has to name units or a threshold to be worth the space.
        assert any(word in result.notes for word in
                   ("degrees", "Angstrom", "percentage", "%", "standard deviations",
                    "0 to 1")), (result.key, result.notes)


def exercise_validator_boundaries_reject_malformed_inputs():
    from pxviewer.validation import (cablam, cbetadev, omegalyze, rama_z,
                                     ramachandran, rotamers)

    for module in (rotamers, ramachandran, cablam, cbetadev, omegalyze,
                   rama_z):
        with raises(ValueError):
            module._fmt(True, 1)
        with raises(ValueError):
            module._fmt("bad", 1)
        with raises(ValueError):
            module._fmt(1.0, -1)

    for module in (rotamers, ramachandran, cablam, cbetadev, omegalyze,
                   rama_z):
        with raises(ValueError):
            module.run(object())

    with raises(ValueError):
        rotamers._chi(True, 0)
    with raises(ValueError):
        rotamers._chi("123", 0)
    with raises(ValueError):
        rotamers._outlier_ids("A1")
    with raises(ValueError):
        rotamers._outlier_ids([("A",)])
    with raises(ValueError):
        rotamers._sidechain_vectors(object(), [])

    class Feedback:
        cablam_outlier = "yes"
        cablam_disfavored = False
        c_alpha_geom_outlier = False
        alpha = False
        beta = False
        threeten = False
    with raises(ValueError):
        cablam._classify(Feedback())

    with raises(ValueError):
        validation.register(3, "title")
    with raises(ValueError):
        validation.register("bad", 4)
    with raises(ValueError):
        validation.register("bad", "title")(3)
    with raises(ValueError):
        validation.channel_for(3)
    with raises(ValueError):
        validation.run_all(model(), keys="rama")
    with raises(ValueError):
        validation.run_all(model(), keys=["missing"])
    with raises(ValueError):
        validation.run_all(model(), analysis=object())

    result_args = dict(key="test", title="Test", columns=["chain"],
                       rows=[["A"]], markup=[], summary="one")
    with raises(ValueError):
        validation.ValidationResult(**dict(result_args, rows=[["A", "B"]]))
    with raises(ValueError):
        validation.ValidationResult(
            **dict(result_args, markup=[{"kind": "dots"}]))
    with raises(ValueError):
        validation.ValidationResult(
            **dict(result_args,
                   markup=[{"kind": "dots", "points": [[0.0, 1.0, float("nan")]]}]))
    with raises(ValueError):
        validation.ValidationResult(**dict(result_args, columns="chain"))
    with raises(ValueError):
        validation.ValidationResult(**dict(result_args, rows=["A"]))

    validation.register("zz_bad_result", "Bad result")(lambda model: object())
    try:
        results = validation.run_all(model(), keys=["zz_bad_result"])
    finally:
        validation._REGISTRY.pop("zz_bad_result", None)
    assert len(results) == 1
    assert "not ValidationResult" in results[0].error


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
