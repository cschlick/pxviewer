"""cctbx-native volume I/O: VolumeData and map_model_manager grouping."""

from __future__ import absolute_import, division, print_function

import os
import sys

from libtbx.test_utils import raises

from pxviewer.regression.tst_utils import (_exercise_selected, have, skip,
    tmp_dir)

if not have("numpy", "iotbx.data_manager", "iotbx.map_model_manager"):
    skip("iotbx data_manager / map_model_manager not available")

import numpy as np                                   # noqa: E402

from pxviewer.volume_io import (VolumeData, encode_hotspot_concern,        # noqa: E402
                                encode_localres,
                                encode_map_box,
                                map_model_manager_from_files,
                                masked_map_copy, sample_at_sites,
                                split_map_model_manager)

_cache = []


def synthetic_mmm():
    """A small in-memory map+model group from cctbx's own synthetic example.

    Built once per process. Shared, so exercises that would mutate it make their own.
    """
    if not _cache:
        from iotbx.map_model_manager import map_model_manager

        mmm = map_model_manager()
        mmm.generate_map()
        _cache.append(mmm)
    return _cache[0]


def exercise_metadata_from_a_map_manager():
    vol = VolumeData.from_map_manager(synthetic_mmm().map_manager())

    assert vol.grid == (30, 40, 32)
    assert vol.array.shape == (30, 40, 32)
    assert vol.array.dtype == np.float64
    assert vol.origin == (0, 0, 0)
    assert len(vol.unit_cell) == 6
    assert vol.unit_cell_grid == (30, 40, 32)
    assert len(vol.pixel_sizes) == 3
    assert isinstance(vol.space_group, str)

    stats = vol.stats()
    assert stats["min"] <= stats["mean"] <= stats["max"]
    assert vol.suggested_iso() > 0


def exercise_the_opening_contour_is_a_guess_not_a_constant():
    """suggested_iso derives the level that leaves a small share of voxels
    above it — a noise map lands near the classic ~1.6 sigma, a blob-dominated
    map tightens until the surface hugs the dense core instead of hiding
    whatever was loaded with it as an opaque ball, and a flat grid falls back
    to the constant (figfuzz fig3)."""
    from pxviewer.volume_io import DEFAULT_ISO_SIGMA

    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 1.0, (60, 60, 60)).astype(np.float32)
    noise_sigma = VolumeData.from_numpy(noise).suggested_iso()
    # N(0,1): the 95th percentile sits at ~1.64 sigma
    assert 1.2 < noise_sigma < 2.2, noise_sigma

    # One broad smooth mass over noise: a fixed sigma opens as an
    # everything-ball; the guess must tighten until only the dense core shows.
    x, y, z = np.meshgrid(*[np.linspace(-1, 1, 40)] * 3, indexing="ij")
    blob = (np.exp(-(x ** 2 + y ** 2 + z ** 2) * 2.0) * 5.0
            + rng.normal(0, 0.02, x.shape)).astype(np.float32)
    blob_sigma = VolumeData.from_numpy(blob).suggested_iso()
    assert blob_sigma > noise_sigma, (blob_sigma, noise_sigma)
    # and the suggested level must actually cut a contour, not empty the map
    st = blob.astype(np.float64)
    level = st.mean() + blob_sigma * st.std()
    assert blob.min() < level < blob.max()

    flat = VolumeData.from_numpy(np.ones((10, 10, 10), dtype=np.float32))
    assert flat.suggested_iso() == DEFAULT_ISO_SIGMA


def exercise_trimmed_slices_to_the_density():
    """A masked display map is exactly zero outside the mask, so slicing it to
    its nonzero voxels loses nothing — and tightens the grid extent the
    viewport's bounding sphere fits to. The origin shifts so kept voxels stay
    put; a map with no zero border returns itself."""
    vol = VolumeData.from_numpy(np.zeros((20, 20, 20), dtype=np.float32),
                                origin=(5, 5, 5), name="m")
    arr = vol.array
    arr[7:10, 8:12, 9:11] = 3.0
    trimmed = vol.trimmed()
    assert trimmed.grid == (7, 8, 6), trimmed.grid   # nonzero extent + pad 2 each side
    assert trimmed.origin == (10, 11, 12), trimmed.origin
    np.testing.assert_allclose(trimmed.array, arr[5:12, 6:14, 7:13])

    noisy = VolumeData.from_numpy(np.ones((8, 8, 8), dtype=np.float32), name="n")
    assert noisy.trimmed() is noisy
    empty = VolumeData.from_numpy(np.zeros((8, 8, 8), dtype=np.float32), name="e")
    assert empty.trimmed() is empty


def exercise_the_array_is_lazy_and_cached():
    """Metadata and re-writing the map need only the map_manager, so the flex->numpy copy
    is deferred until something actually asks for values."""
    vol = VolumeData.from_map_manager(synthetic_mmm().map_manager())
    assert vol._array is None            # not materialized until asked for
    first = vol.array
    assert vol._array is first           # cached
    assert vol.array is first


def exercise_splitting_groups_the_model_and_its_maps():
    model_data, volumes = split_map_model_manager(synthetic_mmm(), name="demo")

    assert model_data is not None
    assert model_data.n_atoms > 0
    # One VolumeData per map cctbx holds, keeping their ids.
    assert [v.map_id for v in volumes] == list(synthetic_mmm().map_id_list())
    assert "map_manager" in [v.map_id for v in volumes]
    by_id = dict((v.map_id, v) for v in volumes)
    assert by_id["map_manager"].name == "demo:map_manager"
    assert by_id["map_manager"].grid == (30, 40, 32)


def exercise_a_roundtrip_through_files_rebuilds_the_group():
    """Write map+model, reload as a group via DataManager, and split it back."""
    mmm = synthetic_mmm()
    with tmp_dir() as work:
        map_path = os.path.join(work, "map.mrc")
        model_path = os.path.join(work, "model.pdb")
        mmm.map_manager().write_map(map_path)
        with open(model_path, "w") as fh:
            fh.write(mmm.model().model_as_pdb())

        # A single map file on its own -> one VolumeData.
        vol = VolumeData.from_map_file(map_path)
        assert vol.grid == (30, 40, 32)
        assert vol.name == "map.mrc"

        # Model + map together -> cctbx builds the group; we split it.
        group = map_model_manager_from_files(model_file=model_path,
                                             map_files=[map_path])
        model_data, volumes = split_map_model_manager(group)
        assert model_data is not None and model_data.n_atoms > 0
        assert len(volumes) == 1 and volumes[0].grid == (30, 40, 32)


def exercise_write_map_is_reloadable():
    vol = VolumeData.from_map_manager(synthetic_mmm().map_manager())
    with tmp_dir() as work:
        out = os.path.join(work, "out.mrc")
        vol.write_map(out)
        assert os.path.exists(out)

        reloaded = VolumeData.from_map_file(out)
        assert reloaded.grid == vol.grid
        assert np.allclose(reloaded.array, vol.array, atol=1e-4)


def exercise_masking_leaves_the_real_map_alone():
    """The map the viewer draws and the map it refines against are the same object, so
    masking must copy. cctbx's mask_all_maps_around_atoms masks in place -- using it here
    would quietly put holes in the density minimization is fitting to."""
    from iotbx.map_model_manager import map_model_manager

    # Its own manager: this one is about mutation, so it must not share the cached group.
    mmm = map_model_manager()
    mmm.generate_map()
    before = mmm.map_manager().map_data().as_numpy_array().copy()
    ids_before = set(mmm.map_id_list())

    masked = masked_map_copy(mmm, "map_manager", 3.0)

    after = mmm.map_manager().map_data().as_numpy_array()
    assert np.array_equal(before, after)              # the real map is whole
    assert set(mmm.map_id_list()) == ids_before       # scratch maps cleaned up

    # The copy has lost the density away from the model.
    kept = masked.map_data().as_numpy_array()
    occupied = lambda d: float((np.abs(d) > 1e-4).mean())      # noqa: E731
    assert occupied(kept) < 0.5 * occupied(before)


def exercise_a_real_space_difference_is_flat_until_the_model_is_wrong():
    """The two claims that make the subtraction worth showing.

    A model in its own map must difference to *nothing* -- that is the test of the
    scaling, and a gain or background left unfitted would put a pedestal of fake
    density over the whole box. Move some of that model and the difference must answer
    at both signs: positive where the map has density the model no longer accounts
    for, negative where the model sits with no map under it.
    """
    from scitbx.array_family import flex

    from pxviewer.volume_io import real_space_difference_map

    mmm = synthetic_mmm()
    volume = VolumeData.from_map_manager(mmm.map_manager())

    flat = real_space_difference_map(volume, mmm.model(), d_min=3.0).array
    assert abs(flat).max() < 1e-6 * max(abs(volume.array).max(), 1e-9), (
        "a model in its own map left %.3g of difference behind" % abs(flat).max())

    moved = mmm.model().deep_copy()
    sites = moved.get_sites_cart()
    moved.set_sites_cart(sites + flex.vec3_double(sites.size(), (1.5, 1.0, 0.5)))
    signed = real_space_difference_map(volume, moved, d_min=3.0).array
    sigma = signed.std()
    assert sigma > 0
    assert signed.max() / sigma > 3.0, "no unexplained density where the model left"
    assert signed.min() / sigma < -3.0, "no negative where the model sits unsupported"


def exercise_encode_localres_carries_an_optional_palette():
    """The payload header says how many ramp colors follow; zero means the frontend's
    built-in resolution ramp, so a plain localres payload differs only by the count."""
    import struct

    from pxviewer.volume_io import encode_localres

    mm = synthetic_mmm().map_manager()
    plain = encode_localres(mm, mm, iso_level=1.5, domain=(4.0, 14.0))
    iso, lo, hi, n = struct.unpack_from("<fffI", plain)
    assert (round(iso, 5), lo, hi, n) == (1.5, 4.0, 14.0, 0)

    ramp = [0xEC4899, 0x2DD4BF]
    branded = encode_localres(mm, mm, iso_level=1.5, domain=(4.0, 14.0), palette=ramp)
    assert struct.unpack_from("<fffI", branded)[3] == 2
    assert list(struct.unpack_from("<2I", branded, 16)) == ramp
    assert branded[16 + 8:] == plain[16:]      # same grids after either header


def exercise_constructors_and_transforms_validate_before_cctbx():
    """Lower-level factories are API boundaries too: malformed grids, paths,
    factors and labels fail before cctbx builds state or writes a file."""
    mm = synthetic_mmm().map_manager()

    class BadGridManager(object):
        def map_data(self):
            return object()

        def crystal_symmetry(self):
            return object()

        def unit_cell(self):
            return object()

        def pixel_sizes(self):
            return (1.0, 1.0, 1.0)

    with raises(ValueError):
        VolumeData(BadGridManager())
    with raises(ValueError):
        VolumeData(None)
    for call in (
        lambda: VolumeData.from_map_manager(None),
        lambda: VolumeData.from_map_manager(3),
        lambda: VolumeData.from_map_manager(mm, name=""),
        lambda: VolumeData.from_map_manager(mm, map_id=True),
        lambda: VolumeData.from_map_file(None),
        lambda: VolumeData.from_map_file(3),
        lambda: VolumeData.from_map_file("missing.map"),
        lambda: VolumeData.from_map_file(os.getcwd()),
        lambda: VolumeData.from_map_file(mm, data_manager=3),
    ):
        with raises(ValueError):
            call()

    good = np.ones((4, 5, 6), dtype=np.float32)
    for array in (None, 3, True, "", np.zeros((4, 5)), np.zeros((2, 2, 2, 2)),
                  np.zeros((0, 2, 2)), np.ones((2, 2, 2), dtype=bool),
                  np.array([["x"] * 2] * 3).reshape(3, 2, 1),
                  np.array([[[float("nan")]]])):
        with raises(ValueError):
            VolumeData.from_numpy(array)
    for spacing in (None, True, np.bool_(True), "", [1], [1, 1, 1, 1],
                    [1, "2", 1], [1, float("nan"), 1], [1, 0, 1], -1):
        with raises(ValueError):
            VolumeData.from_numpy(good, spacing=spacing)
    for origin in (None, 3, "", [0, 0], [0, 0, 0, 0], [0, "0", 0],
                   [0, True, 0], [0, np.bool_(True), 0],
                   [0, float("nan"), 0], [0, 0.5, 0]):
        with raises(ValueError):
            VolumeData.from_numpy(good, origin=origin)

    vol = VolumeData.from_numpy(good, name="grid")
    for call in (
        lambda: vol.decimated(None), lambda: vol.decimated(True),
        lambda: vol.decimated(0), lambda: vol.decimated(1.5),
        lambda: vol.trimmed(None), lambda: vol.trimmed(True),
        lambda: vol.trimmed(-1), lambda: vol.trimmed(1.5),
    ):
        with raises(ValueError):
            call()

    with tmp_dir() as work:
        map_path = os.path.join(work, "input.mrc")
        vol.write_map(map_path)
        with raises(ValueError):
            VolumeData.from_map_file(map_path, data_manager=3)

        link_path = os.path.join(work, "linked.mrc")
        os.symlink(map_path, link_path)
        with raises(ValueError):
            vol.write_map(link_path)
        with open(map_path, "rb") as fh:
            assert fh.read(4)

        class PartialWriter(object):
            def write_map(self, path):
                with open(path, "wb") as fh:
                    fh.write(b"partial")
                raise RuntimeError("writer failed")

        vol.map_manager = PartialWriter()
        partial_path = os.path.join(work, "partial.mrc")
        with raises(RuntimeError):
            vol.write_map(partial_path)
        assert not os.path.exists(partial_path)
        assert not [name for name in os.listdir(work) if "partial" in name]
        with raises(ValueError):
            vol.write_map(os.path.join(work, "shifted.mrc"), working_frame=True)
        vol.map_manager = mm

        os.remove(map_path)
        missing_parent = os.path.join(work, "missing", "map.mrc")
        directory = os.path.join(work, "dir")
        os.mkdir(directory)
        for path in (None, 3, True, "", missing_parent, directory,
                     os.path.join(work, "has\0nul.mrc")):
            with raises(ValueError):
                vol.write_map(path)
        for call in (lambda: vol.write_map(os.path.join(work, "x.mrc"),
                                           working_frame="yes"),
                     lambda: vol.write_map(os.path.join(work, "x.mrc"),
                                           working_frame=1)):
            with raises(ValueError):
                call()
        assert not os.path.exists(os.path.join(work, "x.mrc"))
        assert not os.path.exists(missing_parent)


def exercise_group_and_sampling_boundaries_are_transactional():
    """A malformed group call cannot turn paths into character sequences, a
    truthy flag into a bool, or a wrong-shaped site list into a reshape."""
    from iotbx.map_model_manager import map_model_manager

    mmm = synthetic_mmm()
    mm = mmm.map_manager()
    model = mmm.model()

    class StringMapIds(object):
        def model(self):
            return model

        def map_id_list(self):
            return "map_manager"

        def get_map_manager_by_id(self, map_id):
            return mm

        def deep_copy(self):
            return self

    class DeferredMap(object):
        def map_data(self):
            raise AssertionError("map data reached before sites validation")

        def crystal_symmetry(self):
            return object()

        def unit_cell(self):
            return object()

        def pixel_sizes(self):
            return (1.0, 1.0, 1.0)

    for call in (
        lambda: split_map_model_manager(StringMapIds()),
        lambda: split_map_model_manager(None),
        lambda: split_map_model_manager(3),
        lambda: split_map_model_manager(mmm, name=""),
        lambda: masked_map_copy(None, "map_manager", 3.0),
        lambda: masked_map_copy(3, "map_manager", 3.0),
        lambda: masked_map_copy(mmm, None, 3.0),
        lambda: masked_map_copy(mmm, "", 3.0),
        lambda: masked_map_copy(mmm, "missing", 3.0),
        lambda: masked_map_copy(mmm, "map_manager", None),
        lambda: masked_map_copy(mmm, "map_manager", True),
        lambda: masked_map_copy(mmm, "map_manager", float("nan")),
        lambda: masked_map_copy(mmm, "map_manager", -1),
        lambda: masked_map_copy(mmm, "map_manager", 3.0, model=3),
        lambda: masked_map_copy(map_model_manager(map_manager=mm.deep_copy()),
                                "map_manager", 3.0),
    ):
        with raises(ValueError):
            call()

    for call in (
        lambda: map_model_manager_from_files(model_file=3),
        lambda: map_model_manager_from_files(model_file=True),
        lambda: map_model_manager_from_files(model_file="missing.pdb"),
        lambda: map_model_manager_from_files(map_files=None),
        lambda: map_model_manager_from_files(map_files=3),
        lambda: map_model_manager_from_files(map_files="map.mrc"),
        lambda: map_model_manager_from_files(map_files=[None]),
        lambda: map_model_manager_from_files(map_files=[3]),
        lambda: map_model_manager_from_files(map_files=["missing.map"]),
        lambda: map_model_manager_from_files(ignore_symmetry_conflicts="yes"),
        lambda: map_model_manager_from_files(data_manager=3),
    ):
        with raises(ValueError):
            call()

    sites = np.array([[0.0, 0.0, 0.0]])
    with raises(ValueError):
        sample_at_sites(DeferredMap(), "bad")
    for manager in (None, 3, True, "map"):
        with raises(ValueError):
            sample_at_sites(manager, sites)
    for bad_sites in (None, 3, True, "", np.zeros(3), np.zeros((1, 4)),
                      np.zeros((1, 1, 3)), np.array([[True] * 3]),
                      np.array([[object()] * 3]),
                      np.array([[0.0, 0.0, float("nan")]]),
                      np.array([[0.0, 0.0, float("inf")]])):
        with raises(ValueError):
            sample_at_sites(mm, bad_sites)
    for bad_array in (np.zeros((2, 2)), np.zeros((1, 2, 3)),
                      np.zeros(mm.map_data().all(), dtype=bool),
                      np.zeros(mm.map_data().all(), dtype=object),
                      np.zeros(mm.map_data().all()) + float("nan")):
        with raises(ValueError):
            sample_at_sites(mm, sites, array=bad_array)

    values = sample_at_sites(mm, sites)
    assert values.shape == (1,)
    assert np.isfinite(values).all()


def exercise_wire_encoders_validate_their_headers():
    """A bad contour, domain or palette cannot become a wire payload: the
    frontend trusts the header to describe real finite state."""
    mm = synthetic_mmm().map_manager()
    for call in (
        lambda: encode_map_box(None), lambda: encode_map_box(3),
        lambda: encode_map_box(mm, level=None),
        lambda: encode_map_box(mm, level=True),
        lambda: encode_map_box(mm, level="1.5"),
        lambda: encode_map_box(mm, level=float("nan")),
        lambda: encode_map_box(mm, level=-1),
        lambda: encode_map_box(mm, level=1e100),
        lambda: encode_hotspot_concern(mm, concern_knee=1e100),
        lambda: encode_map_box(mm, is_difference="yes"),
        lambda: encode_map_box(mm, is_difference=1),
    ):
        with raises(ValueError):
            call()

    for call in (
        lambda: encode_localres(None, mm, iso_level=1.0, domain=(1, 2)),
        lambda: encode_localres(mm, None, iso_level=1.0, domain=(1, 2)),
        lambda: encode_localres(mm, mm, iso_level=None, domain=(1, 2)),
        lambda: encode_localres(mm, mm, iso_level=True, domain=(1, 2)),
        lambda: encode_localres(mm, mm, iso_level=float("nan"), domain=(1, 2)),
        lambda: encode_localres(mm, mm, iso_level=1.0, domain=None),
        lambda: encode_localres(mm, mm, iso_level=1.0, domain="12"),
        lambda: encode_localres(mm, mm, iso_level=1.0, domain=(1,)),
        lambda: encode_localres(mm, mm, iso_level=1.0, domain=(1, True)),
        lambda: encode_localres(mm, mm, iso_level=1.0, domain=(1, float("inf"))),
        lambda: encode_localres(mm, mm, iso_level=1.0, domain=(2, 1)),
        lambda: encode_localres(mm, mm, iso_level=1.0, domain=(1, 2),
                                palette="ff0000"),
        lambda: encode_localres(mm, mm, iso_level=1.0, domain=(1, 2),
                                palette=[True]),
        lambda: encode_localres(mm, mm, iso_level=1.0, domain=(1, 2),
                                palette=[np.bool_(True)]),
        lambda: encode_localres(mm, mm, iso_level=1.0, domain=(1, 2),
                                palette=[1.5]),
        lambda: encode_localres(mm, mm, iso_level=1.0, domain=(1, 2),
                                palette=[-1]),
        lambda: encode_localres(mm, mm, iso_level=1.0, domain=(1, 2),
                                palette=[0x1000000]),
    ):
        with raises(ValueError):
            call()

    smaller = VolumeData.from_numpy(np.ones((4, 4, 4), dtype=np.float32)).map_manager
    with raises(ValueError):
        encode_localres(mm, smaller, iso_level=1.0, domain=(1, 2))
    assert encode_map_box(mm)
    assert encode_localres(mm, mm, iso_level=1.0, domain=(1, 2),
                           palette=[0xFF0000])


def run():
    for name, fn in sorted(globals().items()):
        if name.startswith("exercise") and _exercise_selected(name):
            print("  %s" % name)
            sys.stdout.flush()
            fn()
    print("OK")


if __name__ == "__main__":
    run()
