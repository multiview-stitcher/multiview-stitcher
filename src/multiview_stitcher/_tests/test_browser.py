"""
Tests for the browser execution environment.

These run on CPython and cover the platform boundaries the browser depends on:
JSON round trips, reading OME-Zarr through an HTTP-shaped store, the worker
RPC surface, distributed registration through a bridge, cache invalidation and
the virtual OME-Zarr chunks Neuroglancer reads.
"""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import xarray as xr

from multiview_stitcher import (
    elastix,
    fusion,
    msi_utils,
    ngff_utils,
    registration,
    sample_data,
)
from multiview_stitcher import spatial_image_utils as si_utils
from multiview_stitcher.browser import (
    FusionOptions,
    LocalBridge,
    RegistrationOptions,
    Session,
    SessionSpec,
    SourceSpec,
    WorkerRuntime,
    directory_fetch,
    example_data,
    open_http_store,
    serialization,
)
from multiview_stitcher.browser import czi as browser_czi
from multiview_stitcher.browser import dataset as browser_dataset
from multiview_stitcher.browser import session as session_module
from multiview_stitcher.browser import store as browser_store


@pytest.fixture
def tiles_on_disk(tmp_path):
    """Two overlapping 2D tiles written as OME-Zarr v0.4."""
    sims = sample_data.generate_tiled_dataset(
        ndim=2,
        N_c=1,
        N_t=1,
        tile_size=256,
        tiles_x=2,
        tiles_y=1,
        overlap=64,
        zoom=8,
        drift_scale=0,
        shift_scale=8,
    )

    urls = []
    for index, sim in enumerate(sims):
        url = str(tmp_path / f"tile_{index}.ome.zarr")
        msim = msi_utils.get_msim_from_sim(sim, scale_factors=[{"y": 2, "x": 2}])
        ngff_utils.write_sim_to_ome_zarr(
            msi_utils.get_sim_from_msim(msim),
            output_zarr_url=url,
            downscale_factors_per_spatial_dim={"y": 2, "x": 2},
            overwrite=True,
            show_progressbar=False,
        )
        urls.append(url)

    return urls


@pytest.fixture
def singleton_z_tiles_on_disk(tmp_path):
    """Two overlapping 3D tiles whose z axis contains a single plane."""
    image = np.random.default_rng(0).random((64, 120))
    urls = []

    for index, (offset, shift) in enumerate(((0, 0.0), (40, 3.0))):
        sim = si_utils.get_sim_from_array(
            image[None, :, offset : offset + 80],
            dims=["z", "y", "x"],
            scale={"z": 1.0, "y": 1.0, "x": 1.0},
            translation={
                "z": 3.0,
                "y": 0.0,
                "x": float(offset) + shift,
            },
        )
        url = str(tmp_path / f"singleton_z_tile_{index}.ome.zarr")
        ngff_utils.write_sim_to_ome_zarr(
            sim,
            output_zarr_url=url,
            overwrite=True,
            show_progressbar=False,
        )
        urls.append(url)

    return urls


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def test_affine_json_round_trip():
    from multiview_stitcher import param_utils

    xaffine = param_utils.affine_to_xaffine(
        np.array([[1.0, 0.2, 3.0], [0.0, 1.0, -4.0], [0.0, 0.0, 1.0]]),
        t_coords=[0, 1],
    )

    payload = json.loads(
        json.dumps(serialization.affine_to_json(xaffine))
    )
    restored = serialization.affine_from_json(payload)

    xr.testing.assert_allclose(xaffine, restored)
    assert restored.dims == xaffine.dims
    assert list(restored.coords["t"].values) == [0, 1]


def test_to_jsonable_survives_json_dumps():
    payload = serialization.to_jsonable(
        {
            "int": np.int64(3),
            "float": np.float32(1.5),
            "array": np.arange(4).reshape(2, 2),
            "nested": [{"a": np.bool_(True)}],
        }
    )
    assert json.loads(json.dumps(payload)) == {
        "int": 3,
        "float": 1.5,
        "array": [[0, 1], [2, 3]],
        "nested": [{"a": True}],
    }


def test_stack_properties_round_trip():
    props = {
        "origin": {"y": 1.5, "x": -2.0},
        "spacing": {"y": 0.5, "x": 0.5},
        "shape": {"y": 10, "x": 12},
    }
    restored = serialization.stack_properties_from_json(
        json.loads(json.dumps(serialization.stack_properties_to_json(props)))
    )
    assert restored == props


# ---------------------------------------------------------------------------
# HTTP-shaped zarr store
# ---------------------------------------------------------------------------


def test_open_msim_through_http_store(tiles_on_disk, tmp_path):
    """The store reads exactly what a direct path read produces."""
    fetch = directory_fetch(tmp_path)
    url = "/" + tiles_on_disk[0].split("/")[-1]

    via_http = ngff_utils.read_msim_from_ome_zarr(
        open_http_store(url, fetch=fetch), array_backend="zarr"
    )
    direct = ngff_utils.read_msim_from_ome_zarr(
        tiles_on_disk[0], array_backend="zarr"
    )

    assert msi_utils.get_sorted_scale_keys(
        via_http
    ) == msi_utils.get_sorted_scale_keys(direct)
    np.testing.assert_array_equal(
        np.asarray(msi_utils.get_sim_from_msim(via_http).data),
        np.asarray(msi_utils.get_sim_from_msim(direct).data),
    )
    assert si_utils.get_spacing_from_sim(
        msi_utils.get_sim_from_msim(via_http)
    ) == si_utils.get_spacing_from_sim(msi_utils.get_sim_from_msim(direct))


def test_http_store_reports_missing_keys(tmp_path):
    store = open_http_store("/nowhere", fetch=directory_fetch(tmp_path))
    assert store.fetch_key(".zgroup") is None


def test_http_store_caches_metadata_but_not_chunks(tiles_on_disk, tmp_path):
    calls = []
    base_fetch = directory_fetch(tmp_path)

    def counting_fetch(url):
        calls.append(url)
        return base_fetch(url)

    store = browser_store.HttpStoreBase(
        "/" + tiles_on_disk[0].split("/")[-1], fetch=counting_fetch
    )

    store.fetch_key(".zattrs")
    store.fetch_key(".zattrs")
    assert len(calls) == 1

    store.fetch_key("0/0.0.0.0")
    store.fetch_key("0/0.0.0.0")
    assert len(calls) == 3

    store.clear_cache()
    store.fetch_key(".zattrs")
    assert len(calls) == 4


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------


def test_session_load_and_describe(tiles_on_disk):
    session = Session()
    described = session.load(tiles_on_disk)

    assert described["n_views"] == 2
    assert described["generation"] == 1
    assert si_utils.DEFAULT_TRANSFORM_KEY in described["transform_keys"]

    view = described["views"][0]
    assert view["ndim"] == 2
    assert view["spatial_dims"] == ["y", "x"]
    assert len(view["levels"]) >= 1
    # Metadata only - no image data crosses this boundary.
    assert json.loads(json.dumps(described))


def test_session_register_adds_transform_key(tiles_on_disk):
    session = Session()
    session.load(tiles_on_disk)
    generation_before = session.generation
    views_generation_before = session.views_generation

    result = session.register(
        RegistrationOptions(new_transform_key="registered")
    )

    assert result["transform_key"] == "registered"
    assert "registered" in session.transform_keys()
    assert len(result["params"]) == 2
    # Derived images are retired, because they were computed from the
    # transforms; the views themselves are untouched, so their URLs are not.
    assert session.generation > generation_before
    assert session.views_generation == views_generation_before

    restored = serialization.params_from_json(result["params"])
    assert restored[0].shape[-2:] == (3, 3)


def test_session_registers_only_selected_views_but_sets_key_on_all():
    session = Session()
    session.load(example_data.example_sources("tiles-3d"))
    base_key = si_utils.DEFAULT_TRANSFORM_KEY
    before = [
        msi_utils.get_transform_from_msim(msim, base_key).copy()
        for msim in session.msims
    ]

    result = session.register(
        RegistrationOptions(
            new_transform_key="selected_registered",
            view_indices=[0, 1],
            pairs=[[0, 1]],
            pre_registration_pruning_method=None,
            groupwise_resolution_kwargs={"reference_view": 1},
        )
    )

    assert len(result["params"]) == 2
    assert "selected_registered" in session.transform_keys()
    for index in (2, 3):
        inherited = msi_utils.get_transform_from_msim(
            session.msims[index], "selected_registered"
        )
        xr.testing.assert_allclose(inherited, before[index])


def test_session_stabilizes_a_timelapse():
    """Stabilization is offered as a method, but replaces the whole pipeline."""
    session = Session()
    session.load(example_data.example_sources("tiles-2d-20t-2c")[:2])

    result = session.register(
        RegistrationOptions(
            pairwise_reg_func="stabilization",
            new_transform_key="stabilized",
            reg_res_level=1,
        )
    )

    assert result["transform_key"] == "stabilized"
    assert "stabilized" in session.transform_keys()
    assert len(result["params"]) == 2

    restored = serialization.params_from_json(result["params"])
    # one transform per timepoint, so that the jitter can be taken out of each
    assert restored[0].sizes["t"] == 20


def test_stabilization_needs_only_one_view():
    """Each view is stabilized on its own, so a single one is a valid ask."""
    session = Session()
    session.load(example_data.example_sources("tiles-2d-20t-2c")[:2])

    result = session.register(
        RegistrationOptions(
            pairwise_reg_func="stabilization",
            new_transform_key="stabilized",
            reg_res_level=1,
            view_indices=[0],
        )
    )

    assert len(result["params"]) == 1
    # the view left out keeps its placement under the new key
    for msim in session.msims:
        assert "stabilized" in msi_utils.get_transforms_from_dataset_as_dict(
            msim["scale0"].ds
        )


def test_session_requires_two_selected_registration_views(tiles_on_disk):
    session = Session()
    session.load(tiles_on_disk)

    with pytest.raises(ValueError, match="at least two views"):
        session.register(RegistrationOptions(view_indices=[0]))


def test_session_copies_selected_transform_key():
    session = Session()
    session.load(example_data.example_sources("tiles-3d"))
    source_key = si_utils.DEFAULT_TRANSFORM_KEY
    source_params = [
        msi_utils.get_transform_from_msim(msim, source_key).copy()
        for msim in session.msims
    ]

    result = session.copy_transform(source_key, "manual")

    assert result["source_transform_key"] == source_key
    assert result["transform_key"] == "manual"
    assert "manual" in session.transform_keys()
    for msim, expected in zip(session.msims, source_params):
        xr.testing.assert_equal(
            msi_utils.get_transform_from_msim(msim, "manual"), expected
        )

    with pytest.raises(ValueError, match="already exists"):
        session.copy_transform(source_key, "manual")


def test_session_persists_neuroglancer_placement_edits():
    session = Session()
    session.load(example_data.example_sources("tiles-3d")[:1])
    source_key = si_utils.DEFAULT_TRANSFORM_KEY
    session.copy_transform(source_key, "manual")
    state = session.neuroglancer_state(transform_key="manual")
    transform = json.loads(
        json.dumps(state["layers"][0]["source"]["transform"])
    )
    output_dims = list(transform["outputDimensions"])
    x_row = output_dims.index("x")
    transform["matrix"][x_row][-1] += 4

    before = msi_utils.get_transform_from_msim(
        session.msims[0], "manual"
    ).copy()
    session.update_neuroglancer_transforms(
        "manual", [{"index": 0, "transform": transform}]
    )
    after = msi_utils.get_transform_from_msim(session.msims[0], "manual")

    spacing = si_utils.get_spacing_from_sim(
        msi_utils.get_sim_from_msim(session.msims[0])
    )
    np.testing.assert_allclose(
        after.sel(x_in="x", x_out="1"),
        before.sel(x_in="x", x_out="1") + 4 * spacing["x"],
    )


def test_session_reads_a_neuroglancer_rotation_in_physical_units():
    """A Neuroglancer source transform is not in one set of units.

    Its linear coefficients act on physical coordinates - Neuroglancer
    rescales them by the dimension scales itself - while only its translation
    is in output pixels. Rescaling the linear block here as well turns a
    rotation into a shear, and only in a plane whose axes have different
    spacings: an xy drag looks perfect while an xz one is visibly wrong.
    """
    session = Session()
    session.load(example_data.example_sources("tiles-3d")[:1])
    sim = msi_utils.get_sim_from_msim(session.msims[0])
    spacing = si_utils.get_spacing_from_sim(sim)
    assert spacing["z"] != spacing["y"], "the fixture must be anisotropic"

    session.copy_transform(si_utils.DEFAULT_TRANSFORM_KEY, "manual")
    state = session.neuroglancer_state(transform_key="manual")
    transform = json.loads(
        json.dumps(state["layers"][0]["source"]["transform"])
    )
    output_dims = list(transform["outputDimensions"])
    z_row, y_row = output_dims.index("z"), output_dims.index("y")

    # A physical quarter turn in the zy plane, with no reference to either
    # spacing - which is exactly how Neuroglancer reads it.
    for row in (z_row, y_row):
        for column in (z_row, y_row):
            transform["matrix"][row][column] = 0.0
    transform["matrix"][z_row][y_row] = -1.0
    transform["matrix"][y_row][z_row] = 1.0

    session.update_neuroglancer_transforms(
        "manual", [{"index": 0, "transform": transform}]
    )
    after = msi_utils.get_transform_from_msim(session.msims[0], "manual")
    dims = list(after.coords["x_in"].values)
    linear = np.asarray(after.sel(t=0) if "t" in after.dims else after)[
        : len(dims), : len(dims)
    ]

    # Orthonormal: a rotation preserves lengths and angles, a shear does not.
    np.testing.assert_allclose(
        linear @ linear.T, np.eye(len(dims)), atol=1e-10
    )
    np.testing.assert_allclose(np.linalg.det(linear), 1.0, atol=1e-10)

    # And it is that quarter turn, not merely some rotation.
    expected = np.eye(len(dims))
    z, y = dims.index("z"), dims.index("y")
    expected[z, z] = expected[y, y] = 0.0
    expected[z, y], expected[y, z] = -1.0, 1.0
    np.testing.assert_allclose(linear, expected, atol=1e-10)


# ---------------------------------------------------------------------------
# Manual placement restricted to some channels or timepoints
# ---------------------------------------------------------------------------


def _timelapse_session():
    """A session on the one example with both a time and a channel axis."""
    session = Session()
    session.load(example_data.example_sources("tiles-2d-20t-2c")[:2])
    session.copy_transform(si_utils.DEFAULT_TRANSFORM_KEY, "manual")
    return session


def _nudged(session, shift, index=0):
    """The viewer's own edit of one view: a shift of `shift` output pixels."""
    state = session.neuroglancer_state(transform_key="manual")
    transform = json.loads(
        json.dumps(state["layers"][index]["source"]["transform"])
    )
    x_row = list(transform["outputDimensions"]).index("x")
    transform["matrix"][x_row][-1] += shift
    return [{"index": index, "transform": transform}]


def _channels(session, index=0):
    sim = msi_utils.get_sim_from_msim(session.msims[index])
    return [str(value) for value in sim.coords["c"].values]


def _x_translation(session, transform_key, index=0):
    """The x translation of a view's transform, keeping any c / t axes."""
    affine = msi_utils.get_transform_from_msim(
        session.msims[index], transform_key
    )
    return affine.sel(x_in="x", x_out="1")


def test_the_time_and_channel_example_has_both_axes():
    session = Session()
    session.load(example_data.example_sources("tiles-2d-20t-2c")[:1])

    sim = msi_utils.get_sim_from_msim(session.msims[0])

    assert sim.sizes["t"] == 20
    assert sim.sizes["c"] == 2
    assert session.describe()["views"][0]["t_coords"][:3] == ["0", "1", "2"]
    assert len(session.describe()["views"][0]["c_coords"]) == 2


def test_an_unrestricted_placement_leaves_the_parameters_flat():
    """A transform that is the same everywhere carries no channel axis.

    The axes are what let a placement differ between samples; adding them when
    nothing differs would make every downstream consumer broadcast over an
    axis of identical matrices.
    """
    session = _timelapse_session()

    session.update_neuroglancer_transforms("manual", _nudged(session, 10))

    assert "c" not in _x_translation(session, "manual").dims


def test_a_placement_on_one_channel_gives_the_parameters_a_channel_axis():
    session = _timelapse_session()
    channels = _channels(session)

    before = float(_x_translation(session, "manual"))
    session.update_neuroglancer_transforms(
        "manual", _nudged(session, 10), channels=[channels[1]]
    )
    after = _x_translation(session, "manual")

    assert "c" in after.dims
    # Only the chosen channel moved; the other kept what it had.
    np.testing.assert_allclose(float(after.sel(c=channels[0])), before)
    assert float(after.sel(c=channels[1])) != before

    # Selecting every channel again flattens them back out.
    session.update_neuroglancer_transforms(
        "manual", _nudged(session, 0), channels=channels
    )
    assert "c" not in _x_translation(session, "manual").dims


def test_a_placement_on_a_time_range_gives_the_parameters_a_time_axis():
    session = _timelapse_session()

    before = float(_x_translation(session, "manual"))
    session.update_neuroglancer_transforms(
        "manual", _nudged(session, 10), time_range=[1, 19]
    )
    after = _x_translation(session, "manual")

    # The axis appears because the timepoints now differ, not because the data
    # has one: the transform started out flat.
    assert "t" in after.dims
    assert float(after.isel(t=0)) == before
    assert float(after.isel(t=1)) != before
    assert float(after.isel(t=19)) == float(after.isel(t=1))


def test_a_placement_can_be_restricted_to_channels_and_timepoints_at_once():
    session = _timelapse_session()
    channels = _channels(session)

    session.update_neuroglancer_transforms(
        "manual",
        _nudged(session, 10),
        channels=[channels[0]],
        time_range=[7, 7],
    )
    after = _x_translation(session, "manual")

    assert set(after.dims) == {"c", "t"}
    moved = after.sel(c=channels[0]).isel(t=7)
    for channel in channels:
        for time in range(after.sizes["t"]):
            if channel == channels[0] and time == 7:
                continue
            assert float(after.sel(c=channel).isel(t=time)) != float(moved)


def test_a_drag_rewrites_only_the_view_that_moved(monkeypatch):
    """The viewer hands over every layer's transform, moved or not.

    Attaching one rewrites every scale of an msim, so a drag on a single tile
    must not cost the whole session - and the views that stayed put must not
    pick up a time axis from a placement that was restricted to a range.
    """
    session = _timelapse_session()

    written = []
    attach = msi_utils.set_affine_transform

    def record(msim, *args, **kwargs):
        written.append(msim)
        return attach(msim, *args, **kwargs)

    monkeypatch.setattr(
        session_module.msi_utils, "set_affine_transform", record
    )

    state = session.neuroglancer_state(transform_key="manual")
    updates = [
        {
            "index": index,
            "transform": json.loads(json.dumps(layer["source"]["transform"])),
        }
        for index, layer in enumerate(state["layers"])
    ]
    x_row = list(updates[0]["transform"]["outputDimensions"]).index("x")
    updates[0]["transform"]["matrix"][x_row][-1] += 10
    session.update_neuroglancer_transforms(
        "manual", updates, time_range=[5, 5]
    )

    assert len(written) == 1 and written[0] is session.msims[0], (
        "only the view that moved is written back"
    )

    after = [
        msi_utils.get_transform_from_msim(msim, "manual")
        for msim in session.msims
    ]
    assert "t" in after[0].dims
    assert "t" not in after[1].dims, "an unmoved view gains no time axis"


def test_a_placement_out_of_range_is_reported_rather_than_ignored():
    session = _timelapse_session()

    with pytest.raises(ValueError, match="None of the channels"):
        session.update_neuroglancer_transforms(
            "manual", _nudged(session, 10), channels=["not a channel"]
        )


@pytest.mark.parametrize(
    "channels,time_range",
    [
        (["channel 0"], None),
        (None, [1, 2]),
        (["channel 1"], [0, 1]),
    ],
    ids=["per-channel", "per-timepoint", "both"],
)
def test_registration_and_fusion_run_on_restricted_parameters(
    channels, time_range
):
    """Manual placement is upstream of everything else.

    Restricting it is the only thing in the app that gives the parameters a
    ``c`` or ``t`` axis, and registration and fusion both have to broadcast
    over whichever appeared - otherwise placing one channel by hand quietly
    breaks the rest of the session.
    """
    session = _timelapse_session()
    session.update_neuroglancer_transforms(
        "manual",
        _nudged(session, 12),
        channels=channels,
        time_range=time_range,
    )
    placed = _x_translation(session, "manual")
    assert set(placed.dims) & {"c", "t"}, "the fixture must exercise an axis"

    result = session.register(
        RegistrationOptions(
            transform_key="manual", new_transform_key="registered"
        )
    )
    assert result["transform_key"] == "registered"

    for transform_key in ("manual", "registered"):
        fused = fusion.fuse(
            [msi_utils.get_sim_from_msim(msim) for msim in session.msims],
            transform_key=transform_key,
        )
        data = np.asarray(fused.data)
        assert data.shape[fused.dims.index("t")] == 20
        assert data.shape[fused.dims.index("c")] == 2
        assert np.isfinite(data).all()
        assert data.max() > 0


def test_a_channel_dependent_transform_reaches_the_viewer_per_channel():
    """One Neuroglancer layer carries one transform, and layers are channels.

    A transform that varies over channel therefore cannot be described by the
    layer specification, and is sent alongside for the app to apply once the
    per-channel layers are up.
    """
    session = _timelapse_session()
    channels = _channels(session)

    # Nothing to say while every channel shares a transform.
    assert session.channel_transforms(transform_key="manual") == {}

    session.update_neuroglancer_transforms(
        "manual", _nudged(session, 10), channels=[channels[1]]
    )

    # The state itself still builds, showing the first channel's transform.
    state = session.neuroglancer_state(transform_key="manual", api_base="/api")
    assert len(state["layers"]) == len(session.msims)

    per_view = session.channel_transforms(
        transform_key="manual", api_base="/api"
    )
    assert len(per_view) == 1, "only the view that was moved needs one"

    per_channel = next(iter(per_view.values()))
    assert sorted(per_channel) == ["0", "1"]
    x_of = lambda spec: spec["matrix"][  # noqa: E731
        list(spec["outputDimensions"]).index("x")
    ][-1]
    assert x_of(per_channel["0"]) != x_of(per_channel["1"])


def test_the_viewer_shows_the_transform_of_the_timepoint_being_viewed():
    """A source transform is one matrix, so it has to be one timepoint's."""
    session = _timelapse_session()
    session.update_neuroglancer_transforms(
        "manual", _nudged(session, 10), time_range=[5, 5]
    )

    def x_translation(time_index):
        state = session.neuroglancer_state(
            transform_key="manual", time_index=time_index
        )
        transform = state["layers"][0]["source"]["transform"]
        row = list(transform["outputDimensions"]).index("x")
        return transform["matrix"][row][-1]

    assert x_translation(0) == x_translation(1)
    assert x_translation(5) != x_translation(0)
    # Out of range is clamped rather than raising: the viewer's position can
    # briefly outrun the data while a state is being applied.
    assert x_translation(999) == x_translation(19)


def test_following_the_timepoint_needs_no_new_viewer_state():
    """Moving through time re-aims the layers; it does not rebuild the viewer.

    A source transform is one matrix, so a transform with a time axis shows a
    different one at each timepoint - but that is the only thing that differs.
    Asking for the transforms alone is what lets the app apply them to the
    layers it already has, instead of taking apart every layer, shader and
    contrast range to say the same thing on every step of a scrub.
    """
    session = _timelapse_session()
    session.update_neuroglancer_transforms(
        "manual", _nudged(session, 10), time_range=[5, 5]
    )

    def transforms(time_index):
        return session.view_transforms(
            transform_key="manual", api_base="/api", time_index=time_index
        )

    def x_translation(spec):
        return spec["matrix"][list(spec["outputDimensions"]).index("x")][-1]

    # One entry per view, keyed by the URL its layers read - the app's own
    # handle on a layer, since Neuroglancer is free to rename it.
    assert list(transforms(0)) == [
        layer["source"]["url"]
        for layer in session.neuroglancer_state(
            transform_key="manual", api_base="/api"
        )["layers"]
    ]

    moved, still = (x_translation(next(iter(transforms(t).values()))) for t in (5, 0))
    assert moved != still

    # And they are the transforms the full state carries, not a second opinion.
    for time_index in (0, 5):
        state = session.neuroglancer_state(
            transform_key="manual", api_base="/api", time_index=time_index
        )
        assert transforms(time_index) == {
            layer["source"]["url"]: layer["source"]["transform"]
            for layer in state["layers"]
        }


def test_session_spec_round_trip_reproduces_transforms(tiles_on_disk):
    session = Session()
    session.load(tiles_on_disk)
    session.register(RegistrationOptions(new_transform_key="registered"))

    spec = session.spec()
    payload = json.loads(json.dumps(spec.to_dict()))
    rebuilt = Session.from_spec(SessionSpec.from_dict(payload))

    assert rebuilt.transform_keys() == session.transform_keys()
    for original, copy in zip(session.msims, rebuilt.msims):
        xr.testing.assert_allclose(
            msi_utils.get_transform_from_msim(original, "registered"),
            msi_utils.get_transform_from_msim(copy, "registered"),
        )


# ---------------------------------------------------------------------------
# Elastix through WebAssembly
# ---------------------------------------------------------------------------


def _elastix_pair(ndim, affine, spacing=None, origin=None):
    """A blob phantom and the same phantom moved by ``affine`` (fixed to moving).

    Blobs rather than a smooth gradient: elastix has to have something to lock
    onto along every axis, and a phantom that is nearly invariant along one of
    them registers well in the others while saying nothing about that one.
    """
    from scipy import ndimage
    from skimage import data

    dims = si_utils.SPATIAL_DIMS[-ndim:]
    spacing = spacing or dict.fromkeys(dims, 1.0)
    origin = origin or dict.fromkeys(dims, 0.0)
    scale = np.array([spacing[dim] for dim in dims])
    shift = np.array([origin[dim] for dim in dims])

    fixed = ndimage.gaussian_filter(
        data.binary_blobs(
            length=64, n_dim=ndim, volume_fraction=0.3, rng=1
        ).astype(np.float32),
        1.5,
    )

    # In pixels: the affine acts on physical coordinates, while the phantom is
    # resampled on its own grid.
    matrix = np.diag(1 / scale) @ affine[:ndim, :ndim] @ np.diag(scale)
    offset = (
        affine[:ndim, :ndim] @ shift + affine[:ndim, ndim] - shift
    ) / scale
    pixel_affine = np.eye(ndim + 1)
    pixel_affine[:ndim, :ndim] = matrix
    pixel_affine[:ndim, ndim] = offset

    inverse = np.linalg.inv(pixel_affine)
    moving = ndimage.affine_transform(
        fixed, inverse[:ndim, :ndim], offset=inverse[:ndim, ndim], order=1
    )

    return (
        xr.DataArray(fixed, dims=dims),
        xr.DataArray(moving, dims=dims),
        spacing,
        origin,
    )


@pytest.mark.parametrize(
    "ndim, transform_types, degrees",
    [
        (2, ["translation"], 0.0),
        (2, ["translation", "rigid"], 4.0),
        (2, ["translation", "similarity"], 4.0),
        (3, ["translation", "rigid"], 4.0),
        (3, ["translation", "affine"], 4.0),
    ],
)
def test_elastix_recovers_a_known_transform(ndim, transform_types, degrees):
    pytest.importorskip("itkwasm_elastix")
    from multiview_stitcher.browser.elastix import registration_elastix

    # Anisotropic spacing and a shifted origin, as views out of a microscope
    # have: what elastix is asked for, and reports, is in physical units.
    dims = si_utils.SPATIAL_DIMS[-ndim:]
    spacing = dict(zip(dims, [2.0, 0.5, 0.5][-ndim:]))
    origin = dict(zip(dims, [7.0, -3.0, 11.0][-ndim:]))

    angle = np.deg2rad(degrees)
    affine = np.eye(ndim + 1)
    # A rotation in the yx plane, i.e. the last two spatial axes.
    affine[ndim - 2 : ndim, ndim - 2 : ndim] = [
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle), np.cos(angle)],
    ]
    # Stated in pixels and converted, so that every case displaces the phantom
    # by the same few pixels whatever its spacing - the question here is which
    # convention the result is in, not how far elastix can reach.
    affine[:ndim, ndim] = np.linspace(3.0, -2.0, ndim) * [
        spacing[dim] for dim in dims
    ]

    fixed, moving, spacing, origin = _elastix_pair(
        ndim, affine, spacing=spacing, origin=origin
    )

    result = registration_elastix(
        fixed,
        moving,
        fixed_origin=origin,
        moving_origin=origin,
        fixed_spacing=spacing,
        moving_spacing=spacing,
        initial_affine=np.eye(ndim + 1),
        transform_types=transform_types,
        number_of_resolutions=3,
    )

    np.testing.assert_allclose(
        np.asarray(result["affine_matrix"]), affine, atol=0.25
    )
    assert result["quality"] > 0.5


def test_elastix_starts_from_the_initial_affine():
    """The transform is absolute, so a head start must not move the answer."""
    pytest.importorskip("itkwasm_elastix")
    from multiview_stitcher.browser.elastix import registration_elastix

    ndim = 2
    affine = np.eye(3)
    affine[:2, 2] = [4.0, -3.0]
    fixed, moving, spacing, origin = _elastix_pair(ndim, affine)

    initial = np.eye(3)
    initial[:2, 2] = [3.0, -2.0]

    results = [
        registration_elastix(
            fixed,
            moving,
            fixed_origin=origin,
            moving_origin=origin,
            fixed_spacing=spacing,
            moving_spacing=spacing,
            initial_affine=start,
            transform_types=["translation"],
            number_of_resolutions=3,
        )["affine_matrix"]
        for start in (np.eye(3), initial)
    ]

    for recovered in results:
        np.testing.assert_allclose(np.asarray(recovered), affine, atol=0.25)


def test_a_session_registers_with_elastix(tiles_on_disk):
    """The method is reachable by name, i.e. from the browser UI."""
    pytest.importorskip("itkwasm_elastix")

    session = Session()
    session.load(tiles_on_disk)

    result = session.register(
        RegistrationOptions(
            new_transform_key="elastix",
            pairwise_reg_func="itk_elastix",
            pairwise_reg_func_kwargs={
                "transform_types": ["translation"],
                "number_of_resolutions": 3,
            },
        )
    )

    assert "elastix" in session.transform_keys()
    assert len(result["params"]) == 2


def test_the_browser_pins_the_webassembly_backend():
    """Which elastix the browser runs cannot depend on what else is installed.

    `itk-elastix` is importable in a development environment and never in
    Pyodide, so an automatically chosen backend would leave the browser's path
    untested exactly where it is testable.
    """
    from dask.utils import has_keyword

    from multiview_stitcher.browser.elastix import (
        ITKWasmElastixBackend,
        registration_elastix,
    )

    assert registration_elastix.func is elastix.registration_ITKElastix
    assert registration_elastix.keywords == {"backend": "itkwasm"}
    assert isinstance(elastix.get_backend("itkwasm"), ITKWasmElastixBackend)

    # `register` decides what to hand a pairwise registration function from
    # its signature, so pinning the backend must not hide one.
    for keyword in ("fixed_data", "moving_data", "initial_affine"):
        assert has_keyword(registration_elastix, keyword), keyword


# ---------------------------------------------------------------------------
# Distributed registration
# ---------------------------------------------------------------------------


def _pool_bridge(runtime, max_workers=2):
    """A LocalBridge that runs tasks the way the browser worker pool does."""
    pool = ThreadPoolExecutor(max_workers=max_workers)
    return LocalBridge(
        runner=runtime.run_task,
        map_func=lambda func, items: list(pool.map(func, items)),
    )


def test_distributed_registration_matches_local(tiles_on_disk):
    """Registering through the worker pool gives the same transforms."""
    local_session = Session()
    local_session.load(tiles_on_disk)
    local = local_session.register(
        RegistrationOptions(new_transform_key="registered")
    )

    from multiview_stitcher.browser import executors

    remote_session = Session()
    remote_session.load(tiles_on_disk)
    worker = WorkerRuntime()
    executor = executors.RemotePairwiseExecutor(
        remote_session.spec(), bridge=_pool_bridge(worker)
    )
    remote = remote_session.register(
        RegistrationOptions(new_transform_key="registered"),
        pairwise_executor=executor,
    )

    for local_param, remote_param in zip(local["params"], remote["params"]):
        np.testing.assert_allclose(
            np.asarray(local_param["data"]),
            np.asarray(remote_param["data"]),
            atol=1e-6,
        )


def test_distributed_registration_maps_selected_views_to_full_session():
    """Subset-local graph nodes must address the same full views on workers."""
    from multiview_stitcher.browser import executors

    options = RegistrationOptions(
        new_transform_key="registered",
        view_indices=[1, 3],
        pairs=[[1, 3]],
        pre_registration_pruning_method=None,
        groupwise_resolution_kwargs={"reference_view": 1},
    )

    local_session = Session()
    local_session.load(example_data.example_sources("tiles-3d"))
    local = local_session.register(options)

    remote_session = Session()
    remote_session.load(example_data.example_sources("tiles-3d"))
    remote = remote_session.register(
        options,
        pairwise_executor=executors.RemotePairwiseExecutor(
            remote_session.spec(), bridge=_pool_bridge(WorkerRuntime())
        ),
    )

    assert "registered" in remote_session.transform_keys()
    assert len(remote["params"]) == 2
    for local_param, remote_param in zip(local["params"], remote["params"]):
        np.testing.assert_allclose(
            np.asarray(local_param["data"]),
            np.asarray(remote_param["data"]),
            atol=1e-6,
        )


def test_distributed_registration_reduces_a_singleton_spatial_dimension(
    singleton_z_tiles_on_disk,
):
    """Workers must register the same reduced 2D views as the main worker."""
    from multiview_stitcher.browser import executors

    local_session = Session()
    local_session.load(singleton_z_tiles_on_disk)
    local = local_session.register(
        RegistrationOptions(new_transform_key="registered")
    )

    remote_session = Session()
    remote_session.load(singleton_z_tiles_on_disk)
    remote = remote_session.register(
        RegistrationOptions(new_transform_key="registered"),
        pairwise_executor=executors.RemotePairwiseExecutor(
            remote_session.spec(), bridge=_pool_bridge(WorkerRuntime())
        ),
    )

    for local_param, remote_param in zip(local["params"], remote["params"]):
        assert np.asarray(remote_param["data"]).shape[-2:] == (4, 4)
        np.testing.assert_allclose(
            np.asarray(local_param["data"]),
            np.asarray(remote_param["data"]),
            atol=1e-6,
        )


def test_bridge_reports_task_failures(tiles_on_disk):
    from multiview_stitcher.browser.bridge import TaskError

    def failing_runner(task):
        raise ValueError("boom")

    bridge = LocalBridge(runner=failing_runner)
    with pytest.raises(TaskError, match="boom"):
        bridge.dispatch([{"kind": "register_pairs"}])


def test_pairwise_executor_rejects_unknown_registration_func():
    from multiview_stitcher.browser import executors

    with pytest.raises(ValueError, match="cannot be dispatched"):
        executors.serialize_register_kwargs(
            {"pairwise_reg_func": registration.registration_ANTsPy}
        )


# ---------------------------------------------------------------------------
# Distributed registration over time
# ---------------------------------------------------------------------------


def _timelapse_sources(n_views=2):
    return example_data.example_sources("tiles-2d-20t-2c")[:n_views]


def test_a_timelapse_is_dispatched_one_timepoint_at_a_time():
    """One task is one call of the pairwise registration function.

    A task per pair would be a single unit of work spanning every timepoint:
    minutes of it for a real acquisition, with the progress bar showing
    nothing and the page holding one request open for the whole of it.
    """
    from multiview_stitcher.browser import executors

    dispatched = []

    class RecordingBridge(LocalBridge):
        def call(self, endpoint, payload):
            dispatched.extend(payload["tasks"])
            return super().call(endpoint, payload)

    session = Session()
    session.load(_timelapse_sources())

    session.register(
        RegistrationOptions(new_transform_key="registered"),
        pairwise_executor=executors.RemotePairwiseExecutor(
            session.spec(),
            bridge=RecordingBridge(runner=WorkerRuntime().run_task),
        ),
    )

    assert dispatched
    assert all(len(task["time_indices"]) == 1 for task in dispatched)
    assert sorted(
        {task["time_indices"][0] for task in dispatched}
    ) == list(range(20))
    # Every pair, at every timepoint, and nothing twice.
    pairs = {tuple(task["edges"][0]) for task in dispatched}
    assert len(dispatched) == len(pairs) * 20


def test_registration_over_time_counts_timepoints_in_its_progress():
    from multiview_stitcher.browser import executors

    reported = []

    class ReportingBridge(LocalBridge):
        def call(self, endpoint, payload):
            if payload.get("progress"):
                reported.append(payload["progress"])
            return super().call(endpoint, payload)

    session = Session()
    session.load(_timelapse_sources())
    session.register(
        RegistrationOptions(),
        pairwise_executor=executors.RemotePairwiseExecutor(
            session.spec(),
            bridge=ReportingBridge(runner=WorkerRuntime().run_task),
        ),
    )

    assert reported
    progress = reported[0]
    assert progress["label"] == "registering"
    assert progress["unit"] == "registration"
    # One pair over twenty timepoints, and the bar says which is which.
    assert progress["total"] == 20
    assert progress["detail"] == "1 pairs × 20 timepoints"


def test_a_timepoint_is_registered_under_its_own_starting_transform():
    """A per-timepoint task must select the transform of that timepoint too.

    Manual placement can leave the starting coordinate system varying over
    time, and the worker rebuilds it from the session spec. Selecting the
    timepoint's image while registering it under some other timepoint's
    transform would come out as a plausible, wrong shift.
    """
    from multiview_stitcher.browser import executors

    session = _timelapse_session()
    # A placement on the later half only, which is what makes the starting
    # transform differ between timepoints.
    session.update_neuroglancer_transforms(
        "manual", _nudged(session, 12), time_range=[10, 19]
    )
    assert "t" in _x_translation(session, "manual").dims

    expected = session.register(
        RegistrationOptions(
            transform_key="manual", new_transform_key="local"
        )
    )
    actual = session.register(
        RegistrationOptions(
            transform_key="manual", new_transform_key="remote"
        ),
        pairwise_executor=executors.RemotePairwiseExecutor(
            session.spec(), bridge=_pool_bridge(WorkerRuntime(), max_workers=3)
        ),
    )

    for local_param, remote_param in zip(
        expected["params"], actual["params"]
    ):
        np.testing.assert_allclose(
            np.asarray(local_param["data"]),
            np.asarray(remote_param["data"]),
            atol=1e-6,
        )


def test_distributed_registration_over_time_matches_local():
    """Splitting a timelapse across workers must not change the result.

    The timepoints of one pair are registered separately and joined back into
    the array over time that `register` resolves from - a boundary where an
    ordering or coordinate mistake would go unnoticed until the transforms
    came out attached to the wrong timepoints.
    """
    from multiview_stitcher.browser import executors

    sources = _timelapse_sources()

    local = Session()
    local.load(sources)
    expected = local.register(RegistrationOptions(new_transform_key="reg"))

    remote = Session()
    remote.load(sources)
    actual = remote.register(
        RegistrationOptions(new_transform_key="reg"),
        pairwise_executor=executors.RemotePairwiseExecutor(
            remote.spec(),
            bridge=_pool_bridge(WorkerRuntime(), max_workers=3),
        ),
    )

    for local_param, remote_param in zip(
        expected["params"], actual["params"]
    ):
        assert local_param["dims"] == remote_param["dims"]
        assert "t" in local_param["dims"]
        assert local_param["coords"]["t"] == remote_param["coords"]["t"]
        np.testing.assert_allclose(
            np.asarray(local_param["data"]),
            np.asarray(remote_param["data"]),
            atol=1e-6,
        )


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------


def test_fuse_preview_serves_chunks(tiles_on_disk):
    session = Session()
    session.load(tiles_on_disk)
    session.register(RegistrationOptions(new_transform_key="registered"))

    preview = session.fuse_preview(
        FusionOptions(transform_key="registered")
    )
    route = preview["route"]

    kind, payload = session.serve(route, ".zattrs")
    assert kind == "json"
    multiscales = payload["multiscales"][0]
    assert [axis["name"] for axis in multiscales["axes"]] == preview[
        "metadata"
    ]["dims"]

    kind, zarray = session.serve(route, "0/.zarray")
    assert kind == "json"

    chunk_key = "/".join("0" for _ in zarray["chunks"])
    kind, chunk = session.serve(route, f"0/{chunk_key}")
    assert kind == "bytes"
    assert len(chunk) == int(np.prod(zarray["chunks"])) * np.dtype(
        zarray["dtype"]
    ).itemsize


def test_preview_is_lazy(tiles_on_disk):
    """Registering a preview must not compute any pixels."""
    session = Session()
    session.load(tiles_on_disk)
    preview = session.fuse_preview(FusionOptions())

    virtual_zarr = session._virtual_zarrs[preview["route"]]
    assert hasattr(virtual_zarr.sims[0].data, "compute")


def test_fuse_to_ome_zarr_writes_every_level(tiles_on_disk, tmp_path):
    session = Session()
    session.load(tiles_on_disk)
    session.register(RegistrationOptions(new_transform_key="registered"))

    output_url = str(tmp_path / "fused.ome.zarr")
    options = FusionOptions(
        transform_key="registered", output_zarr_url=output_url
    )

    plan = session.fusion_plan(options)
    assert len(plan["levels"]) > 1, "a pyramid is what makes this worth testing"

    for level in plan["levels"]:
        session.fuse_blocks(
            plan["options"], level["level"], level["block_ids"]
        )
    session.finalize_fusion(plan["options"])

    fused = ngff_utils.read_msim_from_ome_zarr(output_url)
    scale_keys = msi_utils.get_sorted_scale_keys(fused)
    assert len(scale_keys) == len(plan["levels"])

    # Every level must hold data, not just the first.
    for scale_key in scale_keys:
        level_sim = msi_utils.get_sim_from_msim(fused, scale=scale_key)
        assert float(np.asarray(level_sim.data).max()) > 0


def test_parallel_block_writes_match_sequential(tiles_on_disk, tmp_path):
    """Concurrent workers writing one output directory agree with one worker.

    Each block is a distinct chunk file, which is what makes this safe; if
    that ever stopped holding, the two outputs would differ.
    """
    reference_url = str(tmp_path / "sequential.ome.zarr")
    parallel_url = str(tmp_path / "parallel.ome.zarr")

    def build(output_url, n_workers):
        session = Session()
        session.load(tiles_on_disk)
        options = FusionOptions(output_zarr_url=output_url)
        plan = session.fusion_plan(options)

        if n_workers == 1:
            for level in plan["levels"]:
                session.fuse_blocks(
                    plan["options"], level["level"], level["block_ids"]
                )
        else:
            from multiview_stitcher.browser import executors

            worker = WorkerRuntime()
            executor = executors.RemoteFusionExecutor(
                session.spec(),
                bridge=_pool_bridge(worker, max_workers=n_workers),
            )
            written = executor(plan["options"], plan["levels"])
            assert written == plan["n_blocks"]

        session.finalize_fusion(plan["options"])
        return plan

    plan = build(reference_url, 1)
    build(parallel_url, 4)

    reference = ngff_utils.read_msim_from_ome_zarr(reference_url)
    parallel = ngff_utils.read_msim_from_ome_zarr(parallel_url)

    assert msi_utils.get_sorted_scale_keys(
        reference
    ) == msi_utils.get_sorted_scale_keys(parallel)

    for scale_key in msi_utils.get_sorted_scale_keys(reference):
        np.testing.assert_array_equal(
            np.asarray(
                msi_utils.get_sim_from_msim(reference, scale=scale_key).data
            ),
            np.asarray(
                msi_utils.get_sim_from_msim(parallel, scale=scale_key).data
            ),
        )

    assert plan["n_blocks"] > 1


# ---------------------------------------------------------------------------
# Cache invalidation
# ---------------------------------------------------------------------------


def test_registration_retires_previous_preview_routes(tiles_on_disk):
    session = Session()
    session.load(tiles_on_disk)
    preview = session.fuse_preview(FusionOptions())
    stale_route = preview["route"]

    assert session.serve(stale_route, ".zattrs")[0] == "json"

    session.register(RegistrationOptions(new_transform_key="registered"))

    # The old URL must not answer with data computed before registration -
    # and must say why, so an empty layer is never silent.
    kind, reason = session.serve(stale_route, ".zattrs")
    assert kind == "missing"
    assert "retired generation" in reason

    fresh = session.fuse_preview(FusionOptions(transform_key="registered"))
    assert fresh["route"] != stale_route
    assert session.serve(fresh["route"], ".zattrs")[0] == "json"


def test_worker_rebuilds_preview_for_current_generation(tiles_on_disk):
    """A compute worker serves preview chunks without being told to fuse.

    This is what makes the lazily fused preview render in parallel: the viewer
    asks any worker for a chunk, and the worker reconstructs the same fused
    image from the session spec alone.
    """
    session = Session()
    session.load(tiles_on_disk)
    preview = session.fuse_preview(FusionOptions())

    worker = WorkerRuntime()
    spec = json.loads(json.dumps(session.spec().to_dict()))
    assert spec["preview"] is not None

    # No fuse_preview() call here - the worker only ever sees the spec.
    response = worker.run_task(
        {"kind": "serve", "session": spec, "route": preview["route"], "key": "0/.zarray"}
    )
    assert response["kind"] == "json"
    assert response["payload"] == session.serve(preview["route"], "0/.zarray")[1]

    zarray = response["payload"]
    chunk_key = "/".join("0" for _ in zarray["chunks"])
    response = worker.run_task(
        {
            "kind": "serve",
            "session": spec,
            "route": preview["route"],
            "key": f"0/{chunk_key}",
        }
    )
    assert response["kind"] == "bytes"
    assert response["payload"] == session.serve(
        preview["route"], f"0/{chunk_key}"
    )[1]


def test_worker_does_not_serve_a_retired_route(tiles_on_disk):
    """A spec from before a registration must not answer its old URLs."""
    session = Session()
    session.load(tiles_on_disk)
    preview = session.fuse_preview(FusionOptions())
    stale_spec = json.loads(json.dumps(session.spec().to_dict()))

    session.register(RegistrationOptions(new_transform_key="registered"))
    fresh_spec = json.loads(json.dumps(session.spec().to_dict()))

    worker = WorkerRuntime()
    assert (
        worker.run_task(
            {
                "kind": "serve",
                "session": fresh_spec,
                "route": preview["route"],
                "key": ".zattrs",
            }
        )["kind"]
        == "missing"
    )
    # The stale spec still describes the generation the route belongs to, so it
    # answers - which is why the page always dispatches the current spec.
    assert stale_spec["generation"] < fresh_spec["generation"]
    # The views were not touched, so their URLs survive the registration.
    assert stale_spec["views_generation"] == fresh_spec["views_generation"]


def test_worker_session_cache_is_bounded(tiles_on_disk):
    worker = WorkerRuntime()
    worker.cache_size = 2

    base = Session()
    base.load(tiles_on_disk)
    spec = base.spec()

    for generation in range(4):
        payload = spec.to_dict()
        payload["generation"] = generation
        worker.session_for(payload)

    assert len(worker._session_cache) <= 2


# ---------------------------------------------------------------------------
# Worker RPC surface
# ---------------------------------------------------------------------------


def test_worker_json_command_round_trip(tiles_on_disk):
    from multiview_stitcher.browser import worker as worker_module

    worker_module._runtime = WorkerRuntime()

    response = json.loads(
        worker_module.handle_json(
            "load", json.dumps({"sources": tiles_on_disk})
        )
    )
    assert response["ok"] is True
    assert response["result"]["n_views"] == 2

    response = json.loads(
        worker_module.handle_json(
            "register",
            json.dumps({"options": {}, "distribute": False}),
        )
    )
    assert response["ok"] is True
    assert response["result"]["transform_key"] == "registered"

    worker_module._runtime = None


def test_worker_json_reports_errors():
    from multiview_stitcher.browser import worker as worker_module

    worker_module._runtime = WorkerRuntime()
    response = json.loads(worker_module.handle_json("describe", "{}"))
    assert response["ok"] is False
    assert "No dataset" in response["error"]
    worker_module._runtime = None


def test_serve_route_returns_http_shaped_response(tiles_on_disk):
    from multiview_stitcher.browser import worker as worker_module

    worker_module._runtime = WorkerRuntime()
    worker_module.handle_json("load", json.dumps({"sources": tiles_on_disk}))
    preview = json.loads(
        worker_module.handle_json("fuse_preview", json.dumps({"options": {}}))
    )["result"]

    status, content_type, body = worker_module.serve_route(
        preview["route"], ".zattrs"
    )
    assert status == 200
    assert content_type == "application/json"
    assert json.loads(body.decode())["multiscales"]

    status, _, body = worker_module.serve_route(
        preview["route"], "does/not/exist"
    )
    assert status == 404
    assert b"is not a key" in body

    worker_module._runtime = None


# ---------------------------------------------------------------------------
# Viewer state
# ---------------------------------------------------------------------------


def test_neuroglancer_state_uses_selected_transform_key(tiles_on_disk):
    session = Session()
    session.load(tiles_on_disk)
    # Pretend the tiles arrived through the service worker, which is how the
    # browser addresses a folder the user granted access to.
    for index, source in enumerate(session.sources):
        source.url = f"/app/__mvs__/fs/m1/tile_{index}.ome.zarr"

    session.register(RegistrationOptions(new_transform_key="registered"))

    state = session.neuroglancer_state(
        transform_key="registered", api_base="/app/__mvs__"
    )

    assert len(state["layers"]) == 2
    for layer, source in zip(state["layers"], session.sources):
        # Served natively: the viewer reads the OME-Zarr bytes directly.
        assert layer["source"]["url"] == f"zarr://{source.url}"
        assert "matrix" in layer["source"]["transform"]
    assert json.loads(json.dumps(state))


def test_neuroglancer_state_strips_axes_absent_from_native_source(
    tiles_on_disk,
):
    session = Session()
    session.load(tiles_on_disk[:1])
    sim = msi_utils.get_sim_from_msim(session.msims[0])
    assert tuple(sim.dims) == ("t", "c", "y", "x")

    # Model an OME-Zarr whose array omits the singleton time axis. The
    # in-memory spatial image still has t, while a native viewer URL does not.
    session.msims[0]["scale0/image"].attrs[
        ngff_utils.NGFF_SOURCE_DIMS_ATTR
    ] = ["c", "y", "x"]
    session.sources[0].url = "/app/__mvs__/fs/m1/tile_0.ome.zarr"

    native = session.neuroglancer_state(
        transform_key=si_utils.DEFAULT_TRANSFORM_KEY,
        api_base="/app/__mvs__",
    )["layers"][0]
    native_transform = native["source"]["transform"]
    assert list(native_transform["outputDimensions"]) == ["c'", "y", "x"]
    assert np.asarray(native_transform["matrix"]).shape == (3, 4)

    # A virtual view is generated from the expanded sim and therefore keeps
    # all four in-memory dimensions in both its metadata and transform.
    virtual = session.neuroglancer_state(
        transform_key=si_utils.DEFAULT_TRANSFORM_KEY,
        api_base="/app/__mvs__",
        serve_views="virtual",
    )["layers"][0]
    virtual_transform = virtual["source"]["transform"]
    assert list(virtual_transform["outputDimensions"]) == [
        "t",
        "c'",
        "y",
        "x",
    ]
    assert np.asarray(virtual_transform["matrix"]).shape == (4, 5)


def test_neuroglancer_state_includes_preview_layer(tiles_on_disk):
    session = Session()
    session.load(tiles_on_disk)
    preview = session.fuse_preview(FusionOptions())

    state = session.neuroglancer_state(
        transform_key=si_utils.DEFAULT_TRANSFORM_KEY,
        preview_route=preview["route"],
    )

    names = [layer["name"] for layer in state["layers"]]
    assert "fused" in names
    assert preview["route"] in state["layers"][-1]["source"]["url"]


def test_preview_layer_takes_the_name_the_page_gives_it(tiles_on_disk):
    session = Session()
    session.load(tiles_on_disk)
    preview = session.fuse_preview(FusionOptions())

    state = session.neuroglancer_state(
        transform_key=si_utils.DEFAULT_TRANSFORM_KEY,
        preview_route=preview["route"],
        preview_name="run 2.ome.zarr",
    )

    names = [layer["name"] for layer in state["layers"]]
    assert "run 2.ome.zarr" in names
    assert "fused" not in names
    assert state["layers"][-1]["name"] == "run 2.ome.zarr"


def test_multichannel_preview_exposes_every_channel_and_inherits_display():
    session = Session()
    session.load(example_data.example_sources("tiles-2d-2c")[:1])
    omero = {
        "channels": [
            {
                "label": "channel0",
                "color": "00FF00",
                "window": {"min": 0, "max": 100, "start": 4, "end": 80},
            },
            {
                "label": "channel1",
                "color": "FF00FF",
                "window": {"min": 0, "max": 200, "start": 8, "end": 160},
            },
        ]
    }
    session.msims[0].attrs["omero"] = omero

    preview = session.fuse_preview(FusionOptions())
    kind, zattrs = session.serve(preview["route"], ".zattrs")
    state = session.neuroglancer_state(preview_route=preview["route"])
    fused_layers = [
        layer for layer in state["layers"] if layer["name"].startswith("fused")
    ]

    assert kind == "json"
    assert zattrs["omero"] == omero
    assert preview["metadata"]["levels"][0]["shape"]["c"] == 2
    assert len(fused_layers) == 1
    assert fused_layers[0]["localDimensions"] == {"c'": [1, ""]}
    assert fused_layers[0]["localPosition"] == [0]
    # Splitting one layer per channel, and colouring each from the omero
    # metadata above, is something Neuroglancer only does for a layer whose
    # type it works out itself. Naming the type here - "image" - is what made
    # the fused preview render as a single grey channel.
    assert "type" not in fused_layers[0]
    assert all("type" not in layer for layer in state["layers"])


def test_positional_colors_match_loaded_views():
    session = Session()
    session.load(example_data.example_sources("tiles-3d"))

    result = session.positional_colors()

    assert len(result["colors"]) == len(session.msims)
    assert len(set(result["colors"])) > 1
    assert set(result["colors"]) <= set(session_module.POSITIONAL_COLOR_PALETTE)


def test_neuroglancer_state_hides_side_panels_and_uses_dimension_layout():
    session = Session()
    session.load(example_data.example_sources("tiles-3d"))

    state = session.neuroglancer_state()

    assert state["layout"] == "4panel"
    assert state["layerListPanel"] == {"visible": False}
    assert state["selectedLayer"] == {"visible": False}


@pytest.mark.parametrize(
    ("shape", "expected_layout"),
    [
        ((1, 8, 9), "xy"),
        ((7, 1, 9), "xz"),
        ((7, 8, 1), "yz"),
    ],
)
def test_singleton_spatial_dimension_uses_its_2d_cross_section_layout(
    shape, expected_layout
):
    session = Session()
    session.sources = [SourceSpec(url="singleton.ome.zarr")]
    sim = si_utils.get_sim_from_array(
        np.zeros((3, 1) + shape),
        dims=["t", "c", "z", "y", "x"],
        scale={"z": 1.0, "y": 1.0, "x": 1.0},
        translation={"z": 0.0, "y": 0.0, "x": 0.0},
        c_coords=["channel 0"],
        t_coords=[0, 1, 2],
    )
    session.msims = [msi_utils.get_msim_from_sim(sim, scale_factors=[])]

    state = session.neuroglancer_state(serve_views="virtual")

    assert state["layout"] == expected_layout


def test_stored_singleton_z_with_a_channel_axis_uses_xy_layout(
    singleton_z_tiles_on_disk,
):
    session = Session()
    session.load(singleton_z_tiles_on_disk)
    sim = msi_utils.get_sim_from_msim(session.msims[0])

    assert sim.sizes["c"] == 1
    assert sim.sizes["z"] == 1
    assert session.neuroglancer_state()["layout"] == "xy"


def test_neuroglancer_state_can_show_every_channel():
    session = Session()
    session.load(example_data.example_sources("tiles-3d")[:1])
    sim = msi_utils.get_sim_from_msim(session.msims[0])
    channel = sim.isel(c=0, drop=True)
    multichannel = xr.concat(
        [channel, channel],
        dim=xr.IndexVariable("c", ["green", "magenta"]),
    )
    session.msims[0] = msi_utils.get_msim_from_sim(
        multichannel, scale_factors=[]
    )

    state = session.neuroglancer_state(show_all_channels=True)

    assert len(state["layers"]) == 2
    assert {layer["localPosition"][0] for layer in state["layers"]} == {0, 1}
    assert any("green" in layer["name"] for layer in state["layers"])
    assert any("magenta" in layer["name"] for layer in state["layers"])


def test_preview_layer_is_hidden_under_another_transform_key(tiles_on_disk):
    """A fused image only means anything in the space it was fused in.

    Shown under a different transform key it would sit where the views are
    not, so it stays loaded - switching back must not refuse it - but hidden.
    """
    session = Session()
    session.load(tiles_on_disk)
    session.register(RegistrationOptions(new_transform_key="registered"))

    preview = session.fuse_preview(FusionOptions(transform_key="registered"))

    def preview_layer(transform_key):
        state = session.neuroglancer_state(
            transform_key=transform_key, preview_route=preview["route"]
        )
        return next(
            layer for layer in state["layers"] if layer["name"] == "fused"
        )

    assert preview_layer("registered")["visible"] is True
    assert preview_layer(si_utils.DEFAULT_TRANSFORM_KEY)["visible"] is False

    # The views themselves exist under every key, so they stay visible.
    state = session.neuroglancer_state(
        transform_key=si_utils.DEFAULT_TRANSFORM_KEY,
        preview_route=preview["route"],
    )
    views = [layer for layer in state["layers"] if layer["name"] != "fused"]
    assert views and all(
        layer.get("visible", True) for layer in views
    )


# ---------------------------------------------------------------------------
# Specs
# ---------------------------------------------------------------------------


def test_registration_options_reject_unknown_methods():
    with pytest.raises(ValueError, match="pairwise registration function"):
        RegistrationOptions(pairwise_reg_func="does_not_exist")
    with pytest.raises(ValueError, match="groupwise resolution method"):
        RegistrationOptions(groupwise_resolution_method="nope")
    with pytest.raises(ValueError, match="pruning method"):
        RegistrationOptions(pre_registration_pruning_method="nope")


def test_registration_options_forward_pair_and_groupwise_controls():
    options = RegistrationOptions(
        reg_res_level=2,
        pre_registration_pruning_method="keep_axis_aligned",
        pre_reg_pruning_method_kwargs={"max_angle": 3},
        pairs=[[0, 1], [1, 2]],
        view_indices=[0, 1, 2],
        groupwise_resolution_kwargs={
            "transform": "rigid",
            "reference_view": 1,
        },
    )

    kwargs = options.register_kwargs()
    assert kwargs["reg_res_level"] == 2
    assert kwargs["pre_registration_pruning_method"] == "keep_axis_aligned"
    assert kwargs["pre_reg_pruning_method_kwargs"] == {"max_angle": 3}
    assert kwargs["pairs"] == [[0, 1], [1, 2]]
    assert "view_indices" not in kwargs
    assert options.to_dict()["view_indices"] == [0, 1, 2]
    assert kwargs["groupwise_resolution_kwargs"] == {
        "transform": "rigid",
        "reference_view": 1,
    }


def test_fusion_options_forward_interface_controls():
    options = FusionOptions(
        fusion_func="max",
        output_chunksize={"y": 64, "x": 64},
        output_spacing={"y": 2.0, "x": 2.0},
        blending_widths={"y": 8.0, "x": 8.0},
    )

    kwargs = options.fuse_kwargs()
    assert kwargs["output_chunksize"] == {"y": 64, "x": 64}
    assert kwargs["output_spacing"] == {"y": 2.0, "x": 2.0}
    assert kwargs["blending_widths"] == {"y": 8.0, "x": 8.0}


def test_source_spec_name_falls_back_to_url():
    assert SourceSpec(url="/data/tile_3.ome.zarr/").resolved_name() == (
        "tile_3.ome.zarr"
    )
    assert SourceSpec(url="/data/x.zarr", name="Tile A").resolved_name() == (
        "Tile A"
    )


# ---------------------------------------------------------------------------
# Routes shared with the service worker
# ---------------------------------------------------------------------------


def test_route_format_matches_service_worker_fixtures():
    """The checked-in JS fixtures must still describe what Python emits.

    `tests/browser/routes.test.mjs` asserts the service worker parses these
    exact strings; regenerate them with `tests/browser/dump_route_fixtures.py`
    when the route format changes.
    """
    from pathlib import Path

    from multiview_stitcher.browser.session import PREVIEW_NAME

    fixtures_path = (
        Path(__file__).resolve().parents[3]
        / "tests"
        / "browser"
        / "fixtures.json"
    )
    if not fixtures_path.is_file():
        pytest.skip("browser route fixtures are not part of this install")

    fixtures = json.loads(fixtures_path.read_text())

    session = Session(session_id="a1b2c3d4e5f6")
    session.generation = 7
    assert session._route(PREVIEW_NAME) == fixtures["route"]

    for request in fixtures["zarr_requests"]:
        assert request["path"] == f"{request['route']}/{request['key']}"

    # A retired generation must produce a different route, which is what makes
    # stale viewer URLs resolvable to "not found" rather than to old data.
    session.generation = 3
    assert session._route(PREVIEW_NAME) == fixtures["stale_request"]["route"]
    assert session._route(PREVIEW_NAME) != fixtures["route"]


# ---------------------------------------------------------------------------
# Mosaic CZI inputs
# ---------------------------------------------------------------------------


@pytest.fixture
def czi_path():
    """The mosaic CZI that ships with the package: two uncompressed tiles."""
    pytest.importorskip("czifile")
    return str(sample_data.get_mosaic_sample_data_path())


def test_czi_url_round_trip():
    url = browser_czi.czi_url("/czi/m1/a b.czi", 3, scene_index=2)

    assert browser_czi.is_czi_url(url)
    assert browser_czi.parse_czi_url(url) == ("/czi/m1/a b.czi", 2, 3)


def test_czi_url_defaults_to_the_first_scene_and_image():
    assert browser_czi.parse_czi_url("mvs-czi:/czi/m1/x.czi") == (
        "/czi/m1/x.czi",
        0,
        0,
    )


def test_non_czi_urls_are_rejected():
    assert not browser_czi.is_czi_url("/browser/__mvs__/fs/m1/tile.ome.zarr")
    with pytest.raises(ValueError, match="not a CZI image URL"):
        browser_czi.parse_czi_url("mvs-example:tiles-3d/0")


def test_czi_sources_describe_every_tile(czi_path):
    sources = browser_czi.czi_sources(czi_path, name="mosaic")

    assert len(sources) == 2
    assert [source["name"] for source in sources] == [
        "mosaic tile 0",
        "mosaic tile 1",
    ]
    assert [
        browser_czi.parse_czi_url(source["url"])[2] for source in sources
    ] == [0, 1]


def test_czi_tile_matches_the_reader_it_wraps(czi_path):
    """The browser must open exactly what `io` opens - the same function."""
    from multiview_stitcher import io as mvs_io

    expected = mvs_io.read_mosaic_into_sims_czifile(czi_path)

    for index, source in enumerate(browser_czi.czi_sources(czi_path)):
        opened = msi_utils.get_sim_from_msim(
            browser_dataset.open_msim(source["url"])
        )
        np.testing.assert_array_equal(
            np.asarray(opened.data), np.asarray(expected[index].data)
        )
        assert si_utils.get_origin_from_sim(
            opened
        ) == si_utils.get_origin_from_sim(expected[index])
        assert si_utils.get_spacing_from_sim(
            opened
        ) == si_utils.get_spacing_from_sim(expected[index])


def test_czi_images_are_read_lazily(czi_path):
    """Enumerating tiles must not decode any subblock."""
    msim = browser_czi.build_msim(browser_czi.czi_sources(czi_path)[0]["url"])
    data = msi_utils.get_sim_from_msim(msim).data

    assert hasattr(data, "compute")
    assert not isinstance(data, np.ndarray)


def test_czi_tiles_keep_their_mosaic_positions(czi_path):
    """The tile offsets are the whole point of reading the mosaic metadata."""
    origins = [
        si_utils.get_origin_from_sim(
            msi_utils.get_sim_from_msim(
                browser_dataset.open_msim(source["url"])
            )
        )
        for source in browser_czi.czi_sources(czi_path)
    ]

    assert origins[0]["x"] != origins[1]["x"]


def test_session_loads_a_czi_as_virtual_views(czi_path):
    session = Session()
    described = session.load(browser_czi.czi_sources(czi_path))

    assert described["n_views"] == 2
    # A CZI is not an OME-Zarr the viewer could read by itself, so Python has
    # to serve it - getting this wrong shows up as a permanently blank layer.
    assert {view["served"] for view in described["views"]} == {"virtual"}
    assert json.loads(json.dumps(described))["n_views"] == 2


def test_czi_session_serves_view_chunks(czi_path):
    session = Session()
    session.load(browser_czi.czi_sources(czi_path))

    route = session.view_route(0)
    kind, zarray = session.serve(route, "0/.zarray")
    assert kind == "json"

    chunk_key = "/".join("0" for _ in zarray["chunks"])
    kind, chunk = session.serve(route, f"0/{chunk_key}")

    assert kind == "bytes"
    assert len(chunk) == int(np.prod(zarray["chunks"])) * np.dtype(
        zarray["dtype"]
    ).itemsize
    assert np.frombuffer(chunk, dtype=np.dtype(zarray["dtype"])).max() > 0


def test_czi_session_rebuilds_from_its_spec(czi_path):
    """A compute worker gets URLs only, and must open the file for itself."""
    session = Session()
    session.load(browser_czi.czi_sources(czi_path))

    spec = json.loads(json.dumps(session.spec().to_dict()))
    browser_czi.forget_files()  # the worker shares no cache with the session
    rebuilt = Session.from_spec(spec)

    assert len(rebuilt.msims) == len(session.msims)
    np.testing.assert_array_equal(
        np.asarray(msi_utils.get_sim_from_msim(rebuilt.msims[1]).data),
        np.asarray(msi_utils.get_sim_from_msim(session.msims[1]).data),
    )


def test_czi_session_registers(czi_path):
    session = Session()
    session.load(browser_czi.czi_sources(czi_path))

    result = session.register(
        RegistrationOptions(new_transform_key="registered")
    )

    assert "registered" in session.transform_keys()
    assert np.all(np.isfinite(np.asarray(result["params"][1]["data"])))


def test_worker_loads_a_czi_by_path(czi_path):
    """`load_czi` exists so the page never has to know the tile count."""
    runtime = WorkerRuntime()
    described = runtime.handle(
        "load_czi", {"path": czi_path, "name": "mosaic.czi"}
    )

    assert described["n_views"] == 2
    assert [view["name"] for view in described["views"]] == [
        "mosaic.czi tile 0",
        "mosaic.czi tile 1",
    ]


def test_the_shipped_mosaic_has_one_scene(czi_path):
    from multiview_stitcher import czi_utils

    assert czi_utils.get_czi_scenes(czi_path) == [
        {"index": 0, "name": "TR1", "n_tiles": 2}
    ]
    assert browser_czi.czi_scenes(czi_path) == {
        "multiview": False,
        "scenes": [{"index": 0, "name": "TR1", "n_images": 2}],
    }


class _Entry:
    def __init__(self, dimension, start):
        self.dimension = dimension
        self.start = start


class _Subblock:
    def __init__(self, **pos):
        self.dimension_entries = [_Entry(k, v) for k, v in pos.items()]


class _SceneCzi:
    """Just enough of a `czifile.CziFile` for `get_czi_scenes`."""

    def __init__(self, tiles_per_scene, names):
        self.filtered_subblock_directory = [
            _Subblock(S=scene, M=tile, C=channel, Y=0, X=0)
            for scene, n_tiles in enumerate(tiles_per_scene)
            for tile in range(n_tiles)
            for channel in range(2)
        ]
        scenes = "".join(
            f'<Scene Index="{index}"'
            + (f' Name="{name}"' if name else "")
            + "/>"
            for index, name in enumerate(names)
        )
        self._metadata = (
            "<ImageDocument><Metadata><Information><Image><Dimensions><S>"
            f"<Scenes>{scenes}</Scenes>"
            "</S></Dimensions></Image></Information></Metadata></ImageDocument>"
        )

    def metadata(self):
        return self._metadata


def test_czi_scenes_are_listed_with_names_and_tile_counts(monkeypatch):
    from multiview_stitcher import czi_utils

    pytest.importorskip("czifile")
    fake = _SceneCzi([4, 9], ["TR3", None])
    monkeypatch.setattr(czi_utils, "open_czi", lambda filepath: fake)

    assert czi_utils.get_czi_scenes("slide.czi") == [
        {"index": 0, "name": "TR3", "n_tiles": 4},
        {"index": 1, "name": None, "n_tiles": 9},
    ]


def test_mosaic_tiles_are_placed_by_their_own_scene(monkeypatch):
    """Tile positions must come from the scene being read, not scene 0.

    They used to: every scene's tiles were placed where scene 0's are.
    """
    from multiview_stitcher import czi_utils
    from multiview_stitcher import io as mvs_io

    asked = []

    def read_czi_into_xims(filename, scene_index=0):
        return [
            xr.DataArray(
                np.zeros((1, 4, 4), dtype=np.uint16),
                dims=["C", "Y", "X"],
                coords={"C": ["c0"], "Y": np.arange(4.0), "X": np.arange(4.0)},
            )
        ]

    def get_czi_mosaic_intervals(filepath, scene_index=0):
        asked.append(scene_index)
        return {0: {"Y": [100.0 * scene_index, 0], "X": [0.0, 0]}}

    monkeypatch.setattr(czi_utils, "read_czi_into_xims", read_czi_into_xims)
    monkeypatch.setattr(
        czi_utils, "get_czi_mosaic_intervals", get_czi_mosaic_intervals
    )

    (sim,) = mvs_io.read_mosaic_into_sims_czifile("slide.czi", scene_index=2)

    assert asked == [2]
    assert si_utils.get_origin_from_sim(sim)["y"] == 200.0


@pytest.fixture
def fake_scene_czi(monkeypatch, tmp_path):
    """A mosaic CZI of three named scenes, two tiles each.

    Each scene's tiles are offset in y by 1000 per scene, as on a slide, and
    filled with ``10 * scene + tile`` so that a tile shows where it came from.
    Returns ``(path, reads)``; ``reads`` counts reader calls per scene.
    """
    from multiview_stitcher import czi_utils
    from multiview_stitcher import io as mvs_io
    from multiview_stitcher.browser import czi as czi_module

    czi_file = tmp_path / "slide.czi"
    czi_file.touch()  # only its path is used; the readers are stubbed below
    path = str(czi_file)
    reads = {}

    def read_mosaic(filepath, scene_index=0):
        reads[scene_index] = reads.get(scene_index, 0) + 1
        return [
            si_utils.get_sim_from_array(
                np.full((1, 1, 64, 64), 10 * scene_index + tile, np.uint16),
                dims=("t", "c", "y", "x"),
                scale={"y": 1.0, "x": 1.0},
                translation={"y": 1000.0 * scene_index, "x": 60.0 * tile},
                transform_key=si_utils.DEFAULT_TRANSFORM_KEY,
                c_coords=["c0"],
            )
            for tile in range(2)
        ]

    monkeypatch.setattr(czi_utils, "is_multiview_czi", lambda filepath: False)
    monkeypatch.setattr(
        czi_utils,
        "get_czi_scenes",
        lambda filepath: [
            {"index": index, "name": name, "n_tiles": 2}
            for index, name in enumerate(["TR1", "TR2", None])
        ],
    )
    monkeypatch.setattr(mvs_io, "read_mosaic_into_sims_czifile", read_mosaic)
    czi_module._file.cache_clear()

    yield path, reads

    czi_module._file.cache_clear()


def test_czi_sources_cover_the_chosen_scenes(fake_scene_czi):
    path, _ = fake_scene_czi
    sources = browser_czi.czi_sources(path, scene_indices=[2, 0], name="s")

    # A file of several scenes names them, so their tiles can be told apart.
    assert [source["name"] for source in sources] == [
        "s scene 2 tile 0",
        "s scene 2 tile 1",
        "s TR1 tile 0",
        "s TR1 tile 1",
    ]
    assert [browser_czi.parse_czi_url(s["url"])[1:] for s in sources] == [
        (2, 0),
        (2, 1),
        (0, 0),
        (0, 1),
    ]

    tile = msi_utils.get_sim_from_msim(
        browser_dataset.open_msim(sources[1]["url"])
    )
    assert int(np.asarray(tile.data).max()) == 21
    assert si_utils.get_origin_from_sim(tile)["y"] == 2000.0


def test_an_unknown_scene_is_refused(fake_scene_czi):
    path, _ = fake_scene_czi

    with pytest.raises(ValueError, match="no scene 5"):
        browser_czi.czi_sources(path, scene_indices=[5])


def test_every_scene_of_a_file_stays_cached(fake_scene_czi):
    """More scenes than the cache holds files must not be read over and over.

    A compute worker rebuilding a session opens every tile in a row; a cache
    keyed by scene evicted each scene to open the next.
    """
    path, reads = fake_scene_czi
    sources = browser_czi.czi_sources(path, scene_indices=[0, 1, 2])

    for _ in range(2):
        for source in sources:
            browser_czi.build_sim(source["url"])

    assert reads == {0: 1, 1: 1, 2: 1}


def test_worker_lists_and_loads_chosen_scenes(fake_scene_czi):
    path, _ = fake_scene_czi
    runtime = WorkerRuntime()

    listed = runtime.handle("czi_scenes", {"path": path})
    assert listed["multiview"] is False
    assert [scene["index"] for scene in listed["scenes"]] == [0, 1, 2]

    described = runtime.handle(
        "load_czi",
        {"path": path, "name": "slide.czi", "scene_indices": [0, 1]},
    )
    assert described["n_views"] == 4
    assert [view["name"] for view in described["views"]] == [
        "slide.czi TR1 tile 0",
        "slide.czi TR1 tile 1",
        "slide.czi TR2 tile 0",
        "slide.czi TR2 tile 1",
    ]

    # A later load of another scene extends the session.
    described = runtime.handle(
        "load_czi",
        {"path": path, "name": "slide.czi", "scene_indices": [2], "replace": False},
    )
    assert described["n_views"] == 6


def test_a_multi_scene_session_rebuilds_from_its_spec(fake_scene_czi):
    path, _ = fake_scene_czi
    session = Session()
    session.load(browser_czi.czi_sources(path, scene_indices=[0, 1]))

    spec = json.loads(json.dumps(session.spec().to_dict()))
    browser_czi.forget_files()
    rebuilt = Session.from_spec(spec)

    np.testing.assert_array_equal(
        np.asarray(msi_utils.get_sim_from_msim(rebuilt.msims[3]).data),
        np.asarray(msi_utils.get_sim_from_msim(session.msims[3]).data),
    )


#: A multi-view CZI is several 3D stacks recorded at different angles. None
#: ships with the package - they are gigabytes - so the wiring below is tested
#: against a stand-in until a small, stable file is available.


@pytest.fixture
def fake_multiview_czi(monkeypatch, tmp_path):
    """A CZI that reports itself multi-view and reads as three tilted stacks.

    The angles are the point: a multi-view file cannot go through the mosaic
    reader because its views are related by rotations, not by offsets.
    """
    from multiview_stitcher import czi_utils, param_utils
    from multiview_stitcher.browser import czi as czi_module

    czi_file = tmp_path / "multiview.czi"
    czi_file.touch()  # only its path is used; both readers are stubbed below
    path = str(czi_file)

    sims = []
    for index in range(3):
        sim = si_utils.get_sim_from_array(
            # In-plane size above `calc_resolution_levels`' minimum, so that
            # these stand in for stacks a pyramid is actually derived for.
            np.full((1, 2, 4, 256, 256), index + 1, dtype=np.uint16),
            dims=("t", "c", "z", "y", "x"),
            scale={"z": 2.0, "y": 0.5, "x": 0.5},
            translation={"z": 0.0, "y": 0.0, "x": 0.0},
            # The reader's own coordinate-system name, which is what the
            # browser has to rename.
            transform_key="metadata",
            c_coords=["Cam1", "Cam2"],
        )
        si_utils.set_sim_affine(
            sim,
            param_utils.affine_to_xaffine(
                param_utils.affine_from_rotation(
                    index * 0.4, direction=[0, 1, 0], point=[0, 0, 0]
                )
            ),
            transform_key="metadata",
        )
        sims.append(sim)

    monkeypatch.setattr(
        czi_utils, "is_multiview_czi", lambda filepath: str(filepath) == path
    )
    monkeypatch.setattr(
        czi_utils,
        "read_multiview_czi_into_sims",
        lambda filepath, **kwargs: [sim.copy(deep=False) for sim in sims],
    )
    czi_module._file.cache_clear()

    return path


def test_a_multiview_czi_is_read_as_views_not_tiles(fake_multiview_czi):
    sources = browser_czi.czi_sources(fake_multiview_czi, name="angles.czi")

    assert len(sources) == 3
    # "tile 0" would be wrong: these are angles of one specimen, not a grid.
    assert [source["name"] for source in sources] == [
        "angles.czi view 0",
        "angles.czi view 1",
        "angles.czi view 2",
    ]


def test_a_multiview_view_arrives_under_the_standard_transform_key(
    fake_multiview_czi,
):
    """`read_multiview_czi_into_sims` names its coordinate system `metadata`.

    A session offers only the transform keys all of its views share, so a view
    keeping that name would leave a mixed session with none in common - and
    the viewer with no coordinate system to draw in.
    """
    sim = msi_utils.get_sim_from_msim(
        browser_dataset.open_msim(
            browser_czi.czi_sources(fake_multiview_czi)[1]["url"]
        )
    )

    assert si_utils.get_tranform_keys_from_sim(sim) == [
        si_utils.DEFAULT_TRANSFORM_KEY
    ]
    # The rotation the reader put there must survive the rename.
    affine = np.asarray(
        si_utils.get_affine_from_sim(sim, si_utils.DEFAULT_TRANSFORM_KEY)
    ).reshape(-1, 4, 4)
    assert not np.allclose(affine[0][:3, :3], np.eye(3))


@pytest.mark.parametrize("kind", ["mosaic", "multiview"])
def test_a_czi_image_gets_the_pyramid_its_shape_calls_for(
    kind, czi_path, fake_multiview_czi
):
    """Both kinds are opened like an OME-Zarr input: multiscale.

    Neuroglancer renders the coarsest level first, so a single-level source is
    one the viewer can only draw at full resolution.
    """
    path = czi_path if kind == "mosaic" else fake_multiview_czi
    msim = browser_czi.build_msim(browser_czi.czi_sources(path)[0]["url"])

    assert len(msi_utils.get_sorted_scale_keys(msim)) > 1


def test_a_session_loads_multiview_views(fake_multiview_czi):
    runtime = WorkerRuntime()
    described = runtime.handle(
        "load_czi", {"path": fake_multiview_czi, "name": "angles.czi"}
    )

    assert described["n_views"] == 3
    assert described["transform_keys"] == [si_utils.DEFAULT_TRANSFORM_KEY]
    assert described["views"][0]["ndim"] == 3
    assert json.loads(json.dumps(described))["n_views"] == 3


def test_the_shipped_mosaic_is_not_taken_for_multiview(czi_path):
    """A multi-view file carries an M dimension too, so shape cannot decide."""
    from multiview_stitcher import czi_utils

    assert czi_utils.is_multiview_czi(czi_path) is False


def test_clearing_a_session_releases_the_czi(czi_path):
    """The page unmounts the file afterwards; nothing may still hold it open."""
    from multiview_stitcher import czi_utils

    session = Session()
    session.load(browser_czi.czi_sources(czi_path))
    assert getattr(czi_utils._open_files, "cache", None)

    session.clear()

    assert not getattr(czi_utils._open_files, "cache", {})


def test_czi_reading_survives_without_imagecodecs(czi_path, monkeypatch):
    """The reason the browser can read CZI at all.

    imagecodecs is a C extension with no WebAssembly build. czifile treats it
    as optional, but `czifile_patch` used to import it outright - and since
    `czi_utils` reads an ImportError as "czifile is missing", that turned a
    missing optional decoder into no CZI support whatsoever.
    """
    import builtins
    import importlib
    import sys

    from multiview_stitcher import io as mvs_io

    expected = mvs_io.read_mosaic_into_sims_czifile(czi_path)

    real_import = builtins.__import__

    def without_imagecodecs(name, *args, **kwargs):
        if name.split(".")[0] in ("imagecodecs", "imagecodecs_lite"):
            raise ImportError(f"No module named '{name}'")
        return real_import(name, *args, **kwargs)

    import multiview_stitcher

    for name in ("czifile_patch", "czi_utils"):
        monkeypatch.delitem(
            sys.modules, f"multiview_stitcher.{name}", raising=False
        )
        # `from . import czifile_patch` takes the attribute the package still
        # carries and never re-executes the module without this.
        monkeypatch.delattr(multiview_stitcher, name, raising=False)

    monkeypatch.setattr(builtins, "__import__", without_imagecodecs)

    reloaded = importlib.import_module("multiview_stitcher.czi_utils")

    assert (
        reloaded.czifile is not None
    ), "czifile must stay usable without imagecodecs"
    assert reloaded.czifile_patch.imagecodecs is None

    monkeypatch.setattr(mvs_io, "czi_utils", reloaded)
    got = mvs_io.read_mosaic_into_sims_czifile(czi_path)

    np.testing.assert_array_equal(
        np.asarray(got[0].data), np.asarray(expected[0].data)
    )


def test_a_compressed_czi_reports_the_missing_decoder(monkeypatch):
    """Without a decoder the failure must name the codec, not raise KeyError.

    In the browser every compressed CZI lands here, since none of the codecs
    can be registered - so the message is the whole of what the user sees.
    """
    import types

    from multiview_stitcher import czifile_patch

    # Stand in for a runtime without imagecodecs, so this runs everywhere
    # rather than only where the optional dependency happens to be absent.
    monkeypatch.delitem(czifile_patch.DECOMPRESS, 4, raising=False)

    segment = types.SimpleNamespace(
        directory_entry=types.SimpleNamespace(compression=4), _fh=None
    )

    with pytest.raises(ValueError, match="JPEG XR"):
        czifile_patch.data(segment)


# ---------------------------------------------------------------------------
# Example datasets
# ---------------------------------------------------------------------------


def test_example_generation_is_deterministic():
    """Workers rebuild example tiles independently; they must agree exactly."""
    from multiview_stitcher.browser import example_data

    first = msi_utils.get_sim_from_msim(
        example_data.build_msim("tiles-3d", 2)
    )
    first_data = np.asarray(first.data)
    example_data._dataset.cache_clear()
    second = msi_utils.get_sim_from_msim(
        example_data.build_msim("tiles-3d", 2)
    )

    np.testing.assert_array_equal(
        first_data, np.asarray(second.data)
    )
    assert si_utils.get_origin_from_sim(first) == si_utils.get_origin_from_sim(
        second
    )


@pytest.mark.parametrize(
    ("name", "ndim", "n_channels", "tile_size"),
    [
        ("tiles-3d-1c", 3, 1, 64),
        ("tiles-3d-2c", 3, 2, 64),
        ("tiles-2d-1c", 2, 1, 128),
        ("tiles-2d-2c", 2, 2, 128),
        ("tiles-2d-20t-2c", 2, 2, 128),
    ],
)
def test_browser_example_variants_are_2_by_2(
    name, ndim, n_channels, tile_size
):
    sources = example_data.example_sources(name)
    sim = example_data.build_sim(name, 0)

    assert len(sources) == 4
    assert len(si_utils.get_spatial_dims_from_sim(sim)) == ndim
    assert sim.sizes["c"] == n_channels
    assert sim.sizes["x"] == tile_size
    assert sim.sizes["y"] == tile_size


def test_example_dataset_is_3d_and_registrable():
    from multiview_stitcher.browser import example_data

    session = Session()
    described = session.load(example_data.example_sources("tiles-3d"))

    assert described["n_views"] == 4
    assert described["views"][0]["ndim"] == 3
    assert described["views"][0]["spatial_dims"] == ["z", "y", "x"]
    assert len(described["views"][0]["levels"]) == 2
    # Generated data cannot be streamed to the viewer directly.
    assert {view["served"] for view in described["views"]} == {"virtual"}

    result = session.register(
        RegistrationOptions(new_transform_key="registered")
    )
    assert len(result["params"]) == 4

    # The example applies a known in-plane offset per tile, so a registration
    # that found nothing (all-zero shifts) would be a failure.
    shifts = np.array(
        [np.asarray(param["data"])[0][:3, 3] for param in result["params"]]
    )
    assert np.abs(shifts[:, 1:]).max() > 0.1
    assert np.all(np.isfinite(shifts))


def test_example_views_are_served_virtually(tmp_path):
    from multiview_stitcher.browser import example_data

    session = Session(session_id="deadbeef")
    session.load(example_data.example_sources("tiles-3d"))

    route = session.view_route(1)
    kind, zattrs = session.serve(route, ".zattrs")
    assert kind == "json"
    assert [axis["name"] for axis in zattrs["multiscales"][0]["axes"]] == [
        "t",
        "c",
        "z",
        "y",
        "x",
    ]

    kind, zarray = session.serve(route, "0/.zarray")
    assert kind == "json"
    chunk_key = "/".join("0" for _ in zarray["chunks"])
    kind, chunk = session.serve(route, f"0/{chunk_key}")
    assert kind == "bytes"
    assert len(chunk) == int(np.prod(zarray["chunks"])) * np.dtype(
        zarray["dtype"]
    ).itemsize

    # And any compute worker reproduces the identical bytes from the spec.
    worker = WorkerRuntime()
    response = worker.run_task(
        {
            "kind": "serve",
            "session": json.loads(json.dumps(session.spec().to_dict())),
            "route": route,
            "key": f"0/{chunk_key}",
        }
    )
    assert response["payload"] == chunk


# ---------------------------------------------------------------------------
# Viewer URLs
# ---------------------------------------------------------------------------


def test_viewer_urls_live_below_the_service_worker_scope(tiles_on_disk):
    """Every viewer URL must sit inside the prefix the service worker claims.

    The app can be published under a sub-path, where a service worker may only
    intercept URLs below its own directory; a root-relative URL would simply
    not be intercepted and the viewer would show an empty layer.
    """
    api_base = "/multiview-stitcher/main/browser/__mvs__"

    session = Session()
    session.load(tiles_on_disk)
    preview = session.fuse_preview(FusionOptions())

    state = session.neuroglancer_state(
        transform_key=si_utils.DEFAULT_TRANSFORM_KEY,
        base_url="https://example.org",
        api_base=api_base,
        preview_route=preview["route"],
    )

    urls = [layer["source"]["url"] for layer in state["layers"]]
    assert len(urls) == 3

    for url in urls:
        assert url.startswith("zarr://https://example.org/multiview-stitcher/")

    assert urls[-1] == (
        f"zarr://https://example.org{api_base}/zarr/{preview['route']}"
    )


def test_sources_the_viewer_cannot_reach_get_a_virtual_route(tiles_on_disk):
    """A source the viewer cannot fetch is exposed through Python instead."""
    session = Session()
    session.load(tiles_on_disk)

    # A plain filesystem path exists only inside Python.
    assert session.describe()["views"][0]["served"] == "virtual"
    assert "/zarr/" in session.source_url(0, api_base="/app/__mvs__")

    # A service-worker URL is readable by the viewer, so it is used as is.
    session.sources[0].url = "/app/__mvs__/fs/m1/tile_0.ome.zarr"
    assert session.describe()["views"][0]["served"] == "native"


def test_serve_views_virtual_overrides_native_streaming(tiles_on_disk):
    session = Session()
    session.load(tiles_on_disk)
    session.sources[0].url = "/app/__mvs__/fs/m1/tile_0.ome.zarr"

    assert session.source_url(0, api_base="/app/__mvs__") == (
        "/app/__mvs__/fs/m1/tile_0.ome.zarr"
    )
    assert "/zarr/" in session.source_url(
        0, api_base="/app/__mvs__", serve_views="virtual"
    )


# ---------------------------------------------------------------------------
# Adding and clearing views
# ---------------------------------------------------------------------------


def test_loading_more_sources_appends(tiles_on_disk):
    from multiview_stitcher.browser import example_data

    session = Session()
    session.load(tiles_on_disk[:1])
    assert session.describe()["n_views"] == 1

    described = session.add(tiles_on_disk[1:])
    assert described["n_views"] == 2
    assert [source.url for source in session.sources] == list(tiles_on_disk)

    # Appending the same source again is a no-op rather than a duplicate view.
    assert session.add(tiles_on_disk[1:])["n_views"] == 2

    # Mixed inputs are rejected with a readable error, not deep inside a graph.
    with pytest.raises(ValueError, match="same dimensionality"):
        session.add(example_data.example_sources("tiles-3d")[:1])


def test_clear_empties_the_session(tiles_on_disk):
    session = Session()
    session.load(tiles_on_disk)
    generation = session.generation

    described = session.clear()
    assert described["n_views"] == 0
    assert described["transform_keys"] == []
    assert session.is_empty()
    assert session.generation > generation

    # The viewer state must still be renderable so the page can clear the view.
    state = session.neuroglancer_state()
    assert state["layers"] == []

    # And loading afterwards works from the empty state.
    assert session.load(tiles_on_disk)["n_views"] == 2


def test_worker_load_replace_and_append(tiles_on_disk):
    from multiview_stitcher.browser import worker as worker_module

    worker_module._runtime = WorkerRuntime()

    response = json.loads(
        worker_module.handle_json(
            "load", json.dumps({"sources": tiles_on_disk[:1]})
        )
    )
    assert response["result"]["n_views"] == 1

    response = json.loads(
        worker_module.handle_json(
            "load",
            json.dumps({"sources": tiles_on_disk[1:], "replace": False}),
        )
    )
    assert response["result"]["n_views"] == 2

    response = json.loads(
        worker_module.handle_json(
            "load", json.dumps({"sources": tiles_on_disk[:1]})
        )
    )
    assert response["result"]["n_views"] == 1

    response = json.loads(worker_module.handle_json("examples", "{}"))
    assert [example["name"] for example in response["result"]["examples"]] == [
        "tiles-3d-1c",
        "tiles-3d-2c",
        "tiles-2d-1c",
        "tiles-2d-2c",
        "tiles-2d-20t-2c",
    ]

    response = json.loads(worker_module.handle_json("clear", "{}"))
    assert response["result"]["n_views"] == 0

    worker_module._runtime = None


# ---------------------------------------------------------------------------
# The register command as JavaScript calls it
# ---------------------------------------------------------------------------


def _install_pool_bridge(runtime, max_workers=2):
    """Make `get_bridge()` return a pool bridge, as the browser runtime does."""
    from multiview_stitcher.browser import bridge as bridge_module

    previous = bridge_module.get_bridge()
    bridge_module.set_bridge(_pool_bridge(runtime, max_workers=max_workers))
    return previous


@pytest.mark.parametrize("sources_kind", ["ome_zarr", "example"])
def test_register_command_distributed_end_to_end(tiles_on_disk, sources_kind):
    """`register` with distribute=True, exactly as the page issues it.

    This is the whole chain in one test: the JSON command surface, the worker
    pool bridge, the executor's task payload and the compute-worker side. A
    mismatch anywhere in it - for instance the registration channel not
    reaching the workers - surfaces here and nowhere else, because calling
    Session.register() directly never builds the executor.
    """
    from multiview_stitcher.browser import bridge as bridge_module
    from multiview_stitcher.browser import example_data
    from multiview_stitcher.browser import worker as worker_module

    sources = (
        tiles_on_disk
        if sources_kind == "ome_zarr"
        else example_data.example_sources("tiles-3d")
    )

    runtime = WorkerRuntime()
    worker_module._runtime = runtime
    previous = _install_pool_bridge(runtime)

    try:
        response = json.loads(
            worker_module.handle_json(
                "load", json.dumps({"sources": sources})
            )
        )
        assert response["ok"], response

        response = json.loads(
            worker_module.handle_json(
                "register", json.dumps({"options": {}, "distribute": True})
            )
        )
        assert response["ok"], response.get("error")

        params = response["result"]["params"]
        assert len(params) == len(sources)

        ndim = len(json.loads(
            worker_module.handle_json("describe", "{}")
        )["result"]["views"][0]["spatial_dims"])
        for param in params:
            matrix = np.asarray(param["data"])
            assert matrix.shape[-2:] == (ndim + 1, ndim + 1)
            assert np.all(np.isfinite(matrix))
    finally:
        bridge_module.set_bridge(previous)
        worker_module._runtime = None


def test_distributed_registration_matches_local_for_the_example():
    """Distributed and local registration must agree on multi-channel data."""
    from multiview_stitcher.browser import example_data, executors

    sources = example_data.example_sources("tiles-3d")

    local = Session()
    local.load(sources)
    local_result = local.register(
        RegistrationOptions(new_transform_key="registered")
    )

    remote = Session()
    remote.load(sources)
    remote_result = remote.register(
        RegistrationOptions(new_transform_key="registered"),
        pairwise_executor=executors.RemotePairwiseExecutor(
            remote.spec(), bridge=_pool_bridge(WorkerRuntime())
        ),
    )

    for expected, actual in zip(
        local_result["params"], remote_result["params"]
    ):
        np.testing.assert_allclose(
            np.asarray(expected["data"]),
            np.asarray(actual["data"]),
            atol=1e-6,
        )


def test_executor_reads_the_channel_selection_off_the_views(tiles_on_disk):
    """The channel is derived from the views, not passed in separately."""
    from multiview_stitcher.browser import executors

    session = Session()
    session.load(tiles_on_disk)

    assert executors.selected_channel(session.msims[0]) is None

    reduced = session.registration_msims(reg_channel="channel 0")
    assert executors.selected_channel(reduced[0]) == "channel 0"


# ---------------------------------------------------------------------------
# Keeping the view list and the viewer in step
# ---------------------------------------------------------------------------


def test_remove_view(tiles_on_disk):
    session = Session()
    session.load(tiles_on_disk)

    generation = session.generation
    described = session.remove(0)

    assert described["n_views"] == 1
    assert [source.url for source in session.sources] == [tiles_on_disk[1]]
    assert session.generation > generation

    with pytest.raises(IndexError, match="does not exist"):
        session.remove(5)

    assert session.remove(0)["n_views"] == 0
    assert session.is_empty()


def test_failed_append_leaves_the_session_untouched(tiles_on_disk):
    """An incompatible source must not half-load into the session."""
    from multiview_stitcher.browser import example_data

    session = Session()
    session.load(tiles_on_disk)
    before = session.describe()

    with pytest.raises(ValueError, match="same dimensionality"):
        session.add(example_data.example_sources("tiles-3d")[:1])

    after = session.describe()
    assert after["n_views"] == before["n_views"]
    assert [source.url for source in session.sources] == list(tiles_on_disk)
    # And the session is still usable afterwards.
    assert session.register(RegistrationOptions())["params"]


def test_viewer_layers_track_the_view_list(tiles_on_disk):
    """Whatever the app lists, the viewer shows - by name and in order."""
    session = Session()
    session.load(tiles_on_disk)

    def layer_names(described):
        state = session.neuroglancer_state(
            transform_key=si_utils.DEFAULT_TRANSFORM_KEY,
            api_base="/app/__mvs__",
        )
        assert len(state["layers"]) == described["n_views"]
        return [layer["name"] for layer in state["layers"]]

    described = session.describe()
    expected = [
        f"{index}: {view['name']}"
        for index, view in enumerate(described["views"])
    ]
    assert layer_names(described) == expected

    described = session.remove(0)
    expected = [
        f"{index}: {view['name']}"
        for index, view in enumerate(described["views"])
    ]
    assert layer_names(described) == expected
    assert len(expected) == 1


def test_worker_remove_command(tiles_on_disk):
    from multiview_stitcher.browser import worker as worker_module

    worker_module._runtime = WorkerRuntime()
    worker_module.handle_json("load", json.dumps({"sources": tiles_on_disk}))

    response = json.loads(
        worker_module.handle_json("remove", json.dumps({"index": 0}))
    )
    assert response["ok"], response
    assert response["result"]["n_views"] == 1

    response = json.loads(
        worker_module.handle_json("remove", json.dumps({"index": 9}))
    )
    assert response["ok"] is False
    assert "does not exist" in response["error"]

    worker_module._runtime = None


# ---------------------------------------------------------------------------
# A preview must be servable by a worker that predates it
# ---------------------------------------------------------------------------


def test_preview_is_servable_by_a_worker_that_predates_it(tiles_on_disk):
    """The regression behind an empty fused layer in the viewer.

    A compute worker rebuilds a session from the spec and caches it. If a
    preview created afterwards shares that session's generation, the cached
    worker has never heard of it and answers "not found" for every key - which
    zarr renders as an empty image, with no error anywhere.
    """
    session = Session()
    session.load(tiles_on_disk)

    worker = WorkerRuntime()

    # The viewer reads something first, so the worker caches the session.
    before = json.loads(json.dumps(session.spec().to_dict()))
    assert before["preview"] is None
    assert (
        worker.run_task(
            {
                "kind": "serve",
                "session": before,
                "route": session.view_route(0),
                "key": ".zattrs",
            }
        )["kind"]
        == "json"
    )

    # Only now does the user fuse.
    preview = session.fuse_preview(FusionOptions())
    after = json.loads(json.dumps(session.spec().to_dict()))

    for key in (".zattrs", ".zgroup", "0/.zarray"):
        response = worker.run_task(
            {
                "kind": "serve",
                "session": after,
                "route": preview["route"],
                "key": key,
            }
        )
        assert response["kind"] == "json", (key, response)


def test_fusing_retires_the_previous_preview_route(tiles_on_disk):
    """Each fusion gets its own URLs, so a viewer never reads a stale one."""
    session = Session()
    session.load(tiles_on_disk)

    first = session.fuse_preview(FusionOptions())
    second = session.fuse_preview(FusionOptions())

    assert first["route"] != second["route"]
    assert second["generation"] > first["generation"]
    assert session.serve(second["route"], ".zattrs")[0] == "json"
    assert session.serve(first["route"], ".zattrs")[0] == "missing"


def test_missing_routes_explain_themselves(tiles_on_disk):
    """A 404 must say why, otherwise it renders as empty space in silence."""
    from multiview_stitcher.browser import worker as worker_module

    session = Session()
    session.load(tiles_on_disk)
    preview = session.fuse_preview(FusionOptions())

    kind, reason = session.serve("someone-else/g1/fused.ome.zarr", ".zattrs")
    assert kind == "missing"
    assert "retired generation" in reason

    kind, reason = session.serve(preview["route"], "nope/nope")
    assert kind == "missing"
    assert "not a key" in reason

    worker_module._runtime = WorkerRuntime()
    worker_module.handle_json("load", json.dumps({"sources": tiles_on_disk}))
    status, _, body = worker_module.serve_route(
        "someone-else/g1/fused.ome.zarr", ".zattrs"
    )
    assert status == 404
    assert b"retired generation" in body
    worker_module._runtime = None


# ---------------------------------------------------------------------------
# A failed load must not destroy a working session
# ---------------------------------------------------------------------------


def test_failed_load_keeps_the_previous_session_serving(tiles_on_disk):
    """The regression behind a preview that emptied itself.

    Replacing the loaded data used to install the new session before knowing
    it would open. A load that then failed left an empty session behind, and
    every URL the viewer still held - including the fused preview it was
    displaying - answered "not found" from a session that had never loaded
    anything.
    """
    from multiview_stitcher.browser import worker as worker_module

    worker_module._runtime = WorkerRuntime()
    try:
        worker_module.handle_json(
            "load", json.dumps({"sources": tiles_on_disk})
        )
        preview = json.loads(
            worker_module.handle_json(
                "fuse_preview", json.dumps({"options": {}})
            )
        )["result"]

        session_before = worker_module._runtime.session
        status, _, _ = worker_module.serve_route(preview["route"], ".zattrs")
        assert status == 200

        response = json.loads(
            worker_module.handle_json(
                "load",
                json.dumps({"sources": ["/does/not/exist.ome.zarr"]}),
            )
        )
        assert response["ok"] is False

        # The working session is untouched, and still serving.
        assert worker_module._runtime.session is session_before
        status, _, _ = worker_module.serve_route(preview["route"], ".zattrs")
        assert status == 200

        described = json.loads(
            worker_module.handle_json("describe", "{}")
        )["result"]
        assert described["n_views"] == 2
    finally:
        worker_module._runtime = None


def test_failed_load_of_incompatible_views_keeps_the_session(tiles_on_disk):
    from multiview_stitcher.browser import example_data
    from multiview_stitcher.browser import worker as worker_module

    worker_module._runtime = WorkerRuntime()
    try:
        worker_module.handle_json(
            "load", json.dumps({"sources": tiles_on_disk})
        )
        session_before = worker_module._runtime.session

        response = json.loads(
            worker_module.handle_json(
                "load",
                json.dumps(
                    {
                        "sources": example_data.example_sources("tiles-3d"),
                        "replace": False,
                    }
                ),
            )
        )
        assert response["ok"] is False
        assert "same dimensionality" in response["error"]

        assert worker_module._runtime.session is session_before
        assert (
            json.loads(worker_module.handle_json("describe", "{}"))["result"][
                "n_views"
            ]
            == 2
        )
    finally:
        worker_module._runtime = None


def test_rebuilding_from_an_empty_spec_is_an_error():
    """An empty spec must fail loudly rather than answer as a blank session.

    A session built from nothing gets a fresh id at generation 0 and then
    reports every route as retired - a mute 404 in place of a plain bug.
    """
    with pytest.raises(ValueError, match="empty spec"):
        Session.from_spec({})

    with pytest.raises(ValueError, match="empty spec"):
        Session.from_spec({"sources": [], "session_id": "abc", "generation": 3})

    worker = WorkerRuntime()
    with pytest.raises(ValueError, match="empty spec"):
        worker.session_for({})


def test_unusable_spec_falls_back_to_the_local_session(tiles_on_disk):
    """A worker that holds the data answers even if the spec is unusable.

    Pages and wheels can disagree about the spec format across builds. The
    session worker holds the authoritative session, so it should answer from
    it rather than refuse; a compute worker has nothing to fall back on and
    must fail loudly so the page retries elsewhere.
    """
    from multiview_stitcher.browser import worker as worker_module

    worker_module._runtime = WorkerRuntime()
    try:
        worker_module.handle_json(
            "load", json.dumps({"sources": tiles_on_disk})
        )
        preview = json.loads(
            worker_module.handle_json(
                "fuse_preview", json.dumps({"options": {}})
            )
        )["result"]

        # The session worker answers despite the useless spec.
        status, _, body = worker_module.serve_route(
            preview["route"], ".zattrs", {}
        )
        assert status == 200, body

        # A worker without a session of its own reports the failure.
        worker_module._runtime = WorkerRuntime()
        status, _, body = worker_module.serve_route(
            preview["route"], ".zattrs", {}
        )
        assert status == 500
        assert b"empty spec" in body
    finally:
        worker_module._runtime = None


def test_fusion_writes_through_the_service_worker_store(tiles_on_disk, tmp_path):
    """Fusing to disk through the write path the browser actually uses.

    In the browser the output directory is reached over HTTP - a PUT per chunk
    file - rather than as a filesystem path. Exercising that store here is
    what makes the parallel write path testable at all.
    """
    from multiview_stitcher.browser import store as browser_store

    output = tmp_path / "written"
    output.mkdir()

    fetch = browser_store.directory_fetch(output)
    write = browser_store.directory_write(output)

    session = Session(fetch=fetch, write=write)
    session.load(tiles_on_disk)

    options = FusionOptions(output_zarr_url="/__mvs__/fs/out/fused.ome.zarr")
    plan = session.fusion_plan(options)

    for level in plan["levels"]:
        session.fuse_blocks(plan["options"], level["level"], level["block_ids"])
    session.finalize_fusion(plan["options"])

    # Read it back off the real filesystem: the store wrote genuine files.
    written_root = output / "__mvs__" / "fs" / "out" / "fused.ome.zarr"
    assert (written_root / ".zattrs").is_file()

    fused = ngff_utils.read_msim_from_ome_zarr(str(written_root))
    assert len(msi_utils.get_sorted_scale_keys(fused)) == len(plan["levels"])
    assert float(
        np.asarray(msi_utils.get_sim_from_msim(fused).data).max()
    ) > 0


def test_read_only_store_refuses_writes(tmp_path):
    from multiview_stitcher.browser import store as browser_store

    store = browser_store.open_http_store(
        "/x", fetch=browser_store.directory_fetch(tmp_path)
    )
    with pytest.raises(NotImplementedError, match="read-only"):
        store.write_key(".zattrs", b"{}")


# ---------------------------------------------------------------------------
# Dispatching work in batches
# ---------------------------------------------------------------------------


def test_dispatch_sends_work_in_batches():
    """Batches bound how much JSON one request carries, nothing more."""
    calls = []

    class RecordingBridge(LocalBridge):
        def call(self, endpoint, payload):
            calls.append(len(payload["tasks"]))
            return super().call(endpoint, payload)

    bridge = RecordingBridge(runner=lambda task: {"n_blocks": 1})
    tasks = [{"kind": "fuse_blocks"} for _ in range(10)]

    results = bridge.dispatch(tasks, batch_size=3)
    assert len(results) == 10
    assert calls == [3, 3, 3, 1]

    # A job below the default batch size is one request.
    calls.clear()
    assert len(bridge.dispatch(tasks)) == 10
    assert calls == [10]


def test_dispatch_identifies_each_batch():
    """Every request carries an id, so a repeat of it can be recognised.

    A request that is lost on the way is retried, and the page has to be able
    to tell "run this" from "you already are".
    """
    jobs = []

    class RecordingBridge(LocalBridge):
        def call(self, endpoint, payload):
            jobs.append(payload["job"])
            return super().call(endpoint, payload)

    bridge = RecordingBridge(runner=lambda task: {"n_blocks": 1})
    bridge.dispatch([{"kind": "fuse_blocks"} for _ in range(4)], batch_size=2)

    assert len(jobs) == 2
    assert all(jobs)
    assert len(set(jobs)) == 2


def test_dispatch_sends_the_session_once_per_request():
    """The session spec is the bulk of a payload and a job is many tasks.

    It travels beside the tasks rather than inside each of them, and the side
    running them puts it back on - which the local bridge has to do exactly as
    the page does, or CPython and the browser would run different tasks.
    """
    payloads = []
    seen = []

    class RecordingBridge(LocalBridge):
        def call(self, endpoint, payload):
            payloads.append(payload)
            return super().call(endpoint, payload)

    bridge = RecordingBridge(runner=lambda task: seen.append(task) or {})
    bridge.dispatch(
        [{"kind": "fuse_blocks"} for _ in range(3)],
        session={"sources": ["a"], "generation": 2},
    )

    assert [task.get("session") for task in payloads[0]["tasks"]] == [
        None,
        None,
        None,
    ]
    assert payloads[0]["session"] == {"sources": ["a"], "generation": 2}
    assert all(
        task["session"] == {"sources": ["a"], "generation": 2} for task in seen
    )


class _FakePage:
    """The page's half of the dispatch protocol, as `jobs.js` implements it.

    Work is started by one request and collected by later ones, so nothing here
    ever answers slowly. `drop` makes the next few requests fail the way a
    terminated service worker does - after the page has already seen them,
    which is the case a retry has to survive without running anything twice.
    """

    def __init__(self, runner, finish_after=0, drop_calls=()):
        self.runner = runner
        self.finish_after = finish_after
        self.drop_calls = set(drop_calls)
        self.jobs = {}
        self.calls = []
        self.runs = 0

    def endpoints(self):
        return [endpoint for endpoint, _ in self.calls]

    def call(self, endpoint, payload):
        dropped = len(self.calls) in self.drop_calls
        self.calls.append((endpoint, payload))

        response = self._handle(endpoint, payload)
        if dropped:
            raise RuntimeError("NetworkError: the request never came back")
        return response

    def _handle(self, endpoint, payload):
        if endpoint == "dispatch":
            job = payload["job"]
            if job not in self.jobs:
                self.runs += 1
                self.jobs[job] = {
                    "polls": 0,
                    "results": [
                        self.runner(task) for task in payload["tasks"]
                    ],
                }
            return {"job": job}

        if endpoint == "poll":
            job = self.jobs[payload["job"]]
            job["polls"] += 1
            if job["polls"] <= self.finish_after:
                return {"done": False, "completed": 0}
            return {"done": True, "results": job["results"]}

        raise AssertionError(f"unknown endpoint {endpoint}")


def _polling_bridge(page):
    """An `XHRBridge` whose transport is a fake page rather than a browser."""
    from multiview_stitcher.browser.bridge import XHRBridge

    class _Bridge(XHRBridge):
        def call(self, endpoint, payload):
            return page.call(endpoint, payload)

    bridge = _Bridge()
    bridge.poll_timeout_ms = 0
    return bridge


def test_the_browser_bridge_submits_work_and_then_polls_for_it(monkeypatch):
    """No request may stay open while the work it started runs.

    A browser terminates a service worker whose fetch event outlives its
    budget, and one pairwise registration over a timelapse outlives any budget
    there is - which is how registering a timelapse used to end in
    `NetworkError` with the pool still working.
    """
    page = _FakePage(runner=lambda task: {"n": task["units"]}, finish_after=3)
    bridge = _polling_bridge(page)

    results = bridge.dispatch([{"kind": "x", "units": 2} for _ in range(2)])

    assert results == [{"n": 2}, {"n": 2}]
    assert page.endpoints() == ["dispatch", "poll", "poll", "poll", "poll"]


def test_a_lost_request_is_retried_without_running_the_work_twice(monkeypatch):
    """A request may be lost after the page has acted on it.

    Both endpoints are therefore idempotent and identified by the caller: a
    repeated submit joins the job already running, and a finished job can be
    collected again.
    """
    from multiview_stitcher.browser import bridge as bridge_module

    monkeypatch.setattr(bridge_module.time, "sleep", lambda seconds: None)

    # The first submit and the first poll are lost on the way back, after the
    # page has already acted on them.
    page = _FakePage(runner=lambda task: {"n": 1}, drop_calls=(0, 2))
    bridge = _polling_bridge(page)

    results = bridge.dispatch([{"kind": "x"} for _ in range(3)])

    assert results == [{"n": 1}] * 3
    assert page.endpoints() == ["dispatch", "dispatch", "poll", "poll"]
    assert page.runs == 1, "the retried submit must join, not re-run"


def test_an_answer_from_the_page_is_not_retried(monkeypatch):
    """A 4xx or 5xx is an answer; repeating the question cannot change it."""
    from multiview_stitcher.browser import bridge as bridge_module
    from multiview_stitcher.browser.store import FetchError

    monkeypatch.setattr(bridge_module.time, "sleep", lambda seconds: None)

    calls = []

    class _Bridge(bridge_module.XHRBridge):
        def call(self, endpoint, payload):
            calls.append(endpoint)
            raise FetchError("500 from /rpc/dispatch: no page claimed this")

    with pytest.raises(FetchError):
        _Bridge().dispatch([{"kind": "x"}])

    assert calls == ["dispatch"]


def test_a_page_that_never_answers_fails_the_job(monkeypatch):
    from multiview_stitcher.browser import bridge as bridge_module

    monkeypatch.setattr(bridge_module.time, "sleep", lambda seconds: None)

    class _Bridge(bridge_module.XHRBridge):
        def call(self, endpoint, payload):
            raise RuntimeError("NetworkError")

    with pytest.raises(bridge_module.BridgeError, match="did not answer"):
        _Bridge().dispatch([{"kind": "x"}])


def test_dispatch_reports_a_failing_batch_immediately():
    from multiview_stitcher.browser.bridge import TaskError

    seen = []

    def runner(task):
        seen.append(task)
        if len(seen) > 2:
            raise ValueError("boom")
        return {"n_blocks": 1}

    bridge = LocalBridge(runner=runner)
    with pytest.raises(TaskError, match="boom"):
        bridge.dispatch([{"kind": "x"} for _ in range(9)], batch_size=2)

    # Stopped at the failing batch rather than running everything first.
    assert len(seen) < 9


def test_fusion_executor_splits_levels_into_small_tasks(tiles_on_disk):
    """A fusion becomes many small tasks, not one per level.

    Small tasks are what keeps every worker busy to the end of a level and
    what makes the progress bar move at all; a task per level would leave the
    pool idle behind the slowest one.
    """
    from multiview_stitcher.browser import executors

    session = Session()
    session.load(tiles_on_disk)

    tasks = []

    class CountingBridge(LocalBridge):
        def call(self, endpoint, payload):
            tasks.extend(payload["tasks"])
            return super().call(endpoint, payload)

    worker = WorkerRuntime()
    executor = executors.RemoteFusionExecutor(
        session.spec(),
        bridge=CountingBridge(runner=worker.run_task),
    )

    import tempfile

    with tempfile.TemporaryDirectory() as output:
        options = FusionOptions(
            output_zarr_url=f"{output}/fused.ome.zarr"
        )
        plan = session.fusion_plan(options)
        written = executor(plan["options"], plan["levels"])

    assert written == plan["n_blocks"]
    assert len(tasks) > len(plan["levels"])
    assert max(len(task["block_ids"]) for task in tasks) <= (
        executors.RemoteFusionExecutor.blocks_per_task
    )
    assert sum(task["units"] for task in tasks) == plan["n_blocks"]


# ---------------------------------------------------------------------------
# Progress reporting
# ---------------------------------------------------------------------------


def test_dispatch_reports_progress_per_batch():
    """Each request says how much of the job was finished before it.

    The work runs inside one blocking call in the session worker, so this is
    all Python can say about it. The rest is the page's to count: it knows
    what each task of the request it is holding is worth, and adds them up as
    they finish - which is how the bar reaches its total at all.
    """
    seen = []

    class ReportingBridge(LocalBridge):
        def call(self, endpoint, payload):
            seen.append(payload.get("progress"))
            return super().call(endpoint, payload)

    bridge = ReportingBridge(runner=lambda task: {"n_blocks": task["units"]})
    tasks = [{"kind": "fuse_blocks", "units": 3} for _ in range(4)]

    bridge.dispatch(
        tasks, batch_size=2, progress={"label": "fusing", "unit": "block"}
    )

    assert seen == [
        {"label": "fusing", "unit": "block", "completed": 0, "total": 12},
        {"label": "fusing", "unit": "block", "completed": 6, "total": 12},
    ]


def test_progress_counts_blocks_not_tasks(tiles_on_disk, tmp_path):
    """Grouping blocks into tasks must not change what the bar counts."""
    from multiview_stitcher.browser import executors

    reported = []

    class ReportingBridge(LocalBridge):
        def call(self, endpoint, payload):
            if payload.get("progress"):
                reported.append(payload["progress"])
            return super().call(endpoint, payload)

    session = Session()
    session.load(tiles_on_disk)
    options = FusionOptions(
        output_zarr_url=str(tmp_path / "fused.ome.zarr")
    )
    plan = session.fusion_plan(options)

    executor = executors.RemoteFusionExecutor(
        session.spec(),
        bridge=ReportingBridge(runner=WorkerRuntime().run_task),
    )
    executor(plan["options"], plan["levels"])

    assert reported, "a multi-batch job must report progress"
    assert all(item["total"] == plan["n_blocks"] for item in reported)
    assert reported[0]["completed"] == 0
    # Monotonic, and never beyond the total.
    completed = [item["completed"] for item in reported]
    assert completed == sorted(completed)
    assert max(completed) < plan["n_blocks"]


def test_registration_reports_progress_in_pairs(tiles_on_disk):
    from multiview_stitcher.browser import executors

    reported = []

    class ReportingBridge(LocalBridge):
        def call(self, endpoint, payload):
            if payload.get("progress"):
                reported.append(payload["progress"])
            return super().call(endpoint, payload)

    session = Session()
    session.load(tiles_on_disk)
    session.register(
        RegistrationOptions(),
        pairwise_executor=executors.RemotePairwiseExecutor(
            session.spec(), bridge=ReportingBridge(runner=WorkerRuntime().run_task)
        ),
    )

    assert reported
    assert reported[0]["unit"] == "pair"
    assert reported[0]["label"] == "registering"
    assert reported[0]["total"] >= 1


def test_registration_does_not_retire_view_routes(tiles_on_disk):
    """A registration must leave the viewer's layers exactly where they are.

    The result reaches Neuroglancer as a source transform, so not one byte of
    what a view route serves changes. Minting new URLs would force the viewer
    to drop every layer and build it again - losing the shader, its contrast
    range and the layout, and refetching data it already holds.
    """
    session = Session()
    session.load(tiles_on_disk)

    def served():
        out = {}
        for index in range(len(session.sources)):
            route = session.view_route(index)
            kind, attrs = session.serve(route, ".zattrs")
            assert kind == "json"
            out[route] = attrs
            for dataset in attrs["multiscales"][0]["datasets"]:
                path = dataset["path"]
                kind, zarray = session.serve(route, f"{path}/.zarray")
                assert kind == "json"
                out[f"{route}/{path}"] = zarray
                sep = zarray.get("dimension_separator", ".")
                origin = sep.join("0" * len(zarray["shape"]))
                kind, chunk = session.serve(route, f"{path}/{origin}")
                assert kind == "bytes", chunk
                out[f"{route}/{path}/chunk"] = chunk
        return out

    before = served()
    views_generation = session.views_generation

    session.register(RegistrationOptions(new_transform_key="registered"))

    assert session.views_generation == views_generation
    assert served() == before
    assert "registered" in session.transform_keys()

    # Which is what the viewer sees: same layer names, same URLs.
    def layers(key):
        state = session.neuroglancer_state(transform_key=key, api_base="/b")
        return [
            (layer["name"], layer["source"]["url"])
            for layer in state["layers"]
        ]

    assert layers("registered") == layers(si_utils.DEFAULT_TRANSFORM_KEY)


def test_worker_session_cache_tracks_transforms(tiles_on_disk):
    """Registering must invalidate a compute worker's cached session.

    It is no longer the generation that tells a worker its copy is out of
    date, so the transforms themselves have to be part of the cache key -
    otherwise a worker cached before a registration would go on fusing with
    the transforms it was built with.
    """
    runtime = WorkerRuntime()

    session = Session()
    session.load(tiles_on_disk)
    stale = runtime.session_for(session.spec().to_dict())
    assert stale.transform_keys() == [si_utils.DEFAULT_TRANSFORM_KEY]

    session.register(RegistrationOptions(new_transform_key="registered"))
    fresh = runtime.session_for(session.spec().to_dict())

    assert fresh is not stale
    assert "registered" in fresh.transform_keys()

    # Asking again with the same spec still reuses the rebuilt session.
    assert runtime.session_for(session.spec().to_dict()) is fresh


def test_progress_reports_enough_to_reach_the_total(tiles_on_disk, tmp_path):
    """A job small enough for one request must still be able to show 100%.

    Python reports what was done before each request, which for a single-
    request job is nothing at all. The rest has to be in the request itself:
    the units of its tasks add up to what is left of the total, so the page
    can finish the bar by counting them off as they complete.
    """
    from multiview_stitcher.browser import executors

    requests = []

    class ReportingBridge(LocalBridge):
        def call(self, endpoint, payload):
            if payload.get("progress"):
                requests.append(payload)
            return super().call(endpoint, payload)

    session = Session()
    session.load(tiles_on_disk)
    options = FusionOptions(output_zarr_url=str(tmp_path / "fused.ome.zarr"))
    plan = session.fusion_plan(options)

    executor = executors.RemoteFusionExecutor(
        session.spec(),
        bridge=ReportingBridge(runner=WorkerRuntime().run_task),
    )
    executor(plan["options"], plan["levels"])

    assert requests
    for payload in requests:
        progress = payload["progress"]
        units = sum(task["units"] for task in payload["tasks"])
        assert progress["completed"] + units <= progress["total"]

    last = requests[-1]
    assert last["progress"]["completed"] + sum(
        task["units"] for task in last["tasks"]
    ) == last["progress"]["total"], (
        "the final request must account for the rest of the work"
    )


def _calibrate_time_axis(zarr_path, t_scale, t_unit="second"):
    """Give a written OME-Zarr the time calibration an acquisition would have."""
    import zarr

    root = zarr.open_group(zarr_path, mode="a")
    attrs = dict(root.attrs)
    multiscales = attrs["multiscales"][0]
    t_index = [axis["name"] for axis in multiscales["axes"]].index("t")
    multiscales["axes"][t_index]["unit"] = t_unit
    for dataset in multiscales["datasets"]:
        for transform in dataset["coordinateTransformations"]:
            if transform["type"] == "scale":
                transform["scale"][t_index] = t_scale
    attrs["multiscales"] = [multiscales]
    root.attrs.update(attrs)


def test_a_scaled_time_axis_reaches_the_viewer_and_the_preview(tiles_on_disk):
    """Views and the fused preview must sit on the same time axis.

    Neuroglancer places every layer by the ratio between the time scale its
    store declares and the one the state names.  Views are streamed from the
    original stores, so the state has to name their time scale; the preview is
    served virtually, so its store has to declare the same one.  Any
    disagreement stretches a layer along `t`, and the app's time slider - which
    addresses timepoints by frame - stops landing on the frame it asks for.
    """
    for url in tiles_on_disk:
        _calibrate_time_axis(url, 5.0)

    session = Session()
    session.load(tiles_on_disk)
    preview = session.fuse_preview(FusionOptions())

    state = session.neuroglancer_state(
        transform_key=si_utils.DEFAULT_TRANSFORM_KEY,
        preview_route=preview["route"],
    )

    assert state["dimensions"]["t"] == [5.0, "s"]
    for layer in state["layers"]:
        transform = layer["source"].get("transform")
        if transform:
            assert transform["outputDimensions"]["t"] == [5.0, "s"]

    # The preview layer carries no transform, so it is its virtual store that
    # has to agree with the state.
    multiscales = session.ensure_route(preview["route"]).root_zattrs()[
        "multiscales"
    ][0]
    t_index = [axis["name"] for axis in multiscales["axes"]].index("t")
    assert multiscales["axes"][t_index]["unit"] == "second"
    for dataset in multiscales["datasets"]:
        scale = next(
            transform
            for transform in dataset["coordinateTransformations"]
            if transform["type"] == "scale"
        )
        assert scale["scale"][t_index] == 5.0


def test_views_served_virtually_keep_the_time_scale_of_their_stores(
    tiles_on_disk,
):
    """Switching a view to a virtual route must not move it along `t`."""
    for url in tiles_on_disk:
        _calibrate_time_axis(url, 5.0)

    session = Session()
    session.load(tiles_on_disk)

    state = session.neuroglancer_state(
        transform_key=si_utils.DEFAULT_TRANSFORM_KEY,
        serve_views="virtual",
    )
    assert state["dimensions"]["t"] == [5.0, "s"]

    route = session.view_route(0)
    multiscales = session.ensure_route(route).root_zattrs()["multiscales"][0]
    t_index = [axis["name"] for axis in multiscales["axes"]].index("t")
    scale = multiscales["datasets"][0]["coordinateTransformations"][0]
    assert scale["scale"][t_index] == 5.0
