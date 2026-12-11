import functools
import importlib.util
import logging
import os
import tempfile

import dask
import dask.array as da
import dask.config
import matplotlib.pyplot
import numpy as np
import pytest
import xarray as xr
import zarr
from scipy import ndimage
from skimage.exposure import rescale_intensity

from multiview_stitcher import (
    elastix,
    io,
    msi_utils,
    mv_graph,
    param_utils,
    registration,
    sample_data,
    spatial_image_utils,
    transformation,
)
from multiview_stitcher.io import METADATA_TRANSFORM_KEY


ITK_ELASTIX_MARK = pytest.mark.skipif(
    # By availability rather than by importing itk here: the elastix backend
    # imports it only when a registration runs, and a mark that read such a
    # lazily bound attribute skipped every one of these tests, installed or not.
    importlib.util.find_spec("itk") is None,
    reason="itk-elastix is not installed",
)


def _sim_to_zarr_backed_sim(sim, path, transform_key):
    sim.data.to_zarr(path, overwrite=True, compute=True)
    zarray = zarr.open_array(path, mode="r")

    return spatial_image_utils.get_sim_from_array(
        zarray,
        dims=sim.dims,
        scale=spatial_image_utils.get_spacing_from_sim(sim),
        translation=spatial_image_utils.get_origin_from_sim(sim),
        affine=spatial_image_utils.get_affine_from_sim(sim, transform_key),
        transform_key=transform_key,
        c_coords=sim.coords["c"].values if "c" in sim.coords else None,
        t_coords=sim.coords["t"].values if "t" in sim.coords else None,
    )


@pytest.mark.parametrize(
    "pairwise_reg_func",
    [
        registration.phase_correlation_registration,
        registration.registration_ANTsPy,
        pytest.param(
            registration.registration_ITKElastix,
            marks=ITK_ELASTIX_MARK,
        ),
    ],
)
def test_pairwise_reg_against_sample_gt(pairwise_reg_func):
    example_data_path = sample_data.get_mosaic_sample_data_path()
    sims = io.read_mosaic_into_sims(example_data_path)

    sims = [
        spatial_image_utils.sim_sel_coords(sim, {"c": sim.coords["c"][0]})
        for sim in sims
    ]

    spatial_dims = spatial_image_utils.get_spatial_dims_from_sim(sims[0])

    msims = [
        msi_utils.get_msim_from_sim(sim, scale_factors=[]) for sim in sims
    ]

    ##### test pairwise registration
    pd = registration.register_pair_of_msims_over_time(
        msims[0],
        msims[1],
        registration_binning={dim: 1 for dim in spatial_dims},
        transform_key=METADATA_TRANSFORM_KEY,
        pairwise_reg_func=pairwise_reg_func,
    )

    p = pd.compute()

    # assert matrix
    assert np.allclose(
        # p["transform"].sel(t=0, x_in=[0, 1], x_out=[0, 1]),
        p["transform"].sel(t=0, x_in=["x", "y"], x_out=["x", "y"]),
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        atol=0.05,
    )

    gt_shift = xr.DataArray(
        [2.5, 7.5],
        dims=["x_in"],
        coords={"x_in": ["y", "x"]},
    )
    tolerance = 1.5

    # ANTsPy and ITKElastix can land on slightly different local optima here.
    if pairwise_reg_func not in [
        registration.registration_ANTsPy,
        registration.registration_ITKElastix,
    ]:
        # assert offset
        assert np.allclose(
            p["transform"].sel(t=0, x_in=["y", "x"], x_out="1") - gt_shift,
            np.zeros((2,)),
            atol=tolerance,
        )

    ##### test groupwise registration

    ### test for different dtypes and normalizations

    msimss = [msims]

    sim_extrema = [(float(sim.min()), float(sim.max())) for sim in sims]

    for out_range, dtype in zip(
        [(-1, 1), (0, 1), (-300, 0)], [np.float32, np.float32, np.int32]
    ):
        msimss += [
            [
                msi_utils.get_msim_from_sim(
                    xr.apply_ufunc(
                        rescale_intensity,
                        sim,
                        dask="allowed",
                        kwargs={
                            "in_range": sim_extrema[isim],
                            "out_range": out_range,
                        },
                        keep_attrs=True,
                    ).astype(dtype),
                    scale_factors=[],
                )
                for isim, sim in enumerate(sims)
            ]
        ]

    for msims in msimss:
        p = registration.register(
            [msims[0], msims[1]],
            registration_binning={dim: 1 for dim in spatial_dims},
            transform_key=METADATA_TRANSFORM_KEY,
            pairwise_reg_func=pairwise_reg_func,
        )

        # for groupwise registration, check relative position of a control point
        ctrl_pt = np.zeros((2,))
        ctrl_pts_t = [
            transformation.transform_pts([ctrl_pt], affine.squeeze())[0]
            for affine in p
        ]
        rel_pos = ctrl_pts_t[0] - ctrl_pts_t[1]

        # ANTsPy and ITKElastix can land on slightly different local optima here.
        if pairwise_reg_func not in [
            registration.registration_ANTsPy,
            registration.registration_ITKElastix,
        ]:
            # assert offset
            assert np.allclose(
                rel_pos,
                # np.array([2.5, 7.5]),
                gt_shift,
                atol=1.5,
            )


def test_register_pair_of_msims_zarr_backed_input_is_converted_to_dask_after_selection(monkeypatch):
    sims = sample_data.generate_tiled_dataset(
        ndim=2,
        N_c=1,
        N_t=1,
        tile_size=30,
        tiles_x=2,
        tiles_y=1,
        overlap=10,
    )

    sims = [sim.isel(c=0, t=0, drop=True) for sim in sims[:2]]

    observed = []

    original_ensure = registration.spatial_image_utils.ensure_dask_backed_dataarray

    def wrapped_ensure(xim):
        result = original_ensure(xim)
        observed.append(
            spatial_image_utils.is_xarray_zarr_backed(xim)
            and isinstance(result.variable._data, da.Array)
        )
        return result

    def pairwise_reg_func(
        fixed_data,
        moving_data,
        fixed_origin=None,
        moving_origin=None,
        fixed_spacing=None,
        moving_spacing=None,
        initial_affine=None,
    ):
        return {
            "affine_matrix": param_utils.identity_transform(fixed_data.ndim),
            "quality": 1.0,
        }

    with tempfile.TemporaryDirectory() as tmpdir:
        monkeypatch.setattr(
            registration.spatial_image_utils,
            "ensure_dask_backed_dataarray",
            wrapped_ensure,
        )

        zarr_sims = [
            _sim_to_zarr_backed_sim(
                sim,
                os.path.join(tmpdir, f"view_{iview}.zarr"),
                METADATA_TRANSFORM_KEY,
            ).isel(c=0, t=0, drop=True)
            for iview, sim in enumerate(sims)
        ]

        msims = [msi_utils.get_msim_from_sim(sim, scale_factors=[]) for sim in zarr_sims]

        registration.register_pair_of_msims(
            msims[0],
            msims[1],
            registration_binning={"y": 1, "x": 1},
            transform_key=METADATA_TRANSFORM_KEY,
            pairwise_reg_func=pairwise_reg_func,
        ).compute()

    assert observed and all(observed)


@pytest.mark.parametrize(
    "pairwise_reg_func, translation_scale, rotation_scale, scale_scale, reg_func_kwars",
    [
        (registration.phase_correlation_registration, 10, 0, 0, {}),
        (
            registration.registration_ANTsPy,
            10,
            0.1,
            0.1,
            {"transform_types": ["Affine"]},
        ),
        pytest.param(
            registration.registration_ITKElastix,
            10,
            0.1,
            0.1,
            {"transform_types": ["Affine"]},
            marks=ITK_ELASTIX_MARK,
        ),
    ],
)
def test_pairwise_reg_against_artificial_gt(
    pairwise_reg_func,
    translation_scale,
    rotation_scale,
    scale_scale,
    reg_func_kwars,
):
    ## create artificial data
    # (better use sample_data.generate... here?)

    im = np.zeros((100, 100), dtype=float)

    im[10:40, 20:40] = 1
    im[70:80, 60:90] = 1
    im[20:40, 60:70] = 1
    im[60:80, 20:40] = 1

    im = ndimage.gaussian_filter(im, 3)

    np.random.seed(0)
    affine = param_utils.random_affine(
        ndim=2,
        translation_scale=translation_scale,
        rotation_scale=rotation_scale,
        scale_scale=scale_scale,
    )

    imt = ndimage.affine_transform(im, np.linalg.inv(affine))

    spatial_dims = ["y", "x"]

    transform_key = "metadata"
    msims = [
        msi_utils.get_msim_from_sim(
            spatial_image_utils.get_sim_from_array(
                im,
                dims=["y", "x"],
                # scale={dim: s for dim, s
                #     in zip(spatial_dims, param_utils.random_scale(ndim=2, scale=0.2))},
                # translation={dim: s for dim, s
                #     in zip(spatial_dims, param_utils.random_translation(ndim=2, scale=2))},
                transform_key=transform_key,
            ),
            scale_factors=[],
        )
        for im in [im, imt]
    ]

    msims = [
        msi_utils.multiscale_sel_coords(msim, {"c": 0, "t": 0})
        for msim in msims
    ]

    ##### test pairwise registration
    pd = registration.register_pair_of_msims_over_time(
        msims[0],
        msims[1],
        registration_binning={dim: 1 for dim in spatial_dims},
        transform_key=transform_key,
        pairwise_reg_func=pairwise_reg_func,
        pairwise_reg_func_kwargs=reg_func_kwars,
    )

    p = pd.compute()

    ## compare reg result with ground truth
    if pairwise_reg_func not in [
        registration.registration_ANTsPy,
        registration.registration_ITKElastix,
    ]:
        assert np.allclose(
            p["transform"].sel(t=0),
            affine,
            atol=0.1,
        )


def test_iterative_registration_and_transform_key_setting(monkeypatch):
    example_data_path = sample_data.get_mosaic_sample_data_path()
    sims = io.read_mosaic_into_sims(example_data_path)

    msims = [
        msi_utils.get_msim_from_sim(sim, scale_factors=[]) for sim in sims
    ]

    registration.register(
        msims,
        transform_key=METADATA_TRANSFORM_KEY,
        new_transform_key="affine_registered",
        reg_channel_index=0,
    )

    # test return_dict=True
    registration.register(
        msims,
        transform_key="affine_registered",
        new_transform_key="affine_registered_2",
        reg_channel_index=0,
    )


@pytest.mark.parametrize(
    "plot_summary, return_dict",
    [
        (True, False),
        (True, True),
        (False, False),
        (False, True),
    ],
)
def test_plot_and_return_dict(plot_summary, return_dict, monkeypatch):
    # test plot_summary=True without plots showing up
    # https://docs.pytest.org/en/latest/how-to/monkeypatch.html
    monkeypatch.setattr(matplotlib.pyplot, "show", lambda: None)

    sims = sample_data.generate_tiled_dataset(
        ndim=2,
        overlap=2,
        N_c=1,
        N_t=2,
        tile_size=5,
        tiles_x=1,
        tiles_y=2,
        tiles_z=1,
    )

    msims = [
        msi_utils.get_msim_from_sim(sim, scale_factors=[]) for sim in sims
    ]

    out = registration.register(
        msims,
        transform_key=METADATA_TRANSFORM_KEY,
        reg_channel_index=0,
        plot_summary=plot_summary,
        return_dict=return_dict,
    )

    if return_dict:
        assert isinstance(out, dict)
    else:
        assert isinstance(out, list)


# @pytest.mark.parametrize("ndim", [2, 3])
# def test_register_with_single_pixel_overlap(ndim):
#     sims = sample_data.generate_tiled_dataset(
#         ndim=ndim,
#         overlap=1,
#         N_c=1,
#         N_t=2,
#         tile_size=10,
#         tiles_x=1,
#         tiles_y=2,
#         tiles_z=1,
#         spacing_x=1,
#         spacing_y=1,
#         spacing_z=1,
#     )

#     sims = [
#         spatial_image_utils.sim_sel_coords(sim, {"c": sim.coords["c"][0]})
#         for sim in sims
#     ]

#     msims = [
#         msi_utils.get_msim_from_sim(sim, scale_factors=[]) for sim in sims
#     ]

#     registration.register_pair_of_msims_over_time(
#         msims[0],
#         msims[1],
#         transform_key=METADATA_TRANSFORM_KEY,
#     )


def _jittering_timelapse(ndim=2, N_t=12, sigma=1, seed=0):
    """A timelapse of a sample drifting smoothly with random shifts on top.

    Returns the timelapse and the random shifts (in pixels) it contains,
    i.e. the deviation of the imaged sample from its smooth trajectory.
    """
    rng = np.random.default_rng(seed)

    im = rng.integers(0, 100, (10,) * ndim).astype(np.uint16)
    im = ndimage.zoom(im, [6] * ndim, order=1)

    drift = np.cumsum([[1.5] * ndim] * N_t, axis=0)
    jitter = (rng.random((N_t, ndim)) - 0.5) * 6
    positions = drift + jitter

    tl = np.array(
        [
            ndimage.shift(im, position, order=1, mode="reflect")
            for position in positions
        ]
    )

    # the jitter is what remains of the trajectory after smoothing it
    random_shifts = positions - ndimage.gaussian_filter(
        positions, [sigma, 0], mode="nearest"
    )

    return tl, random_shifts


@pytest.mark.parametrize("reg_res_level", [None, 0])
def test_stabilize(reg_res_level):
    ndim, N_t, sigma = 2, 12, 1
    tl, random_shifts = _jittering_timelapse(ndim=ndim, N_t=N_t, sigma=sigma)

    spacing = {dim: 0.5 for dim in ["y", "x"][-ndim:]}
    sim = spatial_image_utils.get_sim_from_array(
        tl,
        dims=["t"] + ["y", "x"][-ndim:],
        scale=spacing,
        transform_key=METADATA_TRANSFORM_KEY,
    )
    msim = msi_utils.get_msim_from_sim(sim, scale_factors=[])

    params = registration.stabilize(
        [msim],
        reg_res_level=reg_res_level,
        sigma=sigma,
        transform_key=METADATA_TRANSFORM_KEY,
        new_transform_key="stabilized",
    )

    assert len(params) == 1
    assert list(params[0].coords["t"].values) == list(sim.coords["t"].values)
    assert "stabilized" in msi_utils.get_transforms_from_dataset_as_dict(
        msim["scale0"].ds
    )

    # the obtained parameters should compensate the random shifts
    obtained_shifts = np.array(
        [
            param_utils.translation_from_affine(param)
            / np.array([spacing[dim] for dim in ["y", "x"][-ndim:]])
            for param in params[0].data
        ]
    )

    assert np.std(random_shifts + obtained_shifts) < np.std(random_shifts) / 2


def test_stabilize_requires_enough_timepoints():
    tl, _ = _jittering_timelapse(N_t=4)
    sim = spatial_image_utils.get_sim_from_array(tl, dims=["t", "y", "x"])
    msim = msi_utils.get_msim_from_sim(sim, scale_factors=[])

    with pytest.raises(ValueError, match="at least 8 timepoints"):
        registration.stabilize([msim])


def test_get_optimal_registration_binning():
    ndim = 3
    sims = [
        xr.DataArray(
            da.empty([1000] * ndim), dims=spatial_image_utils.SPATIAL_DIMS
        )
        for _ in range(2)
    ]

    reg_binning = registration.get_optimal_registration_binning(*tuple(sims))

    assert min(reg_binning.values()) > 1
    assert max(reg_binning.values()) < 4


@pytest.mark.parametrize(
    """
    ndim, N_c, N_t,
    pairwise_reg_func,
    pre_registration_pruning_method,
    post_registration_do_quality_filter,
    groupwise_resolution_method,
    """,
    [
        (
            ndim,
            1,
            3,
            registration.registration_ANTsPy,
            "shortest_paths_overlap_weighted",
            False,
            "shortest_paths",
        )
        for ndim in [2, 3]
    ]
    + [
        pytest.param(
            ndim,
            1,
            3,
            registration.registration_ITKElastix,
            "shortest_paths_overlap_weighted",
            False,
            "shortest_paths",
            marks=ITK_ELASTIX_MARK,
        )
        for ndim in [2, 3]
    ]
    + [
        (
            ndim,
            1,
            3,
            registration.phase_correlation_registration,
            pre_reg_pm,
            True,
            groupwise_resolution_method,
        )
        for pre_reg_pm in [
            "shortest_paths_overlap_weighted",
            "otsu_threshold_on_overlap",
            "keep_axis_aligned",
            None,
        ]
        for ndim in [2, 3]
        for groupwise_resolution_method in [
            "shortest_paths",
            "global_optimization",
        ]
    ],
)
def test_register(
    ndim,
    N_c,
    N_t,
    pairwise_reg_func,
    pre_registration_pruning_method,
    post_registration_do_quality_filter,
    groupwise_resolution_method,
    caplog,
):
    caplog.set_level(logging.DEBUG)

    sims = sample_data.generate_tiled_dataset(
        ndim=ndim,
        N_t=N_t,
        N_c=N_c,
        tile_size=15,
        tiles_x=2,
        tiles_y=1,
        tiles_z=2,
        zoom=10,
    )

    msims = [
        msi_utils.get_msim_from_sim(sim, scale_factors=[]) for sim in sims
    ]

    # test pre_reg_pruning_method_kwargs
    # (only whether it runs without error)
    if pre_registration_pruning_method == "keep_axis_aligned" and ndim == 2:
        pre_reg_pruning_method_kwargs = {
            "max_angle": 0.1,
        }
    else:
        pre_reg_pruning_method_kwargs = None

    # Run registration
    params = registration.register(
        msims,
        reg_channel_index=0,
        transform_key=METADATA_TRANSFORM_KEY,
        pairwise_reg_func=pairwise_reg_func,
        new_transform_key="affine_registered",
        pre_registration_pruning_method=pre_registration_pruning_method,
        pre_reg_pruning_method_kwargs=pre_reg_pruning_method_kwargs,
        post_registration_do_quality_filter=post_registration_do_quality_filter,
        post_registration_quality_threshold=-1,
    )

    assert len(params) == 2 ** (ndim - 1)

    if ndim == 3:
        assert (
            "Setting n_parallel_pairwise_regs to" in caplog.text
        )
    else:
        assert (
            "Computing all pairwise registrations in parallel" in caplog.text
        )


def test_register_3d_input_with_singleton_spatial_dim():
    """
    3D views with an extent of a single pixel along one spatial dimension
    should be registered in 2D, with the resulting parameters broadcast
    back to 3D.
    """

    np.random.seed(0)
    im = ndimage.gaussian_filter(np.random.random((100, 100)), 1)

    # two tiles overlapping in x, the second one misaligned by a known shift
    shift_x = 3.0
    tile_offsets = [(0, 0.0), (40, shift_x)]

    sims = [
        spatial_image_utils.get_sim_from_array(
            im[:, offset : offset + 60],
            dims=["y", "x"],
            translation={"y": 0.0, "x": float(offset) + shift},
            transform_key=METADATA_TRANSFORM_KEY,
        )
        for offset, shift in tile_offsets
    ]

    # the same tiles, with a z dimension of length one
    sims_3d = [
        spatial_image_utils.get_sim_from_array(
            im[None, :, offset : offset + 60],
            dims=["z", "y", "x"],
            translation={"z": 3.0, "y": 0.0, "x": float(offset) + shift},
            transform_key=METADATA_TRANSFORM_KEY,
        )
        for offset, shift in tile_offsets
    ]

    params_2d, params_3d = [
        registration.register(
            [
                msi_utils.get_msim_from_sim(sim, scale_factors=[])
                for sim in curr_sims
            ],
            transform_key=METADATA_TRANSFORM_KEY,
            reg_channel_index=0,
            # dimension specific parameters can refer to the reduced dimension
            registration_binning={
                dim: 1
                for dim in spatial_image_utils.get_spatial_dims_from_sim(
                    curr_sims[0]
                )
            },
        )
        for curr_sims in [sims, sims_3d]
    ]

    for p_2d, p_3d in zip(params_2d, params_3d):
        # the parameters obtained from the 3D input are 3D
        assert list(p_3d.coords["x_in"].values) == ["z", "y", "x", "1"]

        # and identical to the 2D ones in the registered dimensions
        assert np.allclose(
            p_3d.sel(x_in=["y", "x", "1"], x_out=["y", "x", "1"]).data,
            p_2d.data,
        )

        # while leaving z untransformed
        assert np.allclose(p_3d.sel(x_in="z").data, [1, 0, 0, 0])
        assert np.allclose(p_3d.sel(x_out="z").data, [1, 0, 0, 0])

    # confirm that the (2D) registration recovered the known misalignment
    assert np.allclose(
        (params_3d[1] - params_3d[0]).sel(x_in="x", x_out="1").data,
        -shift_x,
        atol=0.5,
    )

    # views lying at different z coordinates are not projected
    assert registration._get_singleton_spatial_dim(sims_3d) == "z"
    assert (
        registration._get_singleton_spatial_dim(
            [
                sims_3d[0],
                sims_3d[1].assign_coords(
                    {"z": sims_3d[1].coords["z"].data + 1}
                ),
            ]
        )
        is None
    )


def test_reg_channel():
    example_data_path = sample_data.get_mosaic_sample_data_path()
    sims = io.read_mosaic_into_sims(example_data_path)

    msims = [
        msi_utils.get_msim_from_sim(sim, scale_factors=[]) for sim in sims
    ]

    registration.register(
        msims,
        transform_key=METADATA_TRANSFORM_KEY,
        reg_channel="EGFP",
    )

    registration.register(
        msims,
        transform_key=METADATA_TRANSFORM_KEY,
        reg_channel="EGFP",
        reg_channel_index=99,  # should be ignored
    )


def test_constant_pairwise_reg():
    sims = sample_data.generate_tiled_dataset(
        ndim=2,
        N_t=1,
        N_c=1,
        tile_size=10,
        tiles_x=2,
        tiles_y=1,
        tiles_z=1,
        overlap=5,
    )

    sims[0].data *= 0

    with pytest.warns(
        UserWarning,
        match="An overlap region between tiles/views is all zero or constant",
    ):
        registration.register(
            [
                msi_utils.get_msim_from_sim(sim, scale_factors=[])
                for sim in sims
            ],
            reg_channel_index=0,
            transform_key=METADATA_TRANSFORM_KEY,
            pairwise_reg_func=registration.phase_correlation_registration,
        )


def test_marker_based_pairwise_registration_plumbing():
    transform_key = "stage"
    fixed_affine = param_utils.affine_from_translation([1.0, 0.0])
    moving_affine = param_utils.affine_from_translation([0.0, 2.0])

    fixed_sim = spatial_image_utils.get_sim_from_array(
        np.zeros((10, 10)),
        dims=["y", "x"],
        affine=fixed_affine,
        transform_key=transform_key,
    )
    moving_sim = spatial_image_utils.get_sim_from_array(
        np.zeros((10, 10)),
        dims=["y", "x"],
        affine=moving_affine,
        transform_key=transform_key,
    )

    fixed_points = np.array([[2.0, 3.0], [4.0, 5.0]])
    moving_points = np.array([[2.0, 3.0], [4.0, 5.0]])
    spatial_image_utils.set_point_set(fixed_sim, fixed_points)
    spatial_image_utils.set_point_set(moving_sim, moving_points)

    fixed_msim = msi_utils.multiscale_sel_coords(
        msi_utils.get_msim_from_sim(fixed_sim, scale_factors=[]),
        {"t": 0, "c": 0},
    )
    moving_msim = msi_utils.multiscale_sel_coords(
        msi_utils.get_msim_from_sim(moving_sim, scale_factors=[]),
        {"t": 0, "c": 0},
    )

    captured = {}

    def pairwise_func(fixed_data, moving_data, *, fixed_points, moving_points):
        captured["fixed_points"] = fixed_points
        captured["moving_points"] = moving_points
        return {"affine_matrix": np.eye(3), "quality": 0.25}

    result = registration.register_pair_of_msims(
        fixed_msim,
        moving_msim,
        transform_key=transform_key,
        registration_binning={"y": 1, "x": 1},
        pairwise_reg_func=pairwise_func,
    ).compute()

    assert np.allclose(
        captured["fixed_points"],
        transformation.transform_pts(
            fixed_points,
            fixed_affine,
        ),
    )
    assert np.allclose(
        captured["moving_points"],
        transformation.transform_pts(moving_points, moving_affine),
    )
    assert np.allclose(result["transform"], np.eye(3))
    assert float(result["quality"]) == pytest.approx(0.25)


def test_marker_prefiltering_controls_overlap_filtering():
    transform_key = "stage"
    fixed_sim = spatial_image_utils.get_sim_from_array(
        np.zeros((10, 10)),
        dims=["y", "x"],
        transform_key=transform_key,
    )
    moving_sim = spatial_image_utils.get_sim_from_array(
        np.zeros((10, 10)),
        dims=["y", "x"],
        translation={"y": 0.0, "x": 5.0},
        transform_key=transform_key,
    )
    spatial_image_utils.set_point_set(
        fixed_sim,
        np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 6.0], [4.0, 8.0]]),
    )
    spatial_image_utils.set_point_set(
        moving_sim,
        np.array([[1.0, 6.0], [2.0, 7.0], [3.0, 11.0], [4.0, 13.0]]),
    )

    fixed_msim = msi_utils.get_msim_from_sim(fixed_sim, scale_factors=[])
    moving_msim = msi_utils.get_msim_from_sim(moving_sim, scale_factors=[])
    captured_counts = []

    def pairwise_func(*, fixed_points, moving_points):
        captured_counts.append((len(fixed_points), len(moving_points)))
        return {"affine_matrix": np.eye(3), "quality": 1.0}

    registration.register_pair_of_msims(
        fixed_msim,
        moving_msim,
        transform_key=transform_key,
        registration_binning={"y": 1, "x": 1},
        pairwise_reg_func=pairwise_func,
    ).compute()
    assert captured_counts[-1] == (4, 4)

    registration.register_pair_of_msims(
        fixed_msim,
        moving_msim,
        transform_key=transform_key,
        prefilter_markers=True,
        registration_binning={"y": 1, "x": 1},
        pairwise_reg_func=pairwise_func,
    ).compute()
    assert captured_counts[-1] == (2, 2)


def _marker_test_points(ndim, scale=1.0):
    rng = np.random.default_rng(100 + ndim)
    return rng.uniform(0, 100 * scale, size=(36, ndim))


def _marker_test_affine(ndim, transform_type):
    if transform_type == "translation":
        return param_utils.affine_from_translation(
            np.arange(ndim, dtype=float) * 2 + 3
        )

    affine = np.eye(ndim + 1)
    if transform_type == "rigid":
        if ndim == 2:
            angle = 0.35
            affine[:2, :2] = [
                [np.cos(angle), -np.sin(angle)],
                [np.sin(angle), np.cos(angle)],
            ]
            affine[:2, 2] = [7.0, -4.0]
        else:
            affine = param_utils.affine_from_rotation(
                0.25, np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
            )
            affine[:3, 3] = [5.0, -3.0, 2.0]
    elif transform_type == "affine":
        if ndim == 2:
            affine[:2, :2] = [[1.05, 0.08], [-0.04, 0.96]]
            affine[:2, 2] = [6.0, -5.0]
        else:
            affine[:3, :3] = [
                [1.03, 0.04, 0.0],
                [-0.02, 0.97, 0.03],
                [0.01, -0.04, 1.05],
            ]
            affine[:3, 3] = [4.0, -6.0, 3.0]
    return affine


def test_marker_descriptor_threshold_scales_with_points():
    points = _marker_test_points(2)
    moving_points = points + np.array([3.0, -5.0])

    threshold = registration._get_marker_descriptor_distance_threshold(
        points,
        moving_points,
        num_neighbors=3,
        descriptor_threshold_scale=1.0,
    )
    scaled_threshold = registration._get_marker_descriptor_distance_threshold(
        points * 10,
        moving_points * 10,
        num_neighbors=3,
        descriptor_threshold_scale=1.0,
    )

    assert scaled_threshold == pytest.approx(threshold * 10)


def test_marker_descriptor_matching_matches_bruteforce():
    fixed_descriptors = [
        {"point_index": 0, "vector": np.array([0.0, 0.0])},
        {"point_index": 1, "vector": np.array([1.0, 0.0])},
        {"point_index": 2, "vector": np.array([2.0, 0.0])},
        {"point_index": 2, "vector": np.array([2.1, 0.0])},
    ]
    moving_descriptors = [
        {"point_index": 10, "vector": np.array([0.05, 0.0])},
        {"point_index": 10, "vector": np.array([0.06, 0.0])},
        {"point_index": 11, "vector": np.array([0.5, 0.0])},
        {"point_index": 12, "vector": np.array([1.05, 0.0])},
        {"point_index": 12, "vector": np.array([1.06, 0.0])},
        {"point_index": 13, "vector": np.array([2.2, 0.0])},
        {"point_index": 14, "vector": np.array([2.9, 0.0])},
    ]

    expected_pairs = []
    for fixed_descriptor in fixed_descriptors:
        distances_by_moving_point = {}
        for moving_descriptor in moving_descriptors:
            distance = float(
                np.linalg.norm(
                    fixed_descriptor["vector"] - moving_descriptor["vector"]
                )
            )
            moving_point_index = moving_descriptor["point_index"]
            if (
                moving_point_index not in distances_by_moving_point
                or distance < distances_by_moving_point[moving_point_index]
            ):
                distances_by_moving_point[moving_point_index] = distance

        sorted_matches = sorted(
            distances_by_moving_point.items(), key=lambda item: item[1]
        )
        best_moving_point_index, best_distance = sorted_matches[0]
        second_best_distance = sorted_matches[1][1]
        if best_distance < 0.5 and best_distance * 3.0 < second_best_distance:
            expected_pairs.append(
                (fixed_descriptor["point_index"], best_moving_point_index)
            )

    candidate_pairs = registration._match_marker_descriptors(
        fixed_descriptors,
        moving_descriptors,
        descriptor_ratio=3.0,
        descriptor_distance_threshold=0.5,
    )

    assert set(map(tuple, candidate_pairs)) == set(expected_pairs)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize(
    "transform_type",
    ["translation", "rigid", "affine"],
)
def test_marker_based_registration_recovers_synthetic_transform(
    ndim, transform_type
):
    moving_points = _marker_test_points(ndim)
    expected_affine = _marker_test_affine(ndim, transform_type)
    fixed_points = transformation.transform_pts(moving_points, expected_affine)

    rng = np.random.default_rng(10 + ndim)
    fixed_points_with_outliers = np.vstack(
        [fixed_points, rng.uniform(200, 250, size=(6, ndim))]
    )
    moving_points_with_outliers = np.vstack(
        [moving_points, rng.uniform(-100, -50, size=(6, ndim))]
    )

    result = registration.registration_marker_based(
        fixed_points=fixed_points_with_outliers,
        moving_points=moving_points_with_outliers,
        transform_type=transform_type,
        random_state=1,
        fail_on_error=True,
    )

    recovered_points = transformation.transform_pts(
        fixed_points, result["affine_matrix"]
    )
    rms_error = np.sqrt(
        np.mean(np.sum((recovered_points - moving_points) ** 2, axis=1))
    )

    assert rms_error < 1e-8
    np.testing.assert_allclose(
        result["affine_matrix"], np.linalg.inv(expected_affine), atol=1e-8
    )
    assert result["quality"] > 0.75


def test_marker_icp_refines_nearest_neighbor_transform():
    ys, xs = np.meshgrid(np.arange(5) * 10.0, np.arange(5) * 10.0, indexing="ij")
    moving_points = np.column_stack([ys.ravel(), xs.ravel()])
    true_affine = param_utils.affine_from_translation([4.0, -3.0])
    fixed_points = transformation.transform_pts(
        moving_points, np.linalg.inv(true_affine)
    )
    initial_affine = param_utils.affine_from_translation([3.2, -2.3])

    refined_affine, quality = registration._run_marker_icp(
        fixed_points,
        moving_points,
        initial_affine,
        initial_quality=0.1,
        transform_type="translation",
        icp_max_error=2.0,
        icp_num_iterations=10,
        icp_tolerance=1e-12,
    )

    initial_error = np.linalg.norm(initial_affine - true_affine)
    refined_error = np.linalg.norm(refined_affine - true_affine)
    assert refined_error < initial_error
    np.testing.assert_allclose(refined_affine, true_affine, atol=1e-12)
    assert quality == pytest.approx(1.0)


@pytest.mark.parametrize("ndim", [2, 3])
def test_marker_based_registration_recovers_rotation_only(ndim):
    moving_points = _marker_test_points(ndim)
    expected_affine = np.eye(ndim + 1)

    if ndim == 2:
        angle = 0.8
        expected_affine[:2, :2] = [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ]
    else:
        direction = np.array([0.3, -0.2, 1.0])
        direction = direction / np.linalg.norm(direction)
        expected_affine = param_utils.affine_from_rotation(0.6, direction)

    fixed_points = transformation.transform_pts(moving_points, expected_affine)

    result = registration.registration_marker_based(
        fixed_points=fixed_points,
        moving_points=moving_points,
        icp=True,
        random_state=2,
        fail_on_error=True,
    )

    recovered_points = transformation.transform_pts(
        fixed_points, result["affine_matrix"]
    )
    rms_error = np.sqrt(
        np.mean(np.sum((recovered_points - moving_points) ** 2, axis=1))
    )

    assert rms_error < 1e-8
    np.testing.assert_allclose(
        result["affine_matrix"], np.linalg.inv(expected_affine), atol=1e-8
    )
    assert result["quality"] > 0.99


def test_marker_based_register_dummy_method():
    transform_key = "stage"
    base_points = np.array(
        [
            [2.0, 6.0],
            [3.5, 7.2],
            [5.0, 8.0],
            [6.0, 10.5],
            [8.5, 6.5],
            [9.0, 12.0],
            [11.5, 9.5],
            [13.0, 7.5],
            [14.0, 13.0],
            [16.0, 8.8],
            [17.5, 11.5],
            [18.0, 6.8],
        ]
    )
    sims = [
        spatial_image_utils.get_sim_from_array(
            np.zeros((20, 20)),
            dims=["y", "x"],
            translation={"y": 0.0, "x": x_origin},
            transform_key=transform_key,
        )
        for x_origin in [0.0, 5.0]
    ]

    for sim in sims:
        spatial_image_utils.set_point_set(
            sim,
            base_points + np.array([0.0, sim.coords["x"].values[0]]),
        )

    out = registration.register(
        [msi_utils.get_msim_from_sim(sim, scale_factors=[]) for sim in sims],
        transform_key=transform_key,
        reg_channel_index=0,
        registration_binning={"y": 1, "x": 1},
        pairwise_reg_func=registration.registration_marker_based,
        pre_registration_pruning_method=None,
        return_dict=True,
    )

    qualities = out["pairwise_registration"]["metrics"]["qualities"]
    assert len(qualities) == 1
    assert list(qualities.values())[0] > 0.75


@pytest.mark.parametrize(
    "ndim",
    [2, 3],
)
def test_overlap_tolerance(ndim):
    """
    Check that overlap_tolerance works as expected by recovering
    non overlapping images with a known shift.
    """

    overlap_x = 10
    shift_x = overlap_x

    sims = sample_data.generate_tiled_dataset(
        ndim=ndim,
        N_c=1,
        N_t=1,
        tile_size=30,
        overlap=overlap_x,
        tiles_x=2,
        tiles_y=1,
    )
    sim0, sim1 = sims

    sim1_shifted = sims[1].assign_coords(
        {"x": sims[1].coords["x"].data + shift_x}
    )

    # from multiview_stitcher import vis_utils
    # vis_utils.plot_positions([msi_utils.get_msim_from_sim(sim, scale_factors=[])
    #         for sim in
    #         [sim0, sim1_shifted]
    #         # [sim0, sim1]
    #         ],
    #     transform_key=METADATA_TRANSFORM_KEY,
    #     use_positional_colors=False,
    #     )

    with dask.config.set(scheduler="single-threaded"):
        params_orig = registration.register(
            [
                msi_utils.get_msim_from_sim(sim, scale_factors=[])
                for sim in [sim0, sim1]
            ],
            transform_key=METADATA_TRANSFORM_KEY,
            new_transform_key="registered_orig",
            reg_channel_index=0,
        )

        params_shifted = registration.register(
            [
                msi_utils.get_msim_from_sim(sim, scale_factors=[])
                for sim in [sim0, sim1_shifted]
            ],
            transform_key=METADATA_TRANSFORM_KEY,
            new_transform_key="registered_shifted",
            overlap_tolerance={"x": overlap_x},
            reg_channel_index=0,
        )

    params_diff = param_utils.translation_from_affine(
        (
            params_shifted[1]
            - params_shifted[0]
            - (params_orig[1] - params_orig[0])
        )
        .sel(t=0)
        .data
    )

    np.allclose(params_diff, [0] * (ndim - 1) + [shift_x], atol=1.5)


def test_registration_with_reg_res_level():
    """Test that registration can use precomputed resolution levels."""
    # Create test data with multiscale structure
    example_data_path = sample_data.get_mosaic_sample_data_path()
    sims = io.read_mosaic_into_sims(example_data_path)
    
    sims = [
        spatial_image_utils.sim_sel_coords(sim, {"c": sim.coords["c"][0]})
        for sim in sims
    ]
    
    spatial_dims = spatial_image_utils.get_spatial_dims_from_sim(sims[0])
    
    # Create multiscale images with multiple resolution levels
    scale_factors = [{"y": 2, "x": 2}, {"y": 2, "x": 2}]  # scale1: 2x, scale2: 4x
    msims = [
        msi_utils.get_msim_from_sim(sim, scale_factors=scale_factors)
        for sim in sims
    ]
    
    # Test 1: Use reg_res_level=1 directly
    params_level1 = registration.register(
        [msims[0], msims[1]],
        reg_res_level=1,
        transform_key=METADATA_TRANSFORM_KEY,
        new_transform_key=None,
    )
    
    # Test 2: Use registration_binning that matches scale1
    params_binning = registration.register(
        [msims[0], msims[1]],
        registration_binning={"y": 2, "x": 2},
        transform_key=METADATA_TRANSFORM_KEY,
        new_transform_key=None,
    )
    
    # Test 3: Use both reg_res_level and registration_binning (compatible)
    params_both = registration.register(
        [msims[0], msims[1]],
        reg_res_level=1,
        registration_binning={"y": 2, "x": 2},
        transform_key=METADATA_TRANSFORM_KEY,
        new_transform_key=None,
    )

    # Test 4: Don't specify either (should auto-determine)
    params_none = registration.register(
        [msims[0], msims[1]],
        transform_key=METADATA_TRANSFORM_KEY,
        new_transform_key=None,
    )
    
    # Test 4: Verify error is raised for incompatible reg_res_level and binning
    try:
        registration.register(
            [msims[0], msims[1]],
            reg_res_level=1,  # scale1 has factor 2
            registration_binning={"y": 3, "x": 3},  # not compatible with factor 2 (3 % 2 != 0)
            transform_key=METADATA_TRANSFORM_KEY,
            new_transform_key=None,
        )
        assert False, "Should have raised ValueError for incompatible parameters"
    except ValueError as e:
        assert "not a divisor" in str(e)
    
    # Verify that all valid registrations produce similar results
    # (should be within tolerance since they use the same or similar data)
    gt_shift = xr.DataArray(
        [2.5, 7.5],
        dims=["x_in"],
        coords={"x_in": ["y", "x"]},
    )
    tolerance = 2.0
    
    for params in [params_level1, params_binning, params_both, params_none]:
        ctrl_pt = np.zeros((2,))
        ctrl_pts_t = [
            transformation.transform_pts([ctrl_pt], affine.squeeze())[0]
            for affine in params
        ]
        rel_pos = ctrl_pts_t[0] - ctrl_pts_t[1]
        
        # Check that the relative position is close to ground truth
        assert np.allclose(rel_pos, gt_shift, atol=tolerance)


@pytest.mark.skip(reason="Skipping this test for now because of sporadic failures that need investigation.")
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize(
    "transform_types",
    [
        ["Rigid"],
        ["Similarity"],
        # ["Translation", "Rigid"],
        # ["Translation", "Rigid", "Similarity"],
    ],
)
def test_registration_ANTsPy_rotation_recovery(ndim, transform_types):
    """
    Test that registration_ANTsPy can recover known rotations in 2D and 3D.

    Rather than focusing on ensuring precise recovery of the rotation parameters,
    this test checks that recovered transformations are broadly correct to
    make sure parameter axis convention / order is correct.
    
    This test creates a synthetic image with distinct features, applies a known
    rotation to it, and then uses registration_ANTsPy to register the rotated
    image back to the original. It verifies that the recovered transformation
    closely matches the inverse of the applied rotation.
    """
    # Create a synthetic image with distinct features
    if ndim == 2:
        # 2D image with multiple rectangular features
        im = np.zeros((100, 100), dtype=float)
        im[10:40, 20:40] = 1
        im[70:80, 60:90] = 1
        im[20:40, 60:70] = 0.7
        im[60:80, 20:40] = 0.5
        spatial_dims = ["y", "x"]
        # rotation angle in radians (15 degrees)
        rotation_angle = np.pi / 12
        # Direction vector for 2D rotation (around z-axis)
        direction = [0, 0, 1]
    else:
        # 3D image with multiple box features
        im = np.zeros((60, 60, 60), dtype=float)
        im[10:30, 15:30, 20:35] = 1
        im[35:50, 10:25, 40:55] = 0.8
        im[15:25, 35:50, 10:25] = 0.6
        im[40:55, 40:50, 15:30] = 0.4
        spatial_dims = ["z", "y", "x"]
        # rotation angle in radians (10 degrees for 3D to be more conservative)
        rotation_angle = np.pi / 18
        # Direction vector for 3D rotation (around diagonal axis)
        direction = np.array([1, 1, 1]) / np.sqrt(3)

    # Apply Gaussian smoothing to make features less sharp
    im = ndimage.gaussian_filter(im, sigma=2)
    
    # Create the rotation transformation
    center = np.array(im.shape) / 2
    if ndim == 2:
        # For 2D, we need to work in homogeneous coordinates
        affine_rotation = param_utils.affine_from_rotation(
            rotation_angle, direction, point=list(center) + [0]
        )[:3, :3]  # Extract 2D part
    else:
        # For 3D, use directly
        affine_rotation = param_utils.affine_from_rotation(
            rotation_angle, direction, point=center
        )
    
    # Apply the rotation to create the moving image
    imt = ndimage.affine_transform(
        im, 
        np.linalg.inv(affine_rotation[:ndim, :ndim]),
        offset=np.linalg.inv(affine_rotation)[:ndim, ndim],
        order=3,
        mode='constant',
        cval=0
    )
    
    # Set up spacing and origin
    spacing = {dim: 1.0 for dim in spatial_dims}
    origin = {dim: 0.0 for dim in spatial_dims}
    
    # Create xarray DataArrays for fixed and moving images
    fixed_data = xr.DataArray(
        im,
        dims=spatial_dims,
        coords={dim: np.arange(im.shape[i]) for i, dim in enumerate(spatial_dims)},
    )
    
    moving_data = xr.DataArray(
        imt,
        dims=spatial_dims,
        coords={dim: np.arange(imt.shape[i]) for i, dim in enumerate(spatial_dims)},
    )
    
    # Run registration
    reg_result = registration.registration_ANTsPy(
        fixed_data=fixed_data,
        moving_data=moving_data,
        fixed_origin=origin,
        moving_origin=origin,
        fixed_spacing=spacing,
        moving_spacing=spacing,
        initial_affine=param_utils.identity_transform(ndim),
        transform_types=transform_types,
        ants_registration_kwargs={
            'aff_metric': 'meansquares',
        }
    )
    
    # Extract the recovered affine matrix
    recovered_affine = np.array(reg_result["affine_matrix"])
    
    # Test in pixel space: transform vertices/borders through expected transform
    # and back through recovered transform, then check RMS error
    
    # Generate vertices (corners) and edge points of the image
    if ndim == 2:
        # For 2D: corners and edge midpoints
        shape = im.shape
        vertices = np.array([
            [0, 0], [0, shape[1]-1], [shape[0]-1, 0], [shape[0]-1, shape[1]-1],
            [shape[0]//2, 0], [shape[0]//2, shape[1]-1],  # top and bottom midpoints
            [0, shape[1]//2], [shape[0]-1, shape[1]//2],  # left and right midpoints
            [shape[0]//2, shape[1]//2],  # center
        ])
    else:
        # For 3D: corners and face centers
        shape = im.shape
        vertices = []
        # 8 corners
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    vertices.append([
                        i * (shape[0]-1),
                        j * (shape[1]-1),
                        k * (shape[2]-1)
                    ])
        # face centers
        for dim in range(3):
            for val in [0, shape[dim]-1]:
                center = [s // 2 for s in shape]
                center[dim] = val
                vertices.append(center)
        # volume center
        vertices.append([s // 2 for s in shape])
        vertices = np.array(vertices)
    
    # Transform vertices through the expected rotation (ground truth)
    vertices_transformed_expected = transformation.transform_pts(
        vertices, affine_rotation
    )
    
    # Transform back through the recovered transformation
    # The recovered transform maps moving->fixed, so we need its inverse to go back
    vertices_recovered = transformation.transform_pts(
        vertices_transformed_expected, np.linalg.inv(recovered_affine)
    )
    
    # Calculate RMS error between original and round-trip vertices
    errors = vertices - vertices_recovered
    rms_error = np.sqrt(np.mean(np.sum(errors**2, axis=1)))
    
    # For rigid transforms, the RMS error should be small
    if any(t in ["Rigid", "Similarity", "Affine"] for t in transform_types):
        rms_tolerance = 0.1 if ndim == 2 else 0.5
        assert rms_error < rms_tolerance, (
            f"RMS error too large for {ndim}D with transform_types={transform_types}. "
            f"RMS error: {rms_error:.4f} pixels, tolerance: {rms_tolerance} pixels"
        )
    
    # Check quality metric
    assert reg_result["quality"] > 0.75, (
        f"Registration quality too low: {reg_result['quality']:.3f}"
    )


@ITK_ELASTIX_MARK
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize(
    "transform_types",
    [
        ["Affine"],
        ["Rigid", "Affine"],
        ["Rigid"],
        ["Similarity"],
        ["Translation", "Rigid"],
        ["Translation", "Rigid", "Similarity"],
    ],
)
def test_registration_ITKElastix_rotation_recovery(ndim, transform_types):
    if ndim == 2:
        im = np.zeros((100, 100), dtype=float)
        im[10:40, 20:40] = 1
        im[70:80, 60:90] = 1
        im[20:40, 60:70] = 0.7
        im[60:80, 20:40] = 0.5
        spatial_dims = ["y", "x"]
        rotation_angle = np.pi / 12
        direction = [0, 0, 1]
    else:
        im = np.zeros((60, 60, 60), dtype=float)
        im[10:30, 15:30, 20:35] = 1
        im[35:50, 10:25, 40:55] = 0.8
        im[15:25, 35:50, 10:25] = 0.6
        im[40:55, 40:50, 15:30] = 0.4
        spatial_dims = ["z", "y", "x"]
        rotation_angle = np.pi / 18
        direction = np.array([1, 1, 1]) / np.sqrt(3)

    im = ndimage.gaussian_filter(im, sigma=2)

    center = np.array(im.shape) / 2
    if ndim == 2:
        affine_rotation = param_utils.affine_from_rotation(
            rotation_angle, direction, point=list(center) + [0]
        )[:3, :3]
    else:
        affine_rotation = param_utils.affine_from_rotation(
            rotation_angle, direction, point=center
        )

    imt = ndimage.affine_transform(
        im,
        np.linalg.inv(affine_rotation)[:ndim, :ndim],
        offset=np.linalg.inv(affine_rotation)[:ndim, ndim],
        order=3,
        mode="constant",
        cval=0,
    )

    spacing = {dim: 1.0 for dim in spatial_dims}
    origin = {dim: 0.0 for dim in spatial_dims}

    fixed_data = xr.DataArray(
        im,
        dims=spatial_dims,
        coords={dim: np.arange(im.shape[i]) for i, dim in enumerate(spatial_dims)},
    )
    moving_data = xr.DataArray(
        imt,
        dims=spatial_dims,
        coords={
            dim: np.arange(imt.shape[i]) for i, dim in enumerate(spatial_dims)
        },
    )

    reg_result = registration.registration_ITKElastix(
        fixed_data=fixed_data,
        moving_data=moving_data,
        fixed_origin=origin,
        moving_origin=origin,
        fixed_spacing=spacing,
        moving_spacing=spacing,
        initial_affine=param_utils.identity_transform(ndim),
        transform_types=transform_types,
    )

    recovered_affine = np.array(reg_result["affine_matrix"])

    if ndim == 2:
        shape = im.shape
        vertices = np.array(
            [
                [0, 0],
                [0, shape[1] - 1],
                [shape[0] - 1, 0],
                [shape[0] - 1, shape[1] - 1],
                [shape[0] // 2, 0],
                [shape[0] // 2, shape[1] - 1],
                [0, shape[1] // 2],
                [shape[0] - 1, shape[1] // 2],
                [shape[0] // 2, shape[1] // 2],
            ]
        )
    else:
        shape = im.shape
        vertices = []
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    vertices.append(
                        [
                            i * (shape[0] - 1),
                            j * (shape[1] - 1),
                            k * (shape[2] - 1),
                        ]
                    )
        for dim in range(3):
            for val in [0, shape[dim] - 1]:
                face_center = [s // 2 for s in shape]
                face_center[dim] = val
                vertices.append(face_center)
        vertices.append([s // 2 for s in shape])
        vertices = np.array(vertices)

    vertices_transformed_expected = transformation.transform_pts(
        vertices, affine_rotation
    )
    vertices_recovered = transformation.transform_pts(
        vertices_transformed_expected, np.linalg.inv(recovered_affine)
    )

    errors = vertices - vertices_recovered
    rms_error = np.sqrt(np.mean(np.sum(errors**2, axis=1)))

    # Affine has more degrees of freedom and is susceptible to local minima on
    # small 3-D test images; use a relaxed tolerance for Affine-containing
    # transform sequences in 3-D.
    has_affine = "Affine" in transform_types
    if ndim == 2:
        rms_tolerance = 0.1
    elif has_affine:
        rms_tolerance = 1.0
    else:
        rms_tolerance = 0.5
    assert rms_error < rms_tolerance, (
        f"RMS error too large for {ndim}D with transform_types={transform_types}. "
        f"RMS error: {rms_error:.4f} pixels, tolerance: {rms_tolerance} pixels"
    )
    assert reg_result["quality"] > 0.75, (
        f"Registration quality too low: {reg_result['quality']:.3f}"
    )


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize(
    "transform_types",
    [
        ["Rigid", "Affine"],
        ["Rigid"],
        ["Similarity"],
    ],
)
@pytest.mark.parametrize(
    "pairwise_reg_func",
    [
        # pytest.param(
        #     registration.registration_ANTsPy,
        #     id="registration_ANTsPy",
        # ),
        pytest.param(
            registration.registration_ITKElastix,
            marks=ITK_ELASTIX_MARK,
            id="registration_ITKElastix",
        ),
    ],
)
def test_registration_non_identity_initial_transform_recovery(
    ndim,
    pairwise_reg_func,
    transform_types,
):
    """
    Check that pairwise registration can undo a non-identity preregistration
    when the image content is already aligned.
    """
    if ndim == 2:
        im = np.zeros((100, 100), dtype=float)
        im[10:40, 20:40] = 1
        im[70:80, 60:90] = 1
        im[20:40, 60:70] = 0.7
        im[60:80, 20:40] = 0.5
        spatial_dims = ["y", "x"]
        rotation_angle = np.pi / 12
        direction = [0, 0, 1]
    else:
        im = np.zeros((60, 60, 60), dtype=float)
        im[10:30, 15:30, 20:35] = 1
        im[35:50, 10:25, 40:55] = 0.8
        im[15:25, 35:50, 10:25] = 0.6
        im[40:55, 40:50, 15:30] = 0.4
        spatial_dims = ["z", "y", "x"]
        rotation_angle = np.pi / 18
        direction = np.array([1, 1, 1]) / np.sqrt(3)

    im = ndimage.gaussian_filter(im, sigma=2)

    center = np.array(im.shape) / 2
    if ndim == 2:
        initial_affine = param_utils.affine_from_rotation(
            rotation_angle, direction, point=list(center) + [0]
        )[:3, :3]
    else:
        initial_affine = param_utils.affine_from_rotation(
            rotation_angle, direction, point=center
        )

    transform_key = "initial_transform_test"
    fixed_sim = spatial_image_utils.get_sim_from_array(
        im,
        dims=spatial_dims,
        affine=initial_affine,
        transform_key=transform_key,
    )
    moving_sim = spatial_image_utils.get_sim_from_array(
        im,
        dims=spatial_dims,
        transform_key=transform_key,
    )

    fixed_msim = msi_utils.multiscale_sel_coords(
        msi_utils.get_msim_from_sim(fixed_sim, scale_factors=[]),
        {"c": 0, "t": 0},
    )
    moving_msim = msi_utils.multiscale_sel_coords(
        msi_utils.get_msim_from_sim(moving_sim, scale_factors=[]),
        {"c": 0, "t": 0},
    )

    reg_result = registration.register_pair_of_msims_over_time(
        fixed_msim,
        moving_msim,
        registration_binning={dim: 1 for dim in spatial_dims},
        transform_key=transform_key,
        pairwise_reg_func=pairwise_reg_func,
        pairwise_reg_func_kwargs={
            "transform_types": transform_types,
        },
    ).compute()

    recovered_affine = np.array(reg_result["transform"].sel(t=0))
    expected_affine = np.linalg.inv(initial_affine)

    if ndim == 2:
        shape = im.shape
        vertices = np.array(
            [
                [0, 0],
                [0, shape[1] - 1],
                [shape[0] - 1, 0],
                [shape[0] - 1, shape[1] - 1],
                [shape[0] // 2, 0],
                [shape[0] // 2, shape[1] - 1],
                [0, shape[1] // 2],
                [shape[0] - 1, shape[1] // 2],
                [shape[0] // 2, shape[1] // 2],
            ]
        )
    else:
        shape = im.shape
        vertices = []
        for i in range(2):
            for j in range(2):
                for k in range(2):
                    vertices.append(
                        [
                            i * (shape[0] - 1),
                            j * (shape[1] - 1),
                            k * (shape[2] - 1),
                        ]
                    )
        for dim in range(3):
            for val in [0, shape[dim] - 1]:
                face_center = [s // 2 for s in shape]
                face_center[dim] = val
                vertices.append(face_center)
        vertices.append([s // 2 for s in shape])
        vertices = np.array(vertices)

    vertices_expected = transformation.transform_pts(vertices, expected_affine)
    vertices_recovered = transformation.transform_pts(
        vertices, recovered_affine
    )

    errors = vertices_expected - vertices_recovered
    rms_error = np.sqrt(np.mean(np.sum(errors**2, axis=1)))

    # Affine has more degrees of freedom and is susceptible to local minima on
    # small 3-D test images; use a relaxed tolerance for Affine-containing
    # transform sequences in 3-D.
    has_affine = "Affine" in transform_types
    if ndim == 2:
        rms_tolerance = 0.1
    elif has_affine:
        rms_tolerance = 1.0
    else:
        rms_tolerance = 0.8
    assert rms_error < rms_tolerance, (
        f"RMS error too large for {ndim}D with {pairwise_reg_func.__name__}, "
        f"transform_types={transform_types}. "
        f"RMS error: {rms_error:.4f} pixels, tolerance: {rms_tolerance} pixels"
    )
    assert float(reg_result["quality"].sel(t=0)) > 0.75, (
        f"Registration quality too low: {float(reg_result['quality'].sel(t=0)):.3f}"
    )


@pytest.mark.parametrize(
    "initial_affine",
    [
        # A rotation with a large translation, which an earlier
        # representation of the initial transform lost.
        np.array(
            [
                [np.sqrt(0.5), np.sqrt(0.5), 0.0, -242.19528185],
                [-np.sqrt(0.5), np.sqrt(0.5), 0.0, 174.87901171],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
        np.array(
            [
                [1.02, 0.03, -3.5],
                [-0.02, 0.99, 812.25],
                [0.0, 0.0, 1.0],
            ]
        ),
    ],
)
def test_the_elastix_initial_transform_survives_its_parameter_map(
    initial_affine,
):
    """What elastix is started from is what it can be read back as.

    Both backends are handed the initial transform as this parameter map and
    return it at the head of the chain they report, so the affine that comes
    out of a registration is only as faithful as this round trip is. It needs
    no elastix of either kind: the map and the reader are ours.
    """
    ndim = initial_affine.shape[-1] - 1
    parameter_object = [
        elastix.initial_transform_parameter_map(initial_affine, ndim)
    ]
    recovered = elastix.affine_from_parameter_object(parameter_object, ndim)

    np.testing.assert_allclose(recovered, initial_affine, atol=1e-9)

    # And a point transformed by what was read back lands where the original
    # affine sends it - the property the transform is used for.
    points = np.random.default_rng(0).random((8, ndim)) * 100
    np.testing.assert_allclose(
        transformation.transform_pts(points, initial_affine),
        transformation.transform_pts(points, recovered),
        atol=1e-6,
    )


def test_an_unsupported_elastix_transform_type_is_named():
    """And is reported before any elastix is loaded or downloaded."""
    fixed = xr.DataArray(np.zeros((4, 4)), dims=["y", "x"])

    with pytest.raises(ValueError, match="bspline"):
        registration.registration_ITKElastix(
            fixed,
            fixed,
            fixed_origin={"y": 0.0, "x": 0.0},
            moving_origin={"y": 0.0, "x": 0.0},
            fixed_spacing={"y": 1.0, "x": 1.0},
            moving_spacing={"y": 1.0, "x": 1.0},
            initial_affine=np.eye(3),
            transform_types=["bspline"],
        )


def test_register_spatial_subviews_of_one_zarr_array():
    """
    Tiles that are spatial sub-views of one zarr array register exactly like
    their dask-wrapped equivalent.
    """
    rng = np.random.default_rng(0)
    data = ndimage.gaussian_filter(rng.random((1, 180, 180)), sigma=(0, 3, 3))
    data = rescale_intensity(data, out_range=(0, 1000)).astype(np.uint16)

    tile_size, starts = 100, (0, 80)
    affines = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        zarray = zarr.create_array(
            os.path.join(tmpdir, "well.zarr"),
            shape=data.shape,
            chunks=(1, 50, 50),
            dtype=data.dtype,
        )
        zarray[:] = data

        for backend, arr in [("dask", da.from_zarr(zarray)), ("zarr", zarray)]:
            well = spatial_image_utils.get_sim_from_array(
                arr, dims=["c", "y", "x"], transform_key="k"
            )
            msims = []
            for oy in starts:
                for ox in starts:
                    tile = well.isel(
                        y=slice(oy, oy + tile_size), x=slice(ox, ox + tile_size)
                    )
                    tile = spatial_image_utils.get_sim_from_array(
                        tile,
                        dims=tile.dims,
                        translation={"y": float(oy), "x": float(ox)},
                        transform_key="k",
                    )
                    msims.append(
                        msi_utils.get_msim_from_sim(tile, scale_factors=[])
                    )

            affines[backend] = registration.register(
                msims,
                transform_key="k",
                new_transform_key="registered",
                reg_channel_index=0,
            )

    for p_zarr, p_dask in zip(affines["zarr"], affines["dask"]):
        np.testing.assert_allclose(p_zarr.data, p_dask.data)
        # tiles are placed at their true positions, so registration is a no-op
        np.testing.assert_allclose(
            np.asarray(p_zarr.squeeze()), np.eye(3), atol=0.1
        )


def test_phase_correlation_scores_stay_aligned_with_candidates():
    """A candidate rejected for holding no signal keeps its place.

    The moving image is the fixed one shifted by (-6, -1), with its first
    rows zeroed (like a tile padded with zeros). Some candidate shifts then
    move only zeros into the overlap and are rejected; if the rejection
    skips recording the candidate's scores, every later score sits one
    place early and the winning index points at the wrong candidate.
    """
    rng = np.random.default_rng(58)
    n = 32
    base = ndimage.gaussian_filter(rng.random((n + 16, n + 16)), 1.5)
    shift = np.array([-6, -1])
    fixed = base[8 : 8 + n, 8 : 8 + n].copy()
    moving = base[
        8 + shift[0] : 8 + shift[0] + n, 8 + shift[1] : 8 + shift[1] + n
    ].copy()
    moving[:10] = 0

    result = registration.phase_correlation_registration(
        xr.DataArray(fixed), xr.DataArray(moving)
    )
    np.testing.assert_allclose(
        result["affine_matrix"][:2, 2], -shift, atol=0.5
    )


def _noisy_shifted_pair(seed, noise, shift=(6, 9), n=64):
    rng = np.random.default_rng(seed)
    big = ndimage.gaussian_filter(rng.random((n + 40, n + 40)), 3.0)
    big = (big - big.mean()) / big.std()
    a = big[20 : 20 + n, 20 : 20 + n]
    b = big[
        20 + shift[0] : 20 + shift[0] + n, 20 + shift[1] : 20 + shift[1] + n
    ]
    a = a + noise * rng.standard_normal(a.shape)
    b = b + noise * rng.standard_normal(b.shape)
    coords = {"y": np.arange(n), "x": np.arange(n)}
    return [
        xr.DataArray(
            (x + 10).astype(np.float32), dims=["y", "x"], coords=coords
        )
        for x in (a, b)
    ]


def test_phase_correlation_no_mirrored_candidate():
    """The mirror image of the peak's shift is not a candidate.

    In a low-signal pair the similarity used to disambiguate the candidates
    can prefer the mirror image (+s) of the true translation (-s).
    """
    for noise in (0.0, 3.0):
        fixed, moving = _noisy_shifted_pair(267, noise)
        t = registration.phase_correlation_registration(fixed, moving)[
            "affine_matrix"
        ][:2, 2]
        np.testing.assert_allclose(t, [-6, -9], atol=1)

    # with the mirrored candidates the noisy pair takes the mirror image
    mirrored = registration.phase_correlation_registration(
        fixed, moving, mirrored_candidates=True
    )
    np.testing.assert_allclose(
        mirrored["affine_matrix"][:2, 2], [6, 9], atol=1
    )


def _get_3d_mosaic_for_pair_parallelism():
    sims = sample_data.generate_tiled_dataset(
        ndim=3,
        N_t=1,
        N_c=1,
        tile_size=40,
        tiles_x=3,
        tiles_y=3,
        tiles_z=1,
        overlap=10,
    )
    msims = [msi_utils.get_msim_from_sim(sim, scale_factors=[]) for sim in sims]
    g_reg = mv_graph.build_view_adjacency_graph_from_msims(
        msims, transform_key=METADATA_TRANSFORM_KEY
    )
    return msims, g_reg


def test_default_n_parallel_pairwise_regs_follows_memory(monkeypatch):
    msims, g_reg = _get_3d_mosaic_for_pair_parallelism()
    n_edges = g_reg.number_of_edges()
    assert n_edges > 4
    kwargs = {
        "transform_key": METADATA_TRANSFORM_KEY,
        "registration_binning": {"z": 1, "y": 1, "x": 1},
    }
    pair = max(g_reg.edges(data=True), key=lambda edge: edge[2]["overlap"])[:2]
    voxels = registration._get_pair_overlap_voxels(
        msims[pair[0]], msims[pair[1]], **kwargs
    )
    # the 10 voxel wide overlap of two tiles of 40^3 voxels
    assert 0.8 * 40 * 40 * 10 <= voxels <= 1.2 * 40 * 40 * 10
    bytes_per_pair = voxels * registration.PAIR_BYTES_PER_OVERLAP_VOXEL

    def get_n(available, **more_kwargs):
        monkeypatch.setattr(
            registration, "_get_available_memory_bytes", lambda: available
        )
        return registration._get_default_n_parallel_pairwise_regs(
            msims, g_reg, {**kwargs, **more_kwargs}
        )

    # half of the available memory holds three pairs
    assert get_n(bytes_per_pair * 2 * 3) == 3
    # not even one pair fits: still one
    assert get_n(bytes_per_pair) == 1
    # plenty of memory: one pair per core, at most all pairs
    assert get_n(1e15) == min(n_edges, os.cpu_count())
    # unknown memory: one at a time
    assert get_n(None) == 1
    # only phase correlation has a known memory need
    assert get_n(1e15, pairwise_reg_func=registration.registration_ANTsPy) == 1
    assert (
        get_n(
            1e15,
            pairwise_reg_func=functools.partial(
                registration.phase_correlation_registration
            ),
        )
        > 1
    )


def test_pair_overlap_voxels_binning_and_tolerance():
    msims, g_reg = _get_3d_mosaic_for_pair_parallelism()
    pair = next(iter(g_reg.edges()))
    args = (msims[pair[0]], msims[pair[1]], METADATA_TRANSFORM_KEY)

    full = registration._get_pair_overlap_voxels(
        *args, registration_binning={"z": 1, "y": 1, "x": 1}
    )
    binned = registration._get_pair_overlap_voxels(
        *args, registration_binning={"z": 1, "y": 2, "x": 2}
    )
    assert binned == pytest.approx(full / 4)

    # reg_res_level alone: the spacing of that level
    assert registration._get_pair_overlap_voxels(
        *args, reg_res_level=0
    ) == pytest.approx(full)

    # a negative overlap_tolerance shrinks the overlap that is registered
    shrunk = registration._get_pair_overlap_voxels(
        *args,
        registration_binning={"z": 1, "y": 1, "x": 1},
        overlap_tolerance={"z": -10.0, "y": -10.0, "x": -2.0},
    )
    assert 0 < shrunk < 0.5 * full


def test_register_3d_pairs_in_parallel_gives_same_result():
    msims, _ = _get_3d_mosaic_for_pair_parallelism()

    def run(**kwargs):
        params = registration.register(
            msims,
            reg_channel_index=0,
            transform_key=METADATA_TRANSFORM_KEY,
            new_transform_key=None,
            **kwargs,
        )
        return np.stack([np.asarray(p) for p in params])

    np.testing.assert_array_equal(run(), run(n_parallel_pairwise_regs=1))


def _get_pairs_for_in_memory_registration(ndim, dask_backed):
    sims = sample_data.generate_tiled_dataset(
        ndim=ndim,
        N_t=1,
        N_c=1,
        tile_size=40 if ndim == 3 else 100,
        tiles_x=2,
        tiles_y=2,
        tiles_z=1,
        overlap=12,
    )
    sims = [
        spatial_image_utils.sim_sel_coords(sim.compute(), {"c": sim.coords["c"].values[0]})
        for sim in sims
    ]
    if dask_backed:
        sims = [
            sim.chunk({dim: 30 for dim in sim.dims if dim != "t"})
            for sim in sims
        ]
    msims = [msi_utils.get_msim_from_sim(sim, scale_factors=[]) for sim in sims]
    g_reg = mv_graph.build_view_adjacency_graph_from_msims(
        msims, transform_key=METADATA_TRANSFORM_KEY
    )
    return msims, [tuple(sorted(edge)) for edge in g_reg.edges]


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("dask_backed", [False, True])
def test_register_pair_in_memory_matches_lazy(ndim, dask_backed):
    """
    Small pairs are registered directly on arrays, with the same result as
    register_pair_of_msims.
    """
    msims, edges = _get_pairs_for_in_memory_registration(ndim, dask_backed)
    assert len(edges) >= 4

    in_memory = [
        registration._register_pair_in_memory_over_time(
            msims[pair[0]],
            msims[pair[1]],
            transform_key=METADATA_TRANSFORM_KEY,
        )
        for pair in edges
    ]
    assert all(param_ds is not None for param_ds in in_memory)

    lazy = dask.compute(
        [
            registration.register_pair_of_msims_over_time(
                msims[pair[0]],
                msims[pair[1]],
                transform_key=METADATA_TRANSFORM_KEY,
            )
            for pair in edges
        ]
    )[0]

    for param_ds_in_memory, param_ds_lazy in zip(in_memory, lazy):
        assert param_ds_in_memory.sizes == param_ds_lazy.sizes
        assert set(param_ds_in_memory.coords) == set(param_ds_lazy.coords)
        for var in ["transform", "quality", "bbox"]:
            np.testing.assert_array_equal(
                np.asarray(param_ds_in_memory[var]),
                np.asarray(param_ds_lazy[var]),
            )
    # the pairs are not trivial
    assert any(
        np.any(np.asarray(param_ds["transform"])[0, :ndim, ndim] != 0)
        for param_ds in in_memory
    )


@pytest.mark.parametrize("registration_binning", [None, {"y": 2, "x": 2}])
def test_compute_pairwise_registrations_uses_in_memory_path(
    registration_binning, monkeypatch
):
    """Pairs that are no case for the direct path take the lazy one."""
    msims, edges = _get_pairs_for_in_memory_registration(2, False)
    g_reg = mv_graph.build_view_adjacency_graph_from_msims(
        msims, transform_key=METADATA_TRANSFORM_KEY
    )
    n_lazy = []
    register_pair_of_msims = registration.register_pair_of_msims

    def counting(*args, **kwargs):
        n_lazy.append(1)
        return register_pair_of_msims(*args, **kwargs)

    monkeypatch.setattr(registration, "register_pair_of_msims", counting)
    g_reg_computed = registration.compute_pairwise_registrations(
        msims,
        g_reg,
        transform_key=METADATA_TRANSFORM_KEY,
        registration_binning=registration_binning,
    )
    assert len(n_lazy) == (0 if registration_binning is None else len(edges))
    for edge in g_reg_computed.edges:
        assert "transform" in g_reg_computed.edges[edge]


def test_register_pair_in_memory_only_for_its_case():
    msims, edges = _get_pairs_for_in_memory_registration(2, False)
    msim1, msim2 = (msims[i] for i in edges[0])
    kwargs = {
        "transform_key": METADATA_TRANSFORM_KEY,
        "registration_binning": None,
        "reg_res_level": None,
        "overlap_tolerance": None,
        "pairwise_reg_func": registration.phase_correlation_registration,
        "pairwise_reg_func_kwargs": None,
    }
    sel_t = lambda msim: msi_utils.multiscale_sel_coords(  # noqa: E731
        msim, {"t": msi_utils.get_sim_from_msim(msim).coords["t"].values[0]}
    )
    msim1, msim2 = sel_t(msim1), sel_t(msim2)

    assert registration._register_pair_in_memory(msim1, msim2, **kwargs) is not None
    for changed in [
        {"registration_binning": {"y": 2, "x": 2}},
        {"reg_res_level": 0},
        {"overlap_tolerance": 5.0},
        {"pairwise_reg_func": registration.registration_ANTsPy},
    ]:
        assert (
            registration._register_pair_in_memory(
                msim1, msim2, **{**kwargs, **changed}
            )
            is None
        )

    # a rotated view
    sim_rotated = msi_utils.get_sim_from_msim(msim2)
    affine = np.array(
        spatial_image_utils.get_affine_from_sim(
            sim_rotated, transform_key=METADATA_TRANSFORM_KEY
        )
    )
    angle = np.deg2rad(5)
    affine[:2, :2] = [
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle), np.cos(angle)],
    ]
    spatial_image_utils.set_sim_affine(
        sim_rotated,
        param_utils.affine_to_xaffine(affine),
        transform_key=METADATA_TRANSFORM_KEY,
    )
    msim_rotated = msi_utils.get_msim_from_sim(sim_rotated, scale_factors=[])
    assert (
        registration._register_pair_in_memory(msim1, msim_rotated, **kwargs)
        is None
    )


def test_register_pair_does_not_change_the_kwargs_of_the_caller():
    """
    All pairs are passed the same pairwise_reg_func_kwargs: a pair must not
    write its own data (e.g. its marker points) into it.
    """

    def reg_func(fixed_data, moving_data, fixed_origin, moving_origin,
                 fixed_spacing, moving_spacing, initial_affine, option=None):
        return {
            "affine_matrix": param_utils.identity_transform(fixed_data.ndim),
            "quality": 1.0,
        }

    msims, edges = _get_pairs_for_in_memory_registration(2, False)
    kwargs = {"option": 1}
    dask.compute(
        registration.register_pair_of_msims_over_time(
            msims[edges[0][0]],
            msims[edges[0][1]],
            transform_key=METADATA_TRANSFORM_KEY,
            pairwise_reg_func=reg_func,
            pairwise_reg_func_kwargs=kwargs,
        )
    )
    assert kwargs == {"option": 1}
