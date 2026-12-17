import dask.array as da
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

import multiview_stitcher.spatial_image_utils as si_utils
from multiview_stitcher import (
    fusion,
    io,
    param_utils,
    sample_data,
    transformation,
    weights,
)


def test_blending_weights():
    """
    Test blending weights calculation.
    """

    sims = io.read_mosaic_into_sims(sample_data.get_mosaic_sample_data_path())

    ndim = si_utils.get_ndim_from_sim(sims[0])

    stack_propss = [
        si_utils.get_stack_properties_from_sim(sim) for sim in sims
    ]

    affine = param_utils.identity_transform(ndim)

    weights.get_blending_weights(
        stack_propss[0],
        stack_propss[1],
        affine=affine,
    )


@pytest.mark.parametrize(
    "ndim",
    [2, 3],
)
def test_blending_weight_coverage(ndim):
    """
    Check that there are no pixels that aren't contributing
    to the fused image but should be.
    """

    # create a dataset with 4 tiles, each with a different affine transform
    sims = sample_data.generate_tiled_dataset(
        ndim=ndim,
        N_c=1,
        N_t=1,
        tile_size=50,
        overlap=10,
        tiles_x=2,
        tiles_y=2,
        spacing_z=1.2,
        spacing_y=1,
        spacing_x=0.8,
    )

    np.random.seed(0)
    for _iview, sim in enumerate(sims):
        si_utils.set_sim_affine(
            sim,
            param_utils.affine_to_xaffine(
                param_utils.random_affine(
                    ndim=ndim,
                    translation_scale=0,
                    rotation_scale=0.6,
                    scale_scale=0.3,
                )
            ),
            io.METADATA_TRANSFORM_KEY,
        )

    # # visualize the positions of the tiles
    # from multiview_stitcher import vis_utils
    # msims = [msi_utils.get_msim_from_sim(sim) for sim in sims]
    # vis_utils.plot_positions(msims, transform_key=io.METADATA_TRANSFORM_KEY, use_positional_colors=False)

    fused = fusion.fuse(
        sims,
        transform_key=io.METADATA_TRANSFORM_KEY,
    ).compute()

    stack_propss = [
        si_utils.get_stack_properties_from_sim(sim) for sim in sims
    ]
    affines = [
        si_utils.get_affine_from_sim(sim, io.METADATA_TRANSFORM_KEY)
        for sim in sims
    ]
    target_bb = si_utils.get_stack_properties_from_sim(fused)

    ws = np.array(
        [
            weights.get_blending_weights(
                target_bb,
                stack_propss[iview],
                affines[iview],
            )
            for iview in range(len(sims))
        ]
    )

    simst = np.array(
        [
            transformation.transform_sim(
                sim[0, 0].astype(np.float32),
                np.linalg.inv(affines[iview]),
                target_bb,
                cval=np.nan,
            )
            for iview, sim in enumerate(sims)
        ]
    )

    # current implementation: weights might exceed transformed image region
    # and are not normalized
    ws = ws * ~np.isnan(simst)
    ws = weights.normalize_weights(ws)

    # check sum of weights are either 0 or 1
    assert np.all(
        np.isclose(np.sum(ws, 0), 1, atol=1e-5)
        | np.isclose(np.sum(ws, 0), 0, atol=1e-5)
    )

    # check that weights are strictly positive where transformed images are not nan
    # (i.e. that there are no pixels that aren't contributing to the fused image but should be)
    assert np.all(ws[~np.isnan(simst)] > 0)


def test_content_based_dct_prefers_sharp_view():

    np.random.seed(0)
    sharp = np.random.randint(0, 256, size=(64, 64)).astype(np.uint16)
    blurred = gaussian_filter(sharp.astype(np.float32), sigma=2.0).astype(np.uint16)

    sims = [
        si_utils.get_sim_from_array(
            da.from_array(arr, chunks=(32, 32)),
            dims=["y", "x"],
            transform_key=io.METADATA_TRANSFORM_KEY,
        )
        for arr in (sharp, blurred)
    ]

    fused = fusion.fuse(
        sims,
        transform_key=io.METADATA_TRANSFORM_KEY,
        weights_func=weights.content_based_dct,
        weights_func_kwargs={
            "dct_size": {"y": 16, "x": 16},
            "exponent": 1.0,
        },
        output_chunksize={"y": 32, "x": 32},
    ).compute()

    fused_arr = np.asarray(fused.data).squeeze()

    assert fused_arr.shape == sharp.shape
    assert np.mean((fused_arr - sharp) ** 2) < np.mean((blurred - sharp) ** 2)


def test_cosine_ramp_fp32_stability():
    """The blending ramp stays accurate in float32 for weights close to 0,
    i.e. at tile borders, where the cos form cancels catastrophically."""
    from multiview_stitcher.weights import _apply_cosine_ramp

    x64 = np.linspace(0, 0.05, 4097, dtype=np.float64)[1:]
    reference = np.sin(x64 * (np.pi / 2)) ** 2
    ramp32 = _apply_cosine_ramp(x64.astype(np.float32)).astype(np.float64)
    assert np.max(np.abs(ramp32 - reference) / reference) < 1e-6

    # the same ramp as before away from the borders
    x = np.linspace(0.2, 0.999, 1000, dtype=np.float32)
    np.testing.assert_allclose(
        _apply_cosine_ramp(x.copy()),
        np.clip((np.cos((1 - x) * np.float32(np.pi)) + 1) / 2, 0, 1),
        atol=2e-7,
    )

    # weights >= 1 lie fully inside the tile and map to exactly 1
    np.testing.assert_array_equal(
        _apply_cosine_ramp(np.array([1.0, 1.5], dtype=np.float32)),
        np.array([1.0, 1.0], dtype=np.float32),
    )


def _corner_blending_weights(n, shrink_distance=0):
    # weights of a view of n voxels per axis, at its 2 x 2 x 2 corner voxels
    dims = ["z", "y", "x"]
    source_bb = {
        "origin": {dim: 0.0 for dim in dims},
        "spacing": {dim: 1.0 for dim in dims},
        "shape": {dim: int(n) for dim in dims},
    }
    target_bb = {**source_bb, "shape": {dim: 2 for dim in dims}}
    return np.asarray(
        weights.get_blending_weights(
            target_bb,
            source_bb,
            param_utils.identity_transform(3),
            shrink_distance=shrink_distance,
        )
    )


@pytest.mark.parametrize("n", [200, 1e6, 1e8, 1e10])
def test_blending_weights_stay_positive_for_any_view_size(n):
    """
    A view keeps a positive weight wherever it has data.

    The weight at the corner of a view falls with the view's size and ends
    below what float32 resolves. Where the view is the only one, a weight of
    0 would turn its data into 0 in the fused image.
    """
    w = _corner_blending_weights(n)
    assert w.dtype == np.float32
    assert np.all(w > 0)
    # the only view at a pixel gets all of the normalised weight
    np.testing.assert_array_equal(weights.normalize_weights(w[None])[0], 1)


def test_blending_weight_floor_leaves_weights_unchanged():
    # far below the weights of a view of ordinary size
    w = _corner_blending_weights(200)
    assert w.min() > 1e6 * weights._get_min_blending_weight()


def test_blending_weights_reach_zero_with_shrink_distance():
    # zeros inside the view are intended here and kept
    for shrink_distance in (2.0, {"z": 2.0, "y": 2.0, "x": 2.0}):
        w = _corner_blending_weights(200, shrink_distance=shrink_distance)
        assert w[0, 0, 0] == 0
