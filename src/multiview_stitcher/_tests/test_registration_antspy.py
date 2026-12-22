"""
Accuracy of `registration_ANTsPy` against known transforms.

The image pairs are sampled from an analytic scene, with different origins,
different anisotropic spacings and initial transforms that aren't the identity.
Any mix-up of axis orders or units in the wrapper therefore shows up as an
error of many pixels.
"""

import copy
import importlib.util
import itertools

import numpy as np
import pytest
import xarray as xr

from multiview_stitcher import (
    msi_utils,
    param_utils,
    registration,
    spatial_image_utils,
)

pytest.importorskip("ants")

TRANSFORM_KEY = "stage"

SHAPE = {2: (80, 100), 3: (32, 48, 56)}
FIXED_SPACING = {2: [1.5, 1.0], 3: [2.0, 1.0, 1.2]}
MOVING_SPACING = {2: [1.2, 0.9], 3: [1.8, 1.1, 1.0]}
FIXED_ORIGIN = {2: [120.0, -45.0], 3: [120.0, -45.0, 60.0]}

# Largest accepted error at the corners of the fixed image. ANTs results vary
# slightly between runs, with errors of up to about 0.2 here. The misalignments
# to correct are more than 3.
TOLERANCE = 0.5


def _rigid(angle_deg, translation, center):
    """Rotation around `center`, followed by `translation`."""
    ndim = len(center)
    direction = [0, 0, 1] if ndim == 2 else np.array([1, 2, -1]) / np.sqrt(6)
    rotation = param_utils.affine_from_rotation(
        np.deg2rad(angle_deg), direction
    )[:ndim, :ndim]
    affine = np.eye(ndim + 1)
    affine[:ndim, :ndim] = rotation
    affine[:ndim, ndim] = center - rotation @ center + translation
    return affine


def _apply(affine, points):
    ndim = points.shape[-1]
    return points @ affine[:ndim, :ndim].T + affine[:ndim, ndim]


def _get_pair(ndim, kind, origin_scale=1.0, unit=1.0, moving_offset=None):
    """
    Sample two images of a scene of Gaussian blobs.

    `gt` maps physical coordinates of the fixed image to those of the moving
    one, `initial` is an estimate of it which is off by a few pixels and, for
    `kind="rigid"`, a few degrees. `unit` is the size of the length unit in
    which the pair is defined, `moving_offset` shifts the field of view of the
    moving image, in units of the extent of the fixed one.
    """
    shape = np.array(SHAPE[ndim])
    fixed_spacing = np.array(FIXED_SPACING[ndim]) * unit
    moving_spacing = np.array(MOVING_SPACING[ndim]) * unit
    fixed_origin = np.array(FIXED_ORIGIN[ndim]) * origin_scale * unit
    extent = shape * fixed_spacing
    center = fixed_origin + extent / 2

    initial_translation = np.array([30.0, -18.0, 12.0])[:ndim] * unit
    gt_translation = np.array([33.0, -21.0, 14.0])[:ndim] * unit
    initial_angle, gt_angle = {"translation": (0, 0), "rigid": (20, 23)}[kind]
    initial = _rigid(initial_angle, initial_translation, center)
    gt = _rigid(gt_angle, gt_translation, center)

    if moving_offset is None:
        moving_offset = np.zeros(ndim)
    moving_center = _apply(gt, center + np.array(moving_offset) * extent)
    moving_origin = moving_center - shape * moving_spacing / 2

    rng = np.random.default_rng(0)
    n_blobs = {2: 150, 3: 250}[ndim]
    blob_centers = fixed_origin + (rng.random((n_blobs, ndim)) * 2 - 0.5) * extent
    blob_sigmas = (2 + 3 * rng.random(n_blobs)) * unit
    blob_amplitudes = 0.3 + rng.random(n_blobs)

    def sample(origin, spacing, to_scene):
        grid = np.stack(
            np.meshgrid(
                *[o + s * np.arange(n) for o, s, n in zip(origin, spacing, shape)],
                indexing="ij",
            ),
            axis=-1,
        )
        points = _apply(to_scene, grid)
        im = np.zeros(shape)
        for c, sigma, amplitude in zip(
            blob_centers, blob_sigmas, blob_amplitudes
        ):
            im += amplitude * np.exp(
                -((points - c) ** 2).sum(axis=-1) / (2 * sigma**2)
            )
        return im

    dims = ["z", "y", "x"][-ndim:]

    def to_dict(values):
        return {dim: float(v) for dim, v in zip(dims, values)}

    return {
        "dims": dims,
        "fixed": sample(fixed_origin, fixed_spacing, np.eye(ndim + 1)),
        "moving": sample(moving_origin, moving_spacing, np.linalg.inv(gt)),
        "geometry": {
            "fixed_origin": to_dict(fixed_origin),
            "moving_origin": to_dict(moving_origin),
            "fixed_spacing": to_dict(fixed_spacing),
            "moving_spacing": to_dict(moving_spacing),
        },
        "initial": initial,
        "gt": gt,
        "corners": fixed_origin
        + np.array(list(np.ndindex((2,) * ndim))) * extent,
    }


def _max_error(affine, pair):
    return np.linalg.norm(
        _apply(np.array(affine), pair["corners"])
        - _apply(pair["gt"], pair["corners"]),
        axis=1,
    ).max()


def _register_directly(pair, func, **kwargs):
    return func(
        xr.DataArray(pair["fixed"], dims=pair["dims"]),
        xr.DataArray(pair["moving"], dims=pair["dims"]),
        initial_affine=param_utils.affine_to_xaffine(pair["initial"]),
        **pair["geometry"],
        **kwargs,
    )["affine_matrix"]


@pytest.mark.parametrize(
    "origin_scale", [0, 1, 100], ids=["zero", "near", "far"]
)
@pytest.mark.parametrize(
    "kind, transform_types",
    [
        ("translation", ["Translation"]),
        ("rigid", ["Translation", "Rigid"]),
        ("rigid", ["Rigid", "Affine"]),
    ],
)
@pytest.mark.parametrize("ndim", [2, 3])
def test_known_transform(ndim, kind, transform_types, origin_scale):
    pair = _get_pair(ndim, kind, origin_scale=origin_scale)
    assert _max_error(pair["initial"], pair) > 3

    affine = _register_directly(
        pair,
        registration.registration_ANTsPy,
        transform_types=transform_types,
    )

    assert _max_error(affine, pair) < TOLERANCE


@pytest.mark.parametrize("ndim", [2, 3])
def test_small_spacing(ndim):
    """Images with small spacings are rescaled internally."""
    unit = 1e-4
    pair = _get_pair(ndim, "rigid", unit=unit)
    geometry = copy.deepcopy(pair["geometry"])

    affine = _register_directly(
        pair,
        registration.registration_ANTsPy,
        transform_types=["Translation", "Rigid"],
    )

    assert _max_error(affine, pair) < TOLERANCE * unit
    # the arguments must not be modified
    assert pair["geometry"] == geometry


@pytest.mark.skipif(
    importlib.util.find_spec("itk") is None,
    reason="requires itk-elastix",
)
@pytest.mark.parametrize("ndim", [2, 3])
def test_agrees_with_elastix(ndim):
    pair = _get_pair(ndim, "rigid")
    affines = [
        np.array(
            _register_directly(pair, func, transform_types=transform_types)
        )
        for func, transform_types in [
            (registration.registration_ANTsPy, ["Translation", "Rigid"]),
            (registration.registration_ITKElastix, ["translation", "rigid"]),
        ]
    ]
    difference = np.linalg.norm(
        _apply(affines[0], pair["corners"])
        - _apply(affines[1], pair["corners"]),
        axis=1,
    )
    assert difference.max() < TOLERANCE


@pytest.mark.parametrize(
    "ndim, kind", list(itertools.product([2, 3], ["translation", "rigid"]))
)
def test_register(ndim, kind):
    """
    Tiles that overlap partially, as in stitching: the pairwise function gets
    crops with different origins, and an initial transform derived from the
    transforms of the tiles.
    """
    pair = _get_pair(ndim, kind, moving_offset=[0.1, 0.4, 0.3][:ndim])

    # tile transforms consistent with the initial transform of the pair
    fixed_affine = _rigid(10, np.array([5.0, 7.0, -4.0])[:ndim], np.zeros(ndim))
    moving_affine = fixed_affine @ np.linalg.inv(pair["initial"])

    msims = [
        msi_utils.get_msim_from_sim(
            spatial_image_utils.get_sim_from_array(
                pair[name],
                dims=pair["dims"],
                scale=pair["geometry"][f"{name}_spacing"],
                translation=pair["geometry"][f"{name}_origin"],
                affine=affine,
                transform_key=TRANSFORM_KEY,
            ),
            scale_factors=[],
        )
        for name, affine in [
            ("fixed", fixed_affine),
            ("moving", moving_affine),
        ]
    ]

    params = registration.register(
        msims,
        transform_key=TRANSFORM_KEY,
        reg_channel_index=0,
        registration_binning={dim: 1 for dim in pair["dims"]},
        pairwise_reg_func=registration.registration_ANTsPy,
        pairwise_reg_func_kwargs={
            "transform_types": ["Translation"]
            if kind == "translation"
            else ["Translation", "Rigid"]
        },
        groupwise_resolution_kwargs={"transform": "rigid"},
    )

    fixed_params, moving_params = (np.array(p.squeeze()) for p in params)
    affine = (
        np.linalg.inv(moving_params @ moving_affine)
        @ fixed_params
        @ fixed_affine
    )

    assert _max_error(pair["initial"], pair) > 3
    # measured in a smaller overlap and extrapolated to the whole tile
    assert _max_error(affine, pair) < 2 * TOLERANCE
