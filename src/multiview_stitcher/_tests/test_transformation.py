import dask.array as da
import numpy as np
import pytest
from scipy.ndimage import affine_transform

from multiview_stitcher import param_utils, transformation
from multiview_stitcher import spatial_image_utils as si_utils


def test_transform_sim_skips_affine_for_noop(monkeypatch):
    data = np.arange(16, dtype=np.float32).reshape(4, 4)
    sim = si_utils.get_sim_from_array(
        da.from_array(data, chunks=(2, 2)),
        dims=["y", "x"],
        scale={"y": 0.5, "x": 2.0},
        translation={"y": 3.0, "x": -4.0},
    )
    output_stack_properties = si_utils.get_stack_properties_from_sim(sim)

    def fail_affine_transform(*args, **kwargs):
        raise AssertionError("no-op transform should not resample")

    monkeypatch.setattr(
        transformation,
        "dask_image_affine_transform",
        fail_affine_transform,
    )

    transformed = transformation.transform_sim(
        sim,
        p=param_utils.identity_transform(2),
        output_stack_properties=output_stack_properties,
        order=3,
    )

    assert transformed.data is sim.data
    np.testing.assert_array_equal(transformed.compute().data, data[None, None])
    assert si_utils.get_stack_properties_from_sim(transformed) == (
        output_stack_properties
    )


def test_transform_sim_centers_large_origins_and_preserves_small_scale(
    monkeypatch,
):
    origin = 1e12
    scale_change = 1e-8
    sim = si_utils.get_sim_from_array(
        np.ones((2, 2), dtype=np.float32),
        dims=["y", "x"],
        scale={"y": 1.0, "x": 1.0},
        translation={"y": origin, "x": origin},
    ).compute()
    output_stack_properties = si_utils.get_stack_properties_from_sim(sim)
    affine = param_utils.identity_transform(2).values
    affine[1, 1] += scale_change
    affine[1, 2] = -10000.0

    captured = {}

    def capture_affine_transform(data, **kwargs):
        captured.update(kwargs)
        return np.asarray(data)

    monkeypatch.setattr(
        transformation,
        "affine_transform",
        capture_affine_transform,
    )

    transformation.transform_sim(
        sim,
        p=affine,
        output_stack_properties=output_stack_properties,
        order=0,
    )

    # The near-identity scale is genuine and must not be snapped to one.
    assert captured["matrix"][1, 1] == 1.0 + scale_change

    # Centered arithmetic retains the small residual encoded by the affine;
    # evaluating A * origin + offset - origin directly rounds it to zero.
    expected_offset = (affine[1, 1] - 1.0) * origin - 10000.0
    direct_offset = affine[1, 1] * origin - 10000.0 - origin
    assert direct_offset == 0.0
    assert expected_offset != 0.0
    np.testing.assert_allclose(
        captured["offset"][1], expected_offset, atol=1e-8
    )


@pytest.mark.parametrize("order", [0, 1])
def test_transform_array_copies_translations_like_scipy(order):
    # Translations by whole pixels (any order) and any translation with
    # order 0 are copied instead of resampled. The result must match scipy,
    # including at the edges (half pixel offsets, partial and no overlap).
    data = np.arange(1, 64, dtype=np.float32).reshape(7, 9)
    output_shape = (6, 8)
    for offset in [
        (0, 0),
        (2, -3),
        (-0.5, 0.5),
        (1.5, -2.49),
        (0.3, 4.7),
        (10, 0),
        (-8, -0.51),
    ]:
        offset = np.array(offset, dtype=float)
        affine_in_pixels = param_utils.affine_from_translation(offset)

        is_copied = order == 0 or np.array_equal(offset, np.round(offset))
        slices = transformation.get_integer_translation_slices(
            affine_in_pixels, data.shape, output_shape, order
        )
        assert (slices is not None) == is_copied

        expected = affine_transform(
            data,
            np.eye(2),
            offset,
            output_shape=output_shape,
            order=order,
            mode="constant",
            cval=np.nan,
        )
        result = transformation.transform_array(
            data, affine_in_pixels, output_shape, order=order, cval=np.nan
        )
        np.testing.assert_array_equal(result, expected)
