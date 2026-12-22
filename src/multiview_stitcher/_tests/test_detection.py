import dask
import dask.array as da
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, label
from scipy.spatial import cKDTree

from multiview_stitcher import detection, msi_utils, ngff_utils
from multiview_stitcher import spatial_image_utils as si_utils


def _make_bead_image(bead_pixels):
    image = np.zeros((64, 64), dtype=np.float32)
    image[tuple(bead_pixels.T)] = [100.0, 80.0]
    return gaussian_filter(image, sigma=1.4)


def test_log_detect_detects_numpy_beads():
    bead_pixels = np.array(
        [
            [20, 22],
            [43, 41],
        ]
    )
    image = _make_bead_image(bead_pixels)

    labels = detection.log_detect(
        image,
        spacing=(1.0, 1.0),
        target_size_physical=4,
        threshold_rel=0.3,
    )
    detected = np.argwhere(labels > 0)
    detected = detected[np.argsort(detected[:, 0])]

    assert np.issubdtype(labels.dtype, np.integer)
    assert detected.shape == bead_pixels.shape
    assert np.allclose(detected, bead_pixels, atol=1)


def test_log_detect_max_neigh_params_run():
    bead_pixels = np.array(
        [
            [20, 22],
            [43, 41],
        ]
    )
    image = _make_bead_image(bead_pixels)

    calls = [
        {
            "max_neigh_intensity": 20,
        },
        {
            "max_neigh_intensity": 20,
            "max_neigh_sample_size": 30.5,
        },
        {
            "max_neigh_intensity": 20,
            "max_neigh_sample_size": {'y': 3, 'x': 2},
            "max_neigh_sigma": 2.5,
        },

        {
            "max_neigh_intensity": 20,
            "max_neigh_sigma": {'y': 2.5, 'x': 1.0},
        },
    ]

    for kwargs in calls:
        labels = detection.log_detect(
            image,
            spacing=(1.0, 1.0),
            target_size_physical=4,
            threshold_rel=0.3,
            **kwargs,
        )
        assert np.issubdtype(labels.dtype, np.integer)


def test_detect_beads_returns_intrinsic_physical_positions():
    bead_pixels = np.array(
        [
            [20, 22],
            [43, 41],
        ]
    )
    image = _make_bead_image(bead_pixels)

    spacing = {"y": 0.5, "x": 0.5}
    origin = {"y": 5.0, "x": -2.0}
    sim = si_utils.get_sim_from_array(
        da.from_array(image, chunks=(16, 16)),
        dims=["y", "x"],
        scale=spacing,
        translation=origin,
    )
    msim = msi_utils.get_msim_from_sim(
        sim,
        scale_factors=[{"y": 2, "x": 2}],
    )

    with dask.config.set(scheduler="synchronous"):
        positions = detection.detect_beads(
            msim,
            detection_func_kwargs={
                "target_size_physical": 2.0,
                "threshold_rel": 0.3,
            },
        )

    expected = np.column_stack(
        [
            origin[dim] + bead_pixels[:, idim] * spacing[dim]
            for idim, dim in enumerate(["y", "x"])
        ]
    )
    detected = positions.values[np.argsort(positions.values[:, 0])]

    assert positions.dims == ("point_id", "dim")
    assert list(positions.coords["dim"].values) == ["y", "x"]
    assert positions.attrs["segmentation_scale"] == "scale0"
    assert detected.shape == expected.shape
    assert np.allclose(detected, expected, atol=max(spacing.values()))


def test_detect_beads_accepts_custom_detection_func():
    def threshold_detect(image, spacing, threshold):
        return label(image > threshold)[0]

    bead_pixels = np.array(
        [
            [11, 13],
            [42, 38],
        ]
    )
    image = np.zeros((64, 64), dtype=np.float32)
    image[tuple(bead_pixels.T)] = 5.0

    spacing = {"y": 2.0, "x": 3.0}
    origin = {"y": -4.0, "x": 7.0}
    sim = si_utils.get_sim_from_array(
        da.from_array(image, chunks=(16, 16)),
        dims=["y", "x"],
        scale=spacing,
        translation=origin,
    )
    msim = msi_utils.get_msim_from_sim(sim, scale_factors=[])

    positions = detection.detect_beads(
        msim,
        detection_func=threshold_detect,
        detection_func_kwargs={"threshold": 1.0},
        detection_overlap=0,
    )

    expected = np.column_stack(
        [
            origin[dim] + bead_pixels[:, idim] * spacing[dim]
            for idim, dim in enumerate(["y", "x"])
        ]
    )
    detected = positions.values[np.argsort(positions.values[:, 0])]

    assert positions.attrs["detection_func"] == "threshold_detect"
    assert detected.shape == expected.shape
    assert np.allclose(detected, expected)


def test_detect_beads_keeps_chunk_boundary_label_once():
    def threshold_detect(image, spacing, threshold):
        return label(image > threshold)[0]

    image = np.zeros((32, 32), dtype=np.float32)
    image[14:18, 10:14] = 5.0

    sim = si_utils.get_sim_from_array(
        da.from_array(image, chunks=(16, 16)),
        dims=["y", "x"],
        scale={"y": 1.0, "x": 1.0},
        translation={"y": 0.0, "x": 0.0},
    )
    msim = msi_utils.get_msim_from_sim(sim, scale_factors=[])

    positions = detection.detect_beads(
        msim,
        detection_func=threshold_detect,
        detection_func_kwargs={"threshold": 1.0},
        detection_overlap=4,
    )

    assert positions.shape == (1, 2)
    assert np.allclose(positions.values[0], [15.5, 11.5])


def test_detect_beads_uses_max_detection_spacing_for_scale_selection():
    def empty_detect(image, spacing):
        return np.zeros_like(image, dtype=np.int64)

    sim = si_utils.get_sim_from_array(
        da.from_array(np.zeros((32, 32), dtype=np.float32), chunks=(16, 16)),
        dims=["y", "x"],
        scale={"y": 1.0, "x": 1.0},
        translation={"y": 0.0, "x": 0.0},
    )
    msim = msi_utils.get_msim_from_sim(
        sim,
        scale_factors=[{"y": 2, "x": 2}],
    )

    positions = detection.detect_beads(
        msim,
        detection_func=empty_detect,
        max_detection_spacing={"y": 2.0, "x": 2.0},
    )

    assert positions.attrs["segmentation_scale"] == "scale1"
    assert positions.shape == (0, 2)


def test_detect_beads_cupy_backend_matches_numpy():
    pytest.importorskip("cupy")

    bead_pixels = np.array(
        [
            [20, 22],
            [43, 41],
        ]
    )
    image = _make_bead_image(bead_pixels)

    sim = si_utils.get_sim_from_array(
        da.from_array(image, chunks=(16, 16)),
        dims=["y", "x"],
        scale={"y": 0.5, "x": 0.5},
        translation={"y": 5.0, "x": -2.0},
    )
    msim = msi_utils.get_msim_from_sim(
        sim,
        scale_factors=[],
    )
    kwargs = {
        "detection_func_kwargs": {
            "target_size_physical": 2.0,
            "threshold_rel": 0.3,
        },
    }

    numpy_positions = detection.detect_beads(
        msim,
        backend="numpy",
        **kwargs,
    )
    cupy_positions = detection.detect_beads(
        msim,
        backend="cupy",
        **kwargs,
    )

    numpy_values = numpy_positions.values[
        np.argsort(numpy_positions.values[:, 0])
    ]
    cupy_values = cupy_positions.values[
        np.argsort(cupy_positions.values[:, 0])
    ]

    assert cupy_positions.dims == numpy_positions.dims
    assert list(cupy_positions.coords["dim"].values) == list(
        numpy_positions.coords["dim"].values
    )
    assert cupy_values.shape == numpy_values.shape
    assert np.allclose(cupy_values, numpy_values)


def _make_subvoxel_bead_msim(ndim, chunks, dtype=np.float32, n_per_dim=4):
    """
    Beads at known sub-voxel positions in an image with anisotropic spacing.
    """
    dims = ["z", "y", "x"][-ndim:]
    spacing = np.array([0.9, 0.3, 0.25][-ndim:])
    origin = np.array([4.0, -3.0, 10.0][-ndim:])
    sigma = np.array([0.9, 0.5, 0.5][-ndim:])

    rng = np.random.default_rng(ndim)
    grid = np.stack(
        np.meshgrid(*[np.arange(n_per_dim)] * ndim, indexing="ij"), axis=-1
    ).reshape(-1, ndim)
    positions = 6 * (grid + 1) + rng.uniform(-1, 1, size=grid.shape)
    shape = tuple(np.ceil(6 * (n_per_dim + 1) / spacing).astype(int))

    image = np.zeros(shape)
    for position in positions:
        profiles = [
            np.exp(-0.5 * ((np.arange(n) * sp - pos) / si) ** 2)
            for n, sp, pos, si in zip(shape, spacing, position, sigma)
        ]
        bead = profiles[0]
        for profile in profiles[1:]:
            bead = np.multiply.outer(bead, profile)
        image += 200 * bead

    sim = si_utils.get_sim_from_array(
        da.from_array(image.astype(dtype), chunks=chunks),
        dims=dims,
        scale=dict(zip(dims, spacing)),
        translation=dict(zip(dims, origin)),
    )
    msim = msi_utils.get_msim_from_sim(sim, scale_factors=[])
    return msim, positions + origin, spacing


def _match_to_truth(detected, truth):
    distances, indices = cKDTree(detected).query(truth)
    assert len(detected) == len(truth)
    assert len(np.unique(indices)) == len(truth)
    return detected[indices] - truth


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_detect_beads_subvoxel_accuracy(ndim, dtype):
    msim, truth, spacing = _make_subvoxel_bead_msim(ndim, 32, dtype)
    kwargs = {
        "detection_func_kwargs": {
            "target_size_physical": 2.0,
            "threshold_rel": 0.3,
        },
    }

    errors = _match_to_truth(
        detection.detect_beads(msim, **kwargs).values, truth
    )
    voxel_errors = _match_to_truth(
        detection.detect_beads(msim, subvoxel=False, **kwargs).values, truth
    )

    rms = np.sqrt(np.mean((errors / spacing) ** 2, axis=0))
    voxel_rms = np.sqrt(np.mean((voxel_errors / spacing) ** 2, axis=0))
    assert np.all(rms < 0.08)
    assert np.all(voxel_rms > 0.2)
    # no systematic offset
    assert np.all(np.abs(np.mean(errors / spacing, axis=0)) < 0.03)


@pytest.mark.parametrize("ndim", [2, 3])
def test_detect_beads_subvoxel_is_independent_of_chunks(ndim):
    kwargs = {
        "detection_func_kwargs": {
            "target_size_physical": 2.0,
            "threshold_abs": 5.0,
        },
    }
    results = []
    for chunks in [1000, 13]:
        msim, _, _ = _make_subvoxel_bead_msim(ndim, chunks, n_per_dim=3)
        values = detection.detect_beads(msim, **kwargs).values
        results.append(values[np.lexsort(values.T.round(2))])

    assert len(results[0]) == 3**ndim
    np.testing.assert_allclose(results[0], results[1], atol=1e-4)


def test_detect_beads_reads_zarr_backed_images(tmp_path):
    msim, truth, spacing = _make_subvoxel_bead_msim(3, 32)
    path = str(tmp_path / "beads.zarr")
    ngff_utils.write_sim_to_ome_zarr(
        msi_utils.get_sim_from_msim(msim), path, overwrite=True
    )
    msim_zarr = ngff_utils.read_msim_from_ome_zarr(path)
    assert si_utils.is_xarray_zarr_backed(
        msi_utils.get_sim_from_msim(msim_zarr)
    )

    positions = detection.detect_beads(
        msim_zarr,
        detection_func_kwargs={
            "target_size_physical": 2.0,
            "threshold_rel": 0.3,
        },
    )
    errors = _match_to_truth(positions.values, truth)
    assert np.all(np.abs(errors) < 0.2 * spacing)


def test_detect_beads_near_image_border():
    # the second bead has its maximum on the outermost row
    image = np.zeros((40, 40), dtype=np.float32)
    image[2, 20] = image[0, 8] = image[30, 37] = 100
    msim = msi_utils.get_msim_from_sim(
        si_utils.get_sim_from_array(
            da.from_array(gaussian_filter(image, 1.0), chunks=20),
            dims=["y", "x"],
        ),
        scale_factors=[],
    )

    positions = detection.detect_beads(
        msim, detection_func_kwargs={"target_size_physical": 3.0}
    ).values
    positions = positions[np.argsort(positions[:, 0])]
    np.testing.assert_allclose(positions, [[2, 20], [30, 37]], atol=0.3)


def test_detect_beads_does_not_wrap_labels_of_uint8_images():
    # more objects per chunk than uint8 can count
    image = np.zeros((80, 80), dtype=np.uint8)
    image[2::4, 2::4] = 200
    msim = msi_utils.get_msim_from_sim(
        si_utils.get_sim_from_array(image, dims=["y", "x"]), scale_factors=[]
    )

    positions = detection.detect_beads(
        msim, detection_func=lambda image, spacing: label(image > 100)[0]
    ).values
    np.testing.assert_allclose(
        positions[np.lexsort(positions.T[::-1])], np.argwhere(image)
    )


def _paraboloid(shape, center, curvature):
    grid = np.stack(
        np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), axis=-1
    )
    delta = grid - np.array(center)
    return -np.einsum("...i,ij,...j", delta, np.array(curvature), delta)


def test_localize_peaks_is_exact_for_quadratic_functions():
    # not aligned with the axes
    curvature = [[1.0, 0.3, 0.1], [0.3, 0.6, 0.2], [0.1, 0.2, 0.8]]
    center = [5.3, 4.2, 6.6]
    response = _paraboloid((11, 11, 11), center, curvature)

    # also when starting several voxels away from the extremum
    positions, is_valid = detection._localize_peaks(
        response, np.array([[5, 4, 7], [3, 6, 5]])
    )
    assert np.all(is_valid)
    np.testing.assert_allclose(positions, [center, center])

    # duplicates are removed later on
    assert len(detection._remove_duplicate_points(positions)) == 1


def test_localize_peaks_discards_invalid_peaks():
    curvature = np.eye(2)

    # the peak is on the outermost voxels, or outside of the array
    for center in [[0.1, 4.0], [-3.0, 4.0]]:
        response = _paraboloid((9, 9), center, curvature)
        _, is_valid = detection._localize_peaks(
            response, np.array([[0, 4], [2, 4]])
        )
        assert not np.any(is_valid)

    # the extremum is further away than the maximum number of moves
    response = _paraboloid((40, 9), [30.0, 4.0], curvature)
    _, is_valid = detection._localize_peaks(response, np.array([[5, 4]]))
    assert not np.any(is_valid)

    # flat response: stay in place
    positions, is_valid = detection._localize_peaks(
        np.zeros((9, 9)), np.array([[4, 5]])
    )
    assert np.all(is_valid)
    np.testing.assert_array_equal(positions, [[4, 5]])


def test_localize_peaks_ignores_axes_without_neighbors():
    response = _paraboloid((1, 9, 9), [0.0, 4.3, 3.8], np.eye(3))
    positions, is_valid = detection._localize_peaks(
        response, np.array([[0, 4, 4]])
    )
    assert np.all(is_valid)
    np.testing.assert_allclose(positions, [[0, 4.3, 3.8]])
