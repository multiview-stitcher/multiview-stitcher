import itertools

import dask
import dask.array as da
import numpy as np
import xarray as xr
from dask.utils import has_keyword
from scipy import ndimage
from scipy.spatial import cKDTree

from multiview_stitcher import msi_utils
from multiview_stitcher.misc_utils import requires_overlap
from multiview_stitcher import spatial_image_utils as si_utils

try:
    import cupy as cp
    import cupyx.scipy.ndimage as cupyx_ndimage
except ImportError:
    cp = None
    cupyx_ndimage = None


def _is_cupy_array(arr):
    return cp is not None and isinstance(arr, cp.ndarray)


def _as_numpy_array(arr, dtype=None):
    if _is_cupy_array(arr):
        arr = cp.asnumpy(arr)
    elif isinstance(arr, (list, tuple)):
        arr = [_as_numpy_array(item) for item in arr]
    return np.asarray(arr, dtype=dtype)


def _validate_label_array(labels):
    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError("detection_func must return an integer label array.")


def _get_quadratic_fit_offsets(response, positions):
    """
    Offsets, in voxels, from ``positions`` to the extrema of quadratic
    functions fitted to the ``3 x ... x 3`` neighborhoods of ``positions``.

    Gradient and Hessian are obtained by central finite differences. Axes with
    fewer than three voxels are not fitted and have an offset of zero.
    """
    ndim = response.ndim
    is_fitted = np.array(response.shape) >= 3

    def value(*steps):
        index = positions.copy()
        for axis, step in steps:
            index[:, axis] += step
        index = tuple(index.T)
        if _is_cupy_array(response):
            index = tuple(cp.asarray(ind) for ind in index)
        return _as_numpy_array(response[index], dtype=float)

    gradient = np.zeros((len(positions), ndim))
    hessian = np.tile(-np.eye(ndim), (len(positions), 1, 1))
    center = value()
    for i in np.flatnonzero(is_fitted):
        lower, upper = value((i, -1)), value((i, 1))
        gradient[:, i] = (upper - lower) / 2
        hessian[:, i, i] = upper - 2 * center + lower
        for j in np.flatnonzero(is_fitted[:i]):
            hessian[:, i, j] = hessian[:, j, i] = (
                value((i, 1), (j, 1))
                - value((i, 1), (j, -1))
                - value((i, -1), (j, 1))
                + value((i, -1), (j, -1))
            ) / 4

    # As in BigStitcher, stay in place if the Hessian is singular.
    offsets = np.zeros((len(positions), ndim))
    is_regular = np.all(np.isfinite(hessian), axis=(1, 2))
    is_regular[is_regular] = (
        np.linalg.matrix_rank(hessian[is_regular], hermitian=True) == ndim
    )
    offsets[is_regular] = -np.linalg.solve(
        hessian[is_regular], gradient[is_regular][..., np.newaxis]
    )[..., 0]
    return offsets


def _localize_peaks(response, peaks, max_num_moves=10, tolerance=0.01):
    """
    Localise peaks with sub-voxel precision, as done by BigStitcher.

    Reimplements the iterative n-dimensional quadratic fit of BigStitcher's
    interest point detection (``SubpixelLocalization`` in imglib2-algorithm),
    with the parameters used there: a quadratic is fitted around each peak. If
    its extremum is more than half a voxel away along any axis, the fit is
    repeated one voxel further in that direction. To avoid jumping back and
    forth between two voxels, the limit of half a voxel grows by ``tolerance``
    with every move.

    Parameters
    ----------
    response : array
        Detector response.
    peaks : numpy.ndarray
        Integer voxel positions of shape ``(n_peaks, ndim)``.
    max_num_moves : int, optional
        Maximum number of fits per peak.
    tolerance : float, optional
        Increase of the accepted offset per move, in voxels.

    Returns
    -------
    positions : numpy.ndarray
        Sub-voxel positions of shape ``(n_peaks, ndim)``.
    is_valid : numpy.ndarray
        False for peaks for which the fit did not converge, or moved to the
        outermost voxels of ``response``. BigStitcher discards these.
    """
    shape = np.array(response.shape)
    lower = np.where(shape >= 3, 1, 0)
    upper = np.where(shape >= 3, shape - 2, shape - 1)

    current = np.array(peaks, dtype=int)
    positions = current.astype(float)
    is_valid = np.zeros(len(current), dtype=bool)
    active = np.arange(len(current))

    for num_moves in range(max_num_moves):
        is_inside = np.all(
            (current[active] >= lower) & (current[active] <= upper), axis=1
        )
        active = active[is_inside]
        if len(active) == 0:
            break

        offsets = _get_quadratic_fit_offsets(response, current[active])
        moves = np.where(
            np.abs(offsets) > 0.5 + num_moves * tolerance,
            np.sign(offsets),
            0,
        ).astype(int)
        is_stable = ~np.any(moves, axis=1)

        stable = active[is_stable]
        positions[stable] = current[stable] + offsets[is_stable]
        is_valid[stable] = True

        active = active[~is_stable]
        current[active] += moves[~is_stable]

    return positions, is_valid


def _remove_duplicate_points(points, max_distance=0.001):
    """
    Keep the first of points that are within ``max_distance`` (in voxels, along
    every axis) of each other, as peaks can move to the same position during
    sub-voxel localisation.
    """
    if len(points) < 2:
        return points
    keep = np.ones(len(points), dtype=bool)
    pairs = cKDTree(points).query_pairs(max_distance, p=np.inf)
    for first, second in sorted(pairs):
        if keep[first]:
            keep[second] = False
    return points[keep]


def _detect_points_in_block(
    image,
    detection_func,
    spacing,
    detection_func_kwargs,
    core_slices,
    block_slices,
    backend,
    subvoxel,
):
    """
    Detect the points of one block, in pixel coordinates of the full image.

    The block extends beyond its core region (by the detection overlap, within
    the image). Each object is reported by the block whose core region contains
    its label centroid, so that objects in overlaps are reported once.
    """
    if isinstance(image, xr.DataArray):
        image = si_utils._materialize_xarray_zarr_backend(image)
    block = (
        cp.asarray(image) if backend == "cupy" else _as_numpy_array(image)
    ).astype(np.float32)  # copies, so that detection_func can modify it

    result = detection_func(block, spacing, **detection_func_kwargs)
    labels, response = result if subvoxel else (result, None)
    _validate_label_array(labels)
    if labels.shape != block.shape:
        raise ValueError(
            "detection_func must return a label array of the shape of the "
            f"image. Got {labels.shape}, expected {block.shape}."
        )

    ndim = labels.ndim
    label_ids = np.unique(labels)
    label_ids = label_ids[label_ids > 0]
    if len(label_ids) == 0:
        return np.empty((0, ndim), dtype=float)

    ndi = cupyx_ndimage if _is_cupy_array(labels) else ndimage
    block_start = np.array([sl.start for sl in block_slices])
    points = block_start + _as_numpy_array(
        # passing the integer label array prevents cupy from complaining
        # about slow implementation
        ndi.center_of_mass(labels, labels=labels, index=label_ids),
        dtype=float,
    ).reshape(-1, ndim)

    is_in_core = np.all(
        [
            (points[:, idim] >= sl.start) & (points[:, idim] < sl.stop)
            for idim, sl in enumerate(core_slices)
        ],
        axis=0,
    )
    points = points[is_in_core]
    if response is None or len(points) == 0:
        return points

    # Start from the voxel with the highest response within each label.
    peaks = _as_numpy_array(
        ndi.maximum_position(response, labels=labels, index=label_ids),
        dtype=int,
    ).reshape(-1, ndim)[is_in_core]
    points, is_valid = _localize_peaks(response, peaks)
    return block_start + points[is_valid]


def _detect_points_in_chunks(
    sim,
    detection_func,
    spacing,
    detection_func_kwargs,
    overlap,
    backend,
    subvoxel,
):
    """
    Apply ``detection_func`` chunk by chunk to a spatial image and return the
    detected points in pixel coordinates.
    """
    if si_utils.is_xarray_zarr_backed(sim):
        # Each block lazily reads its region from zarr.
        preferred_chunks = si_utils._get_preferred_chunks(sim)
        chunks = da.core.normalize_chunks(
            tuple(preferred_chunks[dim] for dim in sim.dims), sim.shape
        )
        image = sim
    elif si_utils.is_dask_backed_dataarray(sim):
        image = sim.data
        chunks = image.chunks
    else:
        image = sim.data
        chunks = [(size,) for size in sim.shape]

    core_slices_by_dim = []
    for dim_chunks in chunks:
        stops = np.cumsum(dim_chunks).tolist()
        core_slices_by_dim.append(
            [slice(start, stop) for start, stop in zip([0] + stops, stops)]
        )

    point_tasks = []
    for core_slices in itertools.product(*core_slices_by_dim):
        block_slices = tuple(
            slice(max(0, sl.start - depth), min(size, sl.stop + depth))
            for sl, depth, size in zip(core_slices, overlap, sim.shape)
        )
        point_tasks.append(
            dask.delayed(_detect_points_in_block, pure=False)(
                image[block_slices],
                detection_func,
                spacing,
                detection_func_kwargs,
                core_slices,
                block_slices,
                backend,
                subvoxel,
            )
        )

    points = dask.compute(*point_tasks)
    points = np.concatenate([np.empty((0, sim.ndim)), *points], axis=0)
    return _remove_duplicate_points(points) if subvoxel else points


def _normalize_target_size_physical(target_size_physical, ndim):
    if isinstance(target_size_physical, bool):
        raise TypeError(
            "target_size_physical must be a float or dict[str, float]."
        )
    if isinstance(target_size_physical, (int, float, np.integer, np.floating)):
        return tuple(float(target_size_physical) for _ in range(ndim))
    if isinstance(target_size_physical, dict):
        if len(target_size_physical) != ndim or not all(
            isinstance(dim, str) for dim in target_size_physical
        ):
            raise TypeError(
                "target_size_physical must be a float or dict[str, float]."
            )
        return tuple(float(size) for size in target_size_physical.values())
    raise TypeError(
        "target_size_physical must be a float or dict[str, float]."
    )


def _target_size_pixels(target_size_physical, spacing):
    spacing = tuple(float(sp) for sp in spacing)
    target_size_physical = _normalize_target_size_physical(
        target_size_physical, len(spacing)
    )
    return tuple(
        size / sp for size, sp in zip(target_size_physical, spacing)
    )


def _log_detect_required_overlap(kwargs):
    target_size = _target_size_pixels(
        kwargs["target_size_physical"], kwargs["spacing"]
    )
    ndim = len(target_size)
    sigma_pixels = {
        idim: max(0.5, float(size) / (2.0 * np.sqrt(ndim)))
        for idim, size in enumerate(target_size)
    }
    min_distance_pixels = {
        idim: max(1.0, float(size) / 2.0)
        for idim, size in enumerate(target_size)
    }
    return tuple(
        max(
            1,
            int(np.ceil(4 * sigma_pixels[idim] + min_distance_pixels[idim])),
        )
        for idim in range(ndim)
    )


@requires_overlap(_log_detect_required_overlap)
def log_detect(
    image,
    spacing,
    target_size_physical,
    threshold_rel=0.2,
    threshold_abs=None,
    max_neigh_intensity=None,
    max_neigh_sample_size=None,
    max_neigh_sigma=None,
    return_response=False,
):
    """
    Detect bright beads in an in-memory array using Laplacian-of-Gaussian.

    Parameters
    ----------
    image : numpy.ndarray
        Input image. Only spatial dimensions should be present.
    spacing : tuple[float, ...]
        Pixel spacing for each image axis.
    target_size_physical : float or dict[str, float]
        Expected bead diameter in physical units. A float is applied to every
        axis; a dict can provide axis-specific values.
    threshold_rel : float, optional
        Relative threshold applied to the maximum LoG response when
        ``threshold_abs`` is not provided. Defaults to ``0.2``.
    threshold_abs : float or None, optional
        Absolute LoG response threshold. If provided, ``threshold_rel`` is
        ignored.
    max_neigh_intensity : float or None, optional
        If provided, the minimum pixel intensity in a neighborhood around each
        candidate detection must be less than this value for the candidate to be
        accepted. This can help filter out detections within the interior of bright objects.
    max_neigh_sample_size : float or dict[str, float] or None, optional
        Specifies the size of the neighborhood used to compute the minimum pixel intensity
    max_neigh_sigma : float or dict[str, float] or None, optional
        If provided, intensities are smoothed with a Gaussian filter before computing
        the minimum in the neighborhood. The sigma of the Gaussian filter is specified in physical units.
    return_response : bool, optional
        If True, also return the LoG response, which ``detect_beads`` uses to
        localise detections with sub-voxel precision. By default False.

    Returns
    -------
    numpy.ndarray or tuple[numpy.ndarray, numpy.ndarray]
        Integer label array with the same shape as ``image``. ``0`` is
        background, and positive labels identify LoG-response local maxima.
        If ``return_response`` is True, a tuple ``(labels, response)``.
    """

    is_cupy = _is_cupy_array(image)
    ndi = cupyx_ndimage if is_cupy else ndimage
    target_size = _target_size_pixels(target_size_physical, spacing)
    if len(target_size) != image.ndim:
        raise ValueError(
            "spacing and target_size_physical must match image.ndim."
        )

    sigma_pixels = tuple(
        max(0.5, size / (2.0 * np.sqrt(image.ndim)))
        for size in target_size
    )
    min_distance_pixels = tuple(
        max(1.0, size / 2.0)
        for size in target_size
    )
    max_filter_size = tuple(
        2 * int(np.ceil(distance)) + 1
        for distance in min_distance_pixels
    )

    response = -ndi.gaussian_laplace(
        image.astype(np.float32, copy=False),
        sigma=sigma_pixels,
        mode="reflect",
    )
    response *= float(np.mean(sigma_pixels)) ** 2

    max_response = ndi.maximum_filter(
        response,
        size=max_filter_size,
        mode="reflect",
    )
    if threshold_abs is None:
        threshold_abs = np.nanmax(response) * threshold_rel

    detections = (
        (response == max_response)
        & (response > threshold_abs)
        & (response > 0)
    )

    if max_neigh_intensity is not None:
        if max_neigh_sigma is not None:

            max_neigh_sigma = _normalize_target_size_physical(
                max_neigh_sigma, image.ndim
            )

            max_neigh_sigma_pixels = tuple(
                si / sp for si, sp in zip(max_neigh_sigma, spacing)
            )

            sample_intensities = ndi.gaussian_filter(
                image.astype(np.float32, copy=False),
                sigma=max_neigh_sigma_pixels,
            )
        else:
            sample_intensities = image

        if max_neigh_sample_size is not None:

            max_neigh_sample_size = _normalize_target_size_physical(
                max_neigh_sample_size, image.ndim
            )
            min_filter_size_physical = max_neigh_sample_size
        else:
            min_filter_size_physical = _normalize_target_size_physical(
                target_size_physical, image.ndim
            )

        min_filter_size= [sip / sp
                for sip, sp in zip(min_filter_size_physical, spacing)]            
            
        min_sample_intensities = ndi.minimum_filter(
            sample_intensities,
            size=min_filter_size,
            mode="reflect",
        )
        detections &= (min_sample_intensities < max_neigh_intensity)

    labels = ndi.label(detections)[0]
    return (labels, response) if return_response else labels


def detect_beads(
    msim,
    detection_func=log_detect,
    detection_func_kwargs=None,
    detection_overlap=None,
    max_detection_spacing=None,
    backend=None,
    subvoxel=True,
):
    """
    Detect bright fiducial beads in a multiscale spatial image.

    This function provides the image plumbing: it selects one multiscale level,
    applies ``detection_func`` to the spatial image data, and converts the
    detected positions to intrinsic physical coordinates. Images are processed
    with overlap, so large images can be scanned chunk by chunk instead of
    materialising the full label image in memory.

    Parameters
    ----------
    msim : multiscale_spatial_image.MultiscaleSpatialImage
        Input multiscale spatial image. If non-spatial dimensions such as
        ``t`` or ``c`` are present, the first coordinate of each is used.
        Select a channel or time point before calling this function to process
        another field.
    detection_func : callable, optional
        Function applied to in-memory image blocks. It must accept
        ``image``, ``spacing`` as a tuple of floats, and additional keyword
        arguments, and return an integer label array. ``0`` is background and
        positive values identify objects. By default, ``log_detect`` is used.
        To support ``subvoxel`` localisation, the function additionally needs
        to accept ``return_response`` and, if it is True, return
        ``(labels, response)``, with ``response`` being an array of the shape
        of ``image`` that peaks at the object positions.
    detection_func_kwargs : dict or None, optional
        Additional keyword arguments passed to ``detection_func``.
    detection_overlap : int, dict[str, int], or None, optional
        Pixel overlap used when mapping ``detection_func`` over dask chunks.
        If ``None`` and the detection function exposes a ``required_overlap``
        attribute, that value is used. Otherwise no overlap is used.
    max_detection_spacing : float, dict[str, float], or None, optional
        Maximum spacing used to select the detection resolution level. If
        ``None``, ``scale0`` is used. Otherwise ``get_res_level_from_spacing``
        selects the coarsest resolution level whose spacing does not exceed
        this value.
    backend : {"numpy", "cupy"} or None, optional
        Compute backend to use. If "cupy" and CuPy is available, detection
        is performed on the GPU: the detection function is passed CuPy arrays
        and should return a CuPy array.
    subvoxel : bool, optional
        If True, localise each detection with sub-voxel precision using the
        same method as BigStitcher, i.e. an iterative n-dimensional quadratic
        fit to the detector response around its maximum. As in BigStitcher,
        detections are dropped if the fit does not converge or if their maximum
        is on the outermost voxels of the image. If False, or if ``detection_func`` does not accept
        ``return_response``, label centroids are reported, which for
        ``log_detect`` are whole-voxel positions. By default True.

    Returns
    -------
    xarray.DataArray
        Detected positions with dimensions ``("point_id", "dim")``. Columns
        follow the image spatial dimension order, and values are in intrinsic
        physical coordinates: ``origin + pixel_position * spacing``. The
        returned array can be passed directly to ``msi_utils.set_point_set`` or
        ``spatial_image_utils.set_point_set``.
    """

    if backend is None:
        backend = "numpy"
    elif backend not in ("numpy", "cupy"):
        raise ValueError(f"Unsupported backend: {backend}")
    if backend == "cupy" and cp is None:
        raise ImportError(
            "CuPy is not installed. Install it to use backend='cupy'."
        )

    if max_detection_spacing is None:
        scale_key = "scale0"
    else:
        sim0 = msi_utils.get_sim_from_msim(msim, scale="scale0")
        sdims0 = si_utils.get_spatial_dims_from_sim(sim0)
        max_detection_spacing = si_utils.normalize_to_spatial_dict(
            max_detection_spacing, sdims0, "max_detection_spacing"
        )
        res_level = msi_utils.get_res_level_from_spacing(
            msim, max_detection_spacing
        )
        scale_key = f"scale{res_level}"

    # Load the chosen level as a single spatial field (drop t/c if present).
    sim = msi_utils.get_sim_from_msim(msim, scale=scale_key)
    sim = si_utils.get_sim_field(sim)

    sdims = si_utils.get_spatial_dims_from_sim(sim)
    spacing = si_utils.get_spacing_from_sim(sim)
    spacing_tuple = tuple(spacing[dim] for dim in sdims)
    origin = si_utils.get_origin_from_sim(sim)

    detection_func_kwargs = (
        dict(detection_func_kwargs)
        if detection_func_kwargs is not None
        else {}
    )

    if detection_overlap is not None and not isinstance(
        detection_overlap, (int, dict)
    ):
        raise TypeError(
            f"detection_overlap must be an int, a dict, or None; "
            f"got {type(detection_overlap).__name__}."
        )

    # Determine how many pixels of overlap are needed between dask chunks so
    # that detection results near chunk boundaries are not clipped.
    if detection_overlap is None and hasattr(
        detection_func, "required_overlap"
    ):
        required = detection_func.required_overlap(
            detection_func_kwargs | {"spacing": spacing_tuple}
        )
        detection_overlap = (
            required
            if isinstance(required, dict)
            else dict(zip(sdims, required))
        )
    if detection_overlap is None:
        detection_overlap = 0
    detection_overlap = si_utils.normalize_to_spatial_dict(
        detection_overlap, sdims, "detection_overlap"
    )
    detection_overlap = tuple(
        int(np.ceil(detection_overlap[dim])) for dim in sdims
    )

    if has_keyword(detection_func, "return_response"):
        detection_func_kwargs["return_response"] = subvoxel
    else:
        subvoxel = False
    if subvoxel:
        # The sub-voxel fit uses the neighbors of a peak and can move away from
        # it, rarely by more than two voxels.
        detection_overlap = tuple(depth + 2 for depth in detection_overlap)

    point_indices = _detect_points_in_chunks(
        sim,
        detection_func,
        spacing_tuple,
        detection_func_kwargs,
        detection_overlap,
        backend,
        subvoxel,
    )

    positions = np.empty((len(point_indices), len(sdims)), dtype=float)
    for idim, dim in enumerate(sdims):
        positions[:, idim] = (
            origin[dim] + point_indices[:, idim] * spacing[dim]
        )

    return xr.DataArray(
        positions,
        dims=["point_id", "dim"],
        coords={"dim": sdims},
        name="position",
        attrs={
            "segmentation_scale": scale_key,
            "detection_func": getattr(
                detection_func,
                "__name__",
                str(detection_func),
            ),
        },
    )
