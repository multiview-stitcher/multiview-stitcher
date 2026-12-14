import dask.array as da
import numpy as np
import scipy
from dask_image.ndinterp import affine_transform as dask_image_affine_transform
from scipy.ndimage import affine_transform

from multiview_stitcher import param_utils, spatial_image_utils

try:
    import cupy as cp
    import cupyx.scipy.ndimage
except ImportError:
    cp = None

# scipy < 1.16 warns on every affine_transform call with a 1-D matrix
SCIPY_QUIET_1D_MATRIX = tuple(
    int(v) for v in scipy.__version__.split(".")[:2]
) >= (1, 16)


def get_affine_in_pixels(
    affine, input_stack_properties, output_stack_properties
):
    """
    Convert a physical affine into pixel coordinates.

    Parameters
    ----------
    affine : array-like
        Homogeneous affine mapping output physical coordinates to input
        physical coordinates (``p`` in ``transform_sim``).
    input_stack_properties, output_stack_properties : dict
        Stack properties with (at least) "origin" and "spacing".

    Returns
    -------
    np.ndarray
        Homogeneous affine mapping output pixel indices to input pixel
        indices, as expected by scipy.ndimage.affine_transform.
    """
    # (mv_graph.get_spatial_dims_from_stack_properties would import mv_graph,
    # which imports this module)
    spatial_dims = [
        dim
        for dim in spatial_image_utils.SPATIAL_DIMS
        if dim in output_stack_properties["origin"]
    ]
    ndim = len(spatial_dims)

    affine = np.asarray(affine)
    matrix = affine[:ndim, :ndim]
    offset = affine[:ndim, ndim]

    # spacing matrices
    Sx = np.diag(
        [output_stack_properties["spacing"][dim] for dim in spatial_dims]
    )
    Sy = np.diag(
        [input_stack_properties["spacing"][dim] for dim in spatial_dims]
    )

    Ox = np.array(
        [output_stack_properties["origin"][dim] for dim in spatial_dims]
    )
    Oy = np.array(
        [input_stack_properties["origin"][dim] for dim in spatial_dims]
    )

    # scipy.ndimage.affine_transform maps output pixel coordinates back into
    # input pixel coordinates. Convert the physical transform into that pixel
    # coordinate system before passing it to the backend-specific resampler.
    matrix_prime = np.linalg.solve(Sy, np.dot(matrix, Sx))

    # Express both physical origins relative to the output origin. This avoids
    # subtracting two transformed, potentially very large global coordinates.
    local_input_origin = Oy - Ox
    local_offset = offset + np.dot(matrix - np.eye(ndim), Ox)
    offset_prime = np.linalg.solve(
        Sy,
        local_offset - local_input_origin,
    )

    # take care of floating point errors: round parameters to 10 decimals
    # TODO: This is a hack, we should find a better way to deal with floating
    # point errors. Could not reproduce the following error in a simple test yet:
    # In a fractal stitching task: fused output contained empty z slices.

    decimals = 10
    matrix_prime = np.around(matrix_prime, decimals=decimals)
    offset_prime = np.around(offset_prime, decimals=decimals)

    # Coordinates with a large origin can accumulate tiny rounding errors.
    # Snap only pixel offsets. Near-integer matrix coefficients can represent
    # genuine small rotations, scales, or shears that grow across large images.
    nearest_integer = np.round(offset_prime)
    near_integer = np.isclose(
        offset_prime, nearest_integer, rtol=0, atol=1e-6
    )
    offset_prime[near_integer] = nearest_integer[near_integer]

    affine_in_pixels = np.eye(ndim + 1)
    affine_in_pixels[:ndim, :ndim] = matrix_prime
    affine_in_pixels[:ndim, ndim] = offset_prime

    return affine_in_pixels


def get_integer_translation_slices(
    affine_in_pixels, input_shape, output_shape, order
):
    """
    Slices that replace resampling by copying, if the transform allows it.

    Resampling reduces to copying input pixels when the pixel affine is a
    translation and either
    - the translation is by whole pixels (any order: interpolation at pixel
      centers returns the pixel values), or
    - nearest neighbor interpolation is used (order 0, any translation).

    The slices reproduce scipy.ndimage.affine_transform with mode="constant":
    output pixel i maps to input coordinate c = i + offset, which is inside
    the input if 0 <= c <= n - 1, and order 0 reads the input pixel
    floor(c + 0.5).

    Parameters
    ----------
    affine_in_pixels : np.ndarray
        Output of ``get_affine_in_pixels``.
    input_shape, output_shape : sequence of int
    order : int
        Interpolation order.

    Returns
    -------
    (output_slices, input_slices) or None
        Tuples of slices such that ``output[output_slices]`` equals
        ``input[input_slices]``; all other output pixels lie outside of the
        input. None if the transform requires resampling.
    """
    ndim = len(output_shape)
    affine_in_pixels = np.asarray(affine_in_pixels)
    offset = param_utils.translation_from_affine(affine_in_pixels)
    # exact comparisons: get_affine_in_pixels already rounds and snaps
    is_translation = np.array_equal(
        affine_in_pixels[:ndim, :ndim], np.eye(ndim)
    )
    is_integer = np.array_equal(offset, np.round(offset))

    if not is_translation or (order > 0 and not is_integer):
        return None

    output_slices, input_slices = [], []
    for o, n_in, n_out in zip(offset, input_shape, output_shape):
        # python ints: shapes may be unsigned numpy ints, and shifts negative
        n_in, n_out = int(n_in), int(n_out)
        # output pixels whose input coordinate lies within [0, n_in - 1]
        start = max(int(np.ceil(-o)), 0)
        stop = min(int(np.floor(n_in - 1 - o)) + 1, n_out)
        if start >= stop:
            # no overlap: an empty slice copies nothing
            start = stop = 0
        # nearest input pixel (identical to o for whole pixel translations)
        shift = int(np.floor(o + 0.5))
        output_slices.append(slice(start, stop))
        input_slices.append(slice(start + shift, stop + shift))

    return tuple(output_slices), tuple(input_slices)


def diagonal_or_matrix(matrix):
    """
    The diagonal of a square matrix without off-diagonal terms, else the
    matrix.

    scipy.ndimage.affine_transform (and cupyx's) take a 1-D matrix as a
    diagonal matrix and then use a zoom/shift kernel instead of the general
    geometric transform. The results are the same up to float rounding.
    """
    if matrix is None:
        return matrix
    m = matrix.get() if hasattr(matrix, "get") else np.asarray(matrix)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        return matrix
    d = np.diagonal(m).copy()
    if np.any(m != np.diag(d)):
        return matrix
    return d


def transform_array(data, affine_in_pixels, output_shape, **affine_transform_kwargs):
    """
    Transform a numpy, cupy or dask array.

    Parameters
    ----------
    data : array-like
    affine_in_pixels : np.ndarray
        Output of ``get_affine_in_pixels``.
    output_shape : sequence of int
    **affine_transform_kwargs
        Passed to the backend affine_transform (e.g. order, mode, cval).

    Returns
    -------
    array-like
        Transformed array on the backend of the input.
    """
    ndim = len(output_shape)
    affine_transform_kwargs = {
        "matrix": affine_in_pixels[:ndim, :ndim],
        "offset": affine_in_pixels[:ndim, ndim],
        "output_shape": tuple(output_shape),
        "mode": "constant",
        "cval": 0.0,
        "order": 1,
    } | affine_transform_kwargs

    # spatial shape (data of a sim may carry leading singleton t and c axes)
    input_shape = tuple(data.shape[-ndim:])

    slices = None
    if affine_transform_kwargs["mode"] == "constant":
        slices = get_integer_translation_slices(
            affine_in_pixels,
            input_shape,
            output_shape,
            affine_transform_kwargs["order"],
        )

    if slices is not None:
        output_slices, input_slices = slices
        # The output grid samples exactly the input pixels: return the input.
        full = tuple(slice(0, n) for n in input_shape)
        if tuple(output_shape) == input_shape and (
            output_slices == input_slices == full
        ):
            return data
        # Otherwise copy the overlapping region instead of resampling (numpy
        # and cupy; dask arrays keep using dask_image below).
        if data.ndim == ndim and not isinstance(data, da.Array):
            xp = cp if cp is not None and isinstance(data, cp.ndarray) else np
            out = xp.full(
                output_shape, affine_transform_kwargs["cval"], dtype=data.dtype
            )
            out[output_slices] = data[input_slices]
            return out

    if isinstance(data, da.Array):
        return dask_image_affine_transform(data, **affine_transform_kwargs)

    is_cupy = cp is not None and isinstance(data, cp.ndarray)

    # Without rotation or shear, pass the diagonal: scipy and cupyx then
    # resample with zoom/shift instead of the general geometric transform,
    # which gives the same values (up to float rounding) faster for orders 0
    # and 1 (3x and 1.4x with scipy). It is slower for order 3.
    if affine_transform_kwargs["order"] <= 1 and (
        is_cupy or SCIPY_QUIET_1D_MATRIX
    ):
        affine_transform_kwargs["matrix"] = diagonal_or_matrix(
            affine_transform_kwargs["matrix"]
        )

    if is_cupy:
        # use cupyx.scipy.ndimage for affine transform
        matrix = cp.asarray(affine_transform_kwargs.pop("matrix"))
        return cupyx.scipy.ndimage.affine_transform(
            data, matrix=matrix, **affine_transform_kwargs
        )
    else:
        return affine_transform(data, **affine_transform_kwargs)


def transform_sim(
    sim,
    p=None,
    output_stack_properties=None,
    keep_transform_keys=False,
    input_spacing=None,
    **affine_transform_kwargs,
):
    """
    Transform a spatial image

    TODO: Need to have option to low pass filter
    before significantly reducing spacing, see
    https://computergraphics.stackexchange.com/questions/103/do-you-need-to-use-a-lowpass-filter-before-downsizing-an-image
    """

    ndim = spatial_image_utils.get_ndim_from_sim(sim)
    spatial_dims = spatial_image_utils.get_spatial_dims_from_sim(sim)

    if p is None:
        p = param_utils.identity_transform(ndim)

    if input_spacing is None:
        input_spacing = spatial_image_utils.get_spacing_from_sim(sim)

    affine_in_pixels = get_affine_in_pixels(
        p,
        input_stack_properties={
            "spacing": input_spacing,
            "origin": spatial_image_utils.get_origin_from_sim(sim),
        },
        output_stack_properties=output_stack_properties,
    )

    out_data = transform_array(
        spatial_image_utils._get_backend_data(sim),
        affine_in_pixels,
        output_shape=[
            output_stack_properties["shape"][dim] for dim in spatial_dims
        ],
        **affine_transform_kwargs,
    )

    sim = spatial_image_utils.to_spatial_image(
        out_data,
        dims=sim.dims,
        scale=output_stack_properties["spacing"],
        translation=output_stack_properties["origin"],
    )

    return sim


def transform_pts(pts, affine):
    """
    pts: (M, N)
    affine: (N+1, N+1)
    """
    pts = np.array(pts)
    pts = np.concatenate([pts, np.ones((pts.shape[0], 1))], axis=1)
    pts_t = np.array([np.dot(np.array(affine), pt) for pt in pts])
    pts_t = pts_t[:, :-1]

    return pts_t
