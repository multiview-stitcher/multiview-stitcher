import inspect
import logging
import warnings
from contextlib import contextmanager

import numpy as np

try:
    import cupy as cp
except ImportError:
    cp = None


class DisableLogger:
    def __enter__(self):
        logging.disable(logging.CRITICAL)

    def __exit__(self, exit_type, exit_value, exit_traceback):
        logging.disable(logging.NOTSET)


def clear_cupy_memory():
    """Release unused CuPy allocations and FFT plan cache entries."""

    try:
        import cupy as cp
    except ImportError:
        cp = None

    import gc

    gc.collect()

    if cp is None:
        return False

    cp.get_default_memory_pool().free_all_blocks()

    pinned_memory_pool = cp.get_default_pinned_memory_pool()
    if pinned_memory_pool is not None:
        pinned_memory_pool.free_all_blocks()

    fft_plan_cache = cp.fft.config.get_plan_cache()
    if fft_plan_cache is not None:
        fft_plan_cache.clear()

    return True


#: Compute backends accepted by ``backend=`` parameters.
BACKENDS = ("numpy", "cupy")


def resolve_backend(backend):
    """
    Validate the name of a compute backend.

    Parameters
    ----------
    backend : str or None
        "numpy", "cupy" or None (equivalent to "numpy").

    Returns
    -------
    str
        "numpy" or "cupy".

    Raises
    ------
    ValueError
        If the name is not a known backend. Without this check a misspelled
        or unsupported name would silently run on NumPy.
    ImportError
        If the backend's library is not installed.
    """
    if backend is None:
        return "numpy"
    if backend not in BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r}. Expected one of: "
            + ", ".join(repr(name) for name in BACKENDS)
            + "."
        )
    if backend == "cupy" and cp is None:
        raise ImportError(
            "CuPy is not installed. Install it to use backend='cupy'."
        )
    return backend


class BackendFallbackWarning(UserWarning):
    """A computation left the requested compute backend and ran on the host."""


_backend_fallback_warned = set()


def _warn_backend_fallback(key, message):
    """Emit a BackendFallbackWarning once per key and process."""
    if key in _backend_fallback_warned:
        return
    _backend_fallback_warned.add(key)
    warnings.warn(message, BackendFallbackWarning, stacklevel=3)


def supports_backend_arrays(func):
    """
    Mark an extension function as handling non-NumPy (e.g. CuPy) arrays.

    Custom functions passed to ``fuse`` (``fusion_func``, ``weights_func``)
    without this marker are assumed to be written for NumPy: if they fail on
    the arrays of another backend, they are called again with host copies
    and a :class:`BackendFallbackWarning` is emitted once. Functions with
    the marker are called as they are and their errors propagate.

    Examples
    --------
    >>> @supports_backend_arrays
    ... def my_fusion(transformed_views):
    ...     return np.nanmax(transformed_views, axis=0)  # dispatches to CuPy
    """
    func.supports_backend_arrays = True
    return func


def _is_device_array(value):
    return cp is not None and isinstance(value, cp.ndarray)


def _to_host(value):
    if isinstance(value, (list, tuple)):
        return type(value)(_to_host(v) for v in value)
    return cp.asnumpy(value) if _is_device_array(value) else value


def _to_device(value):
    return cp.asarray(value)


def _has_device_array(value):
    if isinstance(value, (list, tuple)):
        return any(_has_device_array(v) for v in value)
    return _is_device_array(value)


def call_with_host_fallback(func, kwargs, wrapper=None):
    """
    Call ``func(**kwargs)``, falling back to the host for device arrays.

    With NumPy inputs ``func`` is called as it is. With device (CuPy) array
    inputs the behavior depends on whether ``func`` is marked with
    :func:`supports_backend_arrays`:

    - not marked: if the call raises a TypeError (e.g. NumPy code refusing an
      implicit device-to-host conversion), it is repeated with host copies
      of all array arguments and a :class:`BackendFallbackWarning` is emitted
      once.
    - marked: errors propagate.

    In both cases a NumPy result for device inputs is copied back to the
    device, with a warning, so the caller gets the kind of array it passed.
    To fail instead of falling back, turn the warning into an error::

        warnings.simplefilter("error", BackendFallbackWarning)

    Parameters
    ----------
    func : Callable
    kwargs : dict
        Keyword arguments of the call.
    wrapper : Callable, optional
        If given, the call is ``wrapper(func, **kwargs)``.
    """
    # the marker and the name are those of the function itself, also if it
    # is passed as a functools.partial
    inner = func
    while hasattr(inner, "func") and not hasattr(inner, "__name__"):
        inner = inner.func
    name = getattr(inner, "__name__", str(inner))
    declared = getattr(
        func,
        "supports_backend_arrays",
        getattr(inner, "supports_backend_arrays", False),
    )

    def call(call_kwargs):
        if wrapper is None:
            return func(**call_kwargs)
        return wrapper(func, **call_kwargs)

    if not _has_device_array(list(kwargs.values())):
        return call(kwargs)

    try:
        result = call(kwargs)
    except TypeError:
        if declared:
            raise
        _warn_backend_fallback(
            (name, "host-retry"),
            f"'{name}' failed on the arrays of the compute backend and is "
            "called with host copies instead (a copy to the host and back "
            "per call). To run it on the backend, write it for the input "
            "arrays' library and mark it with "
            "multiview_stitcher.fusion.supports_backend_arrays.",
        )
        result = call({k: _to_host(v) for k, v in kwargs.items()})
        if isinstance(result, np.ndarray):
            result = _to_device(result)
        return result

    if isinstance(result, np.ndarray):
        if declared:
            message = (
                f"'{name}' returned a NumPy array for the arrays of the "
                "compute backend although it is marked with "
                "supports_backend_arrays."
            )
        else:
            message = (
                f"'{name}' returned a NumPy array for the arrays of the "
                "compute backend: it copied to the host on the way."
            )
        _warn_backend_fallback((name, "host-return"), message)
        result = _to_device(result)

    return result


@contextmanager
def temporary_log_level(logger, level):
    """
    Use in notebooks:

    import logging, sys
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        stream=sys.stdout,
        force=True)

    with temporary_log_level(logging.getLogger('multiview_stitcher'), logging.DEBUG):
        ...

    """
    old_level = logger.level
    logger.setLevel(level)
    yield
    logger.setLevel(old_level)


from itertools import islice


def requires_overlap(overlap_fn):
    """
    Decorator that attaches a required-overlap calculator to a fusion or
    weights function.

    ``overlap_fn`` receives a dict of the function's fully-resolved keyword
    arguments (defaults merged with whatever the caller passes) and must
    return the required overlap in pixels as an int.

    Example
    -------
    >>> @requires_overlap(lambda kwargs: 2 * kwargs["sigma_2"])
    ... def my_weights_func(transformed_views, blending_weights, sigma_2=11):
    ...     ...

    The decorator preserves the original function's signature and name, and
    attaches a ``required_overlap(kwargs)`` attribute that can be called
    from ``fuse()`` via::

        if hasattr(func, "required_overlap"):
            overlap = func.required_overlap(func_kwargs or {})
    """
    def decorator(func):
        sig = inspect.signature(func)

        def required_overlap(kwargs):
            defaults = {
                k: v.default
                for k, v in sig.parameters.items()
                if v.default is not inspect.Parameter.empty
            }
            return overlap_fn({**defaults, **(kwargs or {})})

        func.required_overlap = required_overlap
        return func

    return decorator


def requires_source_shrinkage(shrinkage_fn):
    """
    Decorator that attaches a source-shrinkage calculator to a fusion function.

    ``shrinkage_fn`` receives a dict of the function's fully-resolved keyword
    arguments (defaults merged with whatever the caller passes) and must
    return the required source shrinkage as a float (isotropic, in physical
    units) or as a dict mapping dimension names to floats (per-dimension).

    The shrinkage causes blending weights to reach zero that many physical
    units *before* the input view borders, preventing border artefacts from
    convolution-based operations (e.g. multi-view deconvolution with a PSF).

    Example
    -------
    >>> @requires_source_shrinkage(lambda kwargs: kwargs["border_exclusion"])
    ... def my_fusion_func(transformed_views, blending_weights,
    ...                    border_exclusion=5.0):
    ...     ...

    The decorator preserves the original function's signature and name, and
    attaches a ``required_source_shrinkage(kwargs)`` attribute that can be
    called from ``fuse()`` via::

        if hasattr(func, "required_source_shrinkage"):
            shrink_distance = func.required_source_shrinkage(func_kwargs or {})
    """
    def decorator(func):
        sig = inspect.signature(func)

        def required_source_shrinkage(kwargs):
            defaults = {
                k: v.default
                for k, v in sig.parameters.items()
                if v.default is not inspect.Parameter.empty
            }
            return shrinkage_fn({**defaults, **(kwargs or {})})

        func.required_source_shrinkage = required_source_shrinkage
        return func

    return decorator


def ndindex_batches(nblocks, batch_size):
    it = np.ndindex(*nblocks)
    while True:
        batch = list(islice(it, batch_size))
        if not batch:
            break
        yield batch


def process_batch_using_ray(func, block_ids, num_cpus=4):
    """
    Process a batch of block_ids using ray for parallelization.
    """

    try:
        import ray
    except ImportError:
        raise ImportError("Please install ray to use this function.")

    if not ray.is_initialized():
        ray.init(
            include_dashboard=True,  # make sure the dashboard starts
            # dashboard_port=8265,      # optional: specify port
            num_cpus=num_cpus
        )

    futures = [ray.remote(func).remote(block_id) for block_id in block_ids]
    ray.get(futures)

    return


def process_batch_using_joblib(
    func,
    block_ids,
    n_jobs=4,
    backend='loky',
    ):
    """
    A batch function that uses joblib for parallel processing.
    1. func: function to apply to each block_id
    2. block_ids: list of block IDs to process
    3. n_jobs: number of parallel jobs to run
    4. backend: joblib backend to use ('threading' or 'loky' (default) for multiprocessing)
    """

    try:
        from joblib import Parallel, delayed
    except ImportError:
        raise ImportError("Please install joblib to use this function.")

    Parallel(
        n_jobs=n_jobs,
        backend=backend
        )(
        delayed(func)(block_id) for block_id in block_ids
    )
    return


def process_batch_using_dask(
    func,
    block_ids,
    compute_kwargs=None,
):
    """
    Process a batch of block_ids using an existing dask.distributed client.
    """

    from dask import delayed, compute

    if compute_kwargs is None:
        compute_kwargs = {}

    func_delayed = delayed(func)
    
    compute([
        func_delayed(block_id) for block_id in block_ids
    ],
    **compute_kwargs
    )

    return


_process_scheduler_supported = None


def supports_process_scheduler():
    """Whether dask's ``scheduler="processes"`` can run here.

    WebAssembly runtimes (Pyodide, JupyterLite) have no process support at all,
    so attempting it there only produces a failed spawn per call. The result is
    cached because this never changes within an interpreter.
    """
    global _process_scheduler_supported

    if _process_scheduler_supported is None:
        import sys

        if sys.platform == "emscripten":
            _process_scheduler_supported = False
        else:
            try:
                import multiprocessing

                multiprocessing.get_context("spawn")
                _process_scheduler_supported = True
            except Exception:  # noqa: BLE001 - any failure means "not usable"
                _process_scheduler_supported = False

    return _process_scheduler_supported
