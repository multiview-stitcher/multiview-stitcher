"""Multi-view deconvolution fusion."""

import logging
import threading
from enum import Enum

import numpy as np
from scipy.ndimage import binary_erosion as _scipy_binary_erosion
from scipy import fft as _scipy_fft
from scipy.ndimage import convolve as _scipy_convolve
from scipy.ndimage import gaussian_filter as _scipy_gaussian_filter

try:
    import cupy as cp
    import cupyx.scipy.ndimage as _cupyx_ndimage
except ImportError:
    cp = None

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# PSF type enum
# ---------------------------------------------------------------------------

class PSFType(str, Enum):
    """Compound back-projection kernel type.

    Controls how the back-projection kernel ``kernel2`` is derived from the
    per-view PSFs.  See Preibisch et al. 2014 (Supplementary) for derivations.
    """

    EFFICIENT_BAYESIAN = "EFFICIENT_BAYESIAN"
    """Full compound kernel (most accurate; recommended default):

    ``kernel2_v = normalise( flip(PSF_v) · ∏_{w≠v} (flip(PSF_v) ⊛ PSF_w ⊛ flip(PSF_w)) )``
    """

    OPTIMIZATION_I = "OPTIMIZATION_I"
    """Simplified compound kernel (faster):

    ``kernel2_v = flip( normalise( PSF_v · ∏_{w≠v} (flip(PSF_v) ⊛ PSF_w) ) )``
    """

    OPTIMIZATION_II = "OPTIMIZATION_II"
    """Exponential kernel (fastest):

    ``kernel2_v = flip( normalise( PSF_v ^ n_views ) )``
    """

    INDEPENDENT = "INDEPENDENT"
    """Standard Richardson-Lucy per view; no cross-view coupling:

    ``kernel2_v = flip(PSF_v)``
    """


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _binary_erosion(mask, iterations=1):
    """Erode a boolean mask, dispatching to cupy when appropriate."""
    if cp is not None and isinstance(mask, cp.ndarray):
        return _cupyx_ndimage.binary_erosion(mask, iterations=iterations, border_value=1, brute_force=True)
    return _scipy_binary_erosion(mask, iterations=iterations, border_value=1, brute_force=True)


def _convolve(arr, kernel, mode="mirror", cval=0.0):
    """Convolve *arr* with *kernel*, dispatching to cupy when appropriate.

    Kernels may be numpy arrays even when *arr* is a cupy array; the
    conversion is handled here so callers need not think about devices.
    """
    if cp is not None and isinstance(arr, cp.ndarray):
        return _cupyx_ndimage.convolve(
            arr, cp.asarray(kernel), mode=mode, cval=cval
        )
    return _scipy_convolve(arr, kernel, mode=mode, cval=cval)


# Kernels with more taps than this are convolved through the FFT when
# ``convolution="auto"``. Direct convolution costs one multiply-add per tap
# and voxel, the FFT (with the kernel's transform reused across the
# iterations) a fixed few passes over the padded block. Measured
# 2026-10-05 on float32 blocks of 128^3 and 256^3, mirror boundary:
# on the CPU (scipy, one thread) the FFT is level at 27 taps and 4.8x
# faster at 125; on an RTX 2080 Ti (CuPy) direct is faster at 27 taps and
# the FFT 1.6-2x faster at 125. The library's estimated PSF at half the
# multiview dataset's resolution has 475 taps: 22-28x (CPU) and 5-7x
# (GPU) in favour of the FFT.
FFT_MIN_TAPS = 64


def _get_fft_min_taps():
    """Kernel size (taps) above which ``convolution="auto"`` uses the FFT."""
    return FFT_MIN_TAPS


def _odd_kernel(kernel):
    """Pad *kernel* with zeros at the end of every even axis.

    ``scipy.ndimage.convolve`` centres a kernel of size k at index k // 2;
    a trailing zero keeps that centre and makes the size odd, which the FFT
    path assumes.
    """
    pad = [(0, 1 - (n % 2)) for n in kernel.shape]
    if any(p[1] for p in pad):
        kernel = np.pad(kernel, pad)
    return kernel


def _scipy_r2c_c2r():
    """SciPy's own r2c / c2r with an output argument, or None.

    ``scipy.fft.rfftn`` and ``irfftn`` call these with ``out=None``, so every
    call maps a fresh array of the transform's size, which the kernel faults
    in and zeroes anew (with NumPy's huge-page advice, compacting memory to do
    so; 2026-10-17). Called directly with reusable outputs they compute the
    same transforms with the same arguments. Private SciPy API (ducc, SciPy
    1.18): without it, or with another signature, the public functions are
    used, and the test compares both bit for bit.
    """
    try:
        from scipy.fft._duccfft import pyduccfft as pfft
        from scipy.fft._duccfft.helper import _normalization, _workers
    except ImportError:
        return None
    return pfft.r2c, pfft.c2r, _normalization, _workers


_R2C_C2R = _scipy_r2c_c2r()


class _FFTWorkspace:
    """Buffers shared by the convolvers of one deconvolution (NumPy only).

    One padded input, one spectrum and one output per transform shape, instead
    of one input per convolver and two fresh arrays per call. A convolver's
    result is then a view of the shared output, valid until the next call of
    any convolver on the same workspace: only for callers that consume each
    result before the next convolution (the in-place host paths).
    """

    def __init__(self):
        self._bufs = {}

    def get(self, key, shape, dtype, zero=False):
        k = (key, tuple(shape), np.dtype(dtype).str)
        if k not in self._bufs:
            self._bufs[k] = (np.zeros if zero else np.empty)(shape, dtype=dtype)
        return self._bufs[k]


# The kernels' spectra at a block's transform shape, shared by every chunk of a
# deconvolution: they depend only on the kernel and the shape, and each chunk in
# flight computed and held its own (ten per chunk for five views, 3.2 GB for the
# matched multiview deconvolution's 388 x 268 x 384 blocks: half a chunk's memory,
# which held the host at 11 chunks in flight instead of 16; 2026-10-19). Read-only
# once stored; bounded by bytes, least recently used out first.
_SPECTRUM_CACHE = {}
_SPECTRUM_CACHE_LOCK = threading.Lock()
SPECTRUM_CACHE_MAX_BYTES = 8 * 2**30


def _get_spectrum_cache_max_bytes():
    """Bytes of kernel spectra a process keeps for later chunks."""
    return SPECTRUM_CACHE_MAX_BYTES


def _spectrum_cache_bytes():
    with _SPECTRUM_CACHE_LOCK:
        return sum(v.nbytes for v in _SPECTRUM_CACHE.values())


def _cached_kernel_spectrum(kernel, fshape, compute):
    """The spectrum of *kernel* at *fshape* (NumPy), from the shared cache or computed once by *compute*."""
    import hashlib

    key = (hashlib.sha1(np.ascontiguousarray(kernel).tobytes()).hexdigest(), kernel.shape, tuple(fshape))
    with _SPECTRUM_CACHE_LOCK:
        kf = _SPECTRUM_CACHE.pop(key, None)
        if kf is not None:
            _SPECTRUM_CACHE[key] = kf   # most recently used last
            return kf
    kf = compute()
    kf.flags.writeable = False
    with _SPECTRUM_CACHE_LOCK:
        kf = _SPECTRUM_CACHE.setdefault(key, kf)
        total = sum(v.nbytes for v in _SPECTRUM_CACHE.values())
        while total > _get_spectrum_cache_max_bytes() and len(_SPECTRUM_CACHE) > 1:
            old = _SPECTRUM_CACHE.pop(next(iter(_SPECTRUM_CACHE)))
            total -= old.nbytes
    return kf


class _FFTConvolver:
    """Convolve blocks of one shape with one kernel through the FFT.

    The result equals ``scipy.ndimage.convolve(arr, kernel, mode=mode,
    cval=cval)`` for ``mode`` in {"mirror", "constant"}: the block is padded
    by the kernel's half-width as ndimage extends it, convolved circularly
    over a length at least the padded size, and the valid part kept (the
    wrap-around only reaches the discarded margin). The kernel's transform
    is computed once and reused for every block of the same shape, which
    the deconvolution's iterations are. On mutable arrays (NumPy, CuPy) the
    padded block is written straight into a zeroed buffer of the
    transform's size, reused between calls; with a ``workspace`` (NumPy) that
    buffer, the spectrum and the output are shared with the workspace's other
    convolvers and nothing of the block's size is allocated per call.
    """

    def __init__(self, kernel, mode="mirror", cval=0.0, workers=None, workspace=None):
        self.kernel = _odd_kernel(np.asarray(kernel, dtype=np.float32))
        self.half = tuple(n // 2 for n in self.kernel.shape)
        if mode not in ("mirror", "constant"):
            raise ValueError(f"unsupported mode {mode!r}")
        self.mode = mode
        self.cval = cval
        self.workers = workers
        self.workspace = workspace
        self._cache = {}

    def _plan(self, shape, xp):
        key = (tuple(shape), xp.__name__)
        if key not in self._cache:
            padded = tuple(n + 2 * h for n, h in zip(shape, self.half))
            fshape = tuple(_scipy_fft.next_fast_len(n, real=True) for n in padded)
            if xp is np:
                kf = _cached_kernel_spectrum(self.kernel, fshape, lambda: self._rfftn(xp, self.kernel, fshape))
            else:
                kf = self._rfftn(xp, xp.asarray(self.kernel), fshape)
            self._cache[key] = {"fshape": fshape, "kf": kf, "buf": None}
        return self._cache[key]

    def _rfftn(self, xp, a, s=None):
        if xp is np:
            return _scipy_fft.rfftn(a, s=s, workers=self.workers)
        return xp.fft.rfftn(a, s=s)

    def _irfftn(self, xp, a, s):
        if xp is np:
            return _scipy_fft.irfftn(a, s=s, workers=self.workers)
        return xp.fft.irfftn(a, s=s)

    def _padded_in_place(self, arr, plan, xp):
        """The padded block in the plan's reusable buffer (NumPy, CuPy)."""
        if plan["buf"] is None and self.workspace is not None and xp is np:
            # shared by the convolvers with this transform shape and half-width:
            # each call rewrites the whole padded block, the tail stays zero
            plan["buf"] = self.workspace.get(("in", self.half), plan["fshape"], np.float32, zero=True)
        if plan["buf"] is None:
            # zeros, not empty: the tail beyond the padded block never reaches
            # the kept output in exact arithmetic, but the transform mixes
            # every value, and uninitialised memory there (huge, or not even
            # finite) set the float32 rounding of the whole result; only the
            # padded block is rewritten on later calls, so the tail stays zero
            plan["buf"] = xp.zeros(plan["fshape"], dtype=np.float32)
        buf = plan["buf"]
        n = arr.shape
        region = buf[tuple(slice(0, m + 2 * h) for m, h in zip(n, self.half))]
        region[tuple(slice(h, h + m) for m, h in zip(n, self.half))] = arr
        for d, (m, h) in enumerate(zip(n, self.half)):
            if h == 0:
                continue
            def ax(sl):
                return (slice(None),) * d + (sl,)
            if self.mode == "mirror":
                # ndimage "mirror": d c b | a b c d | c b a
                region[ax(slice(0, h))] = region[ax(slice(2 * h, h, -1))]
                region[ax(slice(h + m, m + 2 * h))] = region[ax(slice(h + m - 2, m - 2 if m > 2 else None, -1))]
            else:
                region[ax(slice(0, h))] = self.cval
                region[ax(slice(h + m, m + 2 * h))] = self.cval
        return buf

    def __call__(self, arr):
        xp = (cp if cp is not None and isinstance(arr, cp.ndarray) else np)
        plan = self._plan(arr.shape, xp)
        fshape = plan["fshape"]
        mutable = xp is np or xp.__name__ == "cupy"
        in_place = mutable and all(h < m for h, m in zip(self.half, arr.shape))
        if in_place and xp is np and self.workspace is not None and _R2C_C2R is not None:
            r2c, c2r, normalization, workers_of = _R2C_C2R
            buf = self._padded_in_place(arr, plan, xp)
            axes = tuple(range(buf.ndim))
            workers = workers_of(self.workers)
            spec_shape = fshape[:-1] + (fshape[-1] // 2 + 1,)
            spectrum = r2c(buf, axes, True, normalization(None, True),
                           self.workspace.get("spec", spec_shape, np.complex64), workers)
            spectrum *= plan["kf"]
            full = c2r(spectrum, axes, fshape[-1], False, normalization(None, False),
                       self.workspace.get("out", fshape, np.float32), workers)
            sl = tuple(slice(2 * h, 2 * h + n) for h, n in zip(self.half, arr.shape))
            return full[sl].astype(arr.dtype, copy=False)
        if in_place:
            spectrum = self._rfftn(xp, self._padded_in_place(arr, plan, xp))
        else:
            pad = [(h, h) for h in self.half]
            if self.mode == "mirror":
                # ndimage "mirror" (d c b | a b c d | c b a) is numpy's "reflect"
                padded = xp.pad(arr, pad, mode="reflect")
            else:
                padded = xp.pad(arr, pad, mode="constant", constant_values=self.cval)
            spectrum = self._rfftn(xp, padded, fshape)
        if mutable:
            # in place: one array of the transform's size fewer per call
            spectrum *= plan["kf"]
        else:
            spectrum = spectrum * plan["kf"]
        full = self._irfftn(xp, spectrum, fshape)
        # valid part: output i sits at padded index i + 2 * half
        sl = tuple(
            slice(2 * h, 2 * h + n) for h, n in zip(self.half, arr.shape)
        )
        return full[sl].astype(arr.dtype, copy=False)


# The in-place host path of the iterations; the general path below is the
# reference it is tested against.
_FAST_HOST_PATH = True


def _slab_map(func, arrays, threads):
    """Apply ``func`` to matching slabs (along axis 0) of NumPy arrays in threads.

    NumPy's element-wise operations release the GIL, so slabs of a large
    block run in parallel; ``func`` must work in place on its slabs."""
    n = arrays[0].shape[0]
    if not threads or threads <= 1 or n < 2:
        func(*arrays)
        return
    from concurrent.futures import ThreadPoolExecutor

    bounds = np.linspace(0, n, min(threads, n) + 1).astype(int)
    with ThreadPoolExecutor(len(bounds) - 1) as pool:
        list(pool.map(lambda ab: func(*(a[ab[0]:ab[1]] for a in arrays)),
                      zip(bounds[:-1], bounds[1:])))


def _flip(kernel):
    """180-degree rotation of *kernel* (flip all axes).  CPU-only (numpy)."""
    return np.flip(kernel)


def _norm(kernel):
    """Normalise *kernel* so it sums to 1.  Returns float32 numpy array."""
    kernel = kernel.astype(np.float64)  # use float64 for stable normalisation
    s = kernel.sum()
    if s > 0:
        kernel = kernel / s
    return kernel.astype(np.float32)


# ---------------------------------------------------------------------------
# Public PSF helpers
# ---------------------------------------------------------------------------

def make_gaussian_psf(sigma, ndim=None, shape=None):
    """Create a normalised isotropic or anisotropic Gaussian PSF.

    Parameters
    ----------
    sigma : float or sequence of float
        Standard deviation(s) in pixels.  A scalar means isotropic.
        When a sequence, one value per spatial dimension in
        **(z, y, x)** order for 3-D data.
    ndim : int, optional
        Number of spatial dimensions.  Only required when *sigma* is a scalar.
    shape : tuple of int, optional
        Kernel shape.  Defaults to ``ceil(6·σ) | 1`` per dimension
        (rounded up to the next odd integer).

    Returns
    -------
    np.ndarray, float32
        Normalised Gaussian PSF.
    """
    sigma = np.atleast_1d(sigma)
    if sigma.size == 1 and ndim is not None:
        sigma = np.full(ndim, float(sigma[0]))

    if shape is None:
        # ceil(6σ), then force odd
        shape = tuple(int(np.ceil(6.0 * s)) | 1 for s in sigma)

    psf = np.zeros(shape, dtype=np.float32)
    psf[tuple(s // 2 for s in shape)] = 1.0  # Kronecker delta at centre
    psf = _scipy_gaussian_filter(psf, sigma=sigma.tolist())
    return _norm(psf)


def estimate_psf(spacing, na=0.8, wavelength_um=0.5):
    """Estimate a Gaussian PSF from pixel spacing and objective parameters.

    Uses Rayleigh-criterion half-widths converted to Gaussian sigma:

    * **Lateral (y, x):** σ ≈ 0.5 · λ / NA  (in physical units → pixels)
    * **Axial   (z):**    σ ≈ 2.0 · λ / NA²  (in physical units → pixels)

    Parameters
    ----------
    spacing : dict
        Pixel spacing in physical units (e.g. µm) for each spatial dimension.
        Keys are dimension names (``'z'``, ``'y'``, ``'x'``).
    na : float, optional
        Numerical aperture of the detection objective.  Default ``0.8``.
    wavelength_um : float, optional
        Emission wavelength in µm.  Default ``0.5`` (green light).

    Returns
    -------
    np.ndarray, float32
        Normalised Gaussian PSF.
    """
    sigma_lateral = 0.5 * wavelength_um / na
    sigma_axial = 2.0 * wavelength_um / (na ** 2)

    sigma_px = []
    for dim, sp in spacing.items():
        if dim == "z":
            sigma_px.append(max(0.5, sigma_axial / float(sp)))
        else:
            sigma_px.append(max(0.5, sigma_lateral / float(sp)))

    return make_gaussian_psf(sigma_px)


# ---------------------------------------------------------------------------
# Compound back-projection kernel computation  (CPU only)
# ---------------------------------------------------------------------------

def _kernel_convolve(a, b):
    """Convolve two kernels, output shaped like *a*, zero outside (as
    ``ndimage.convolve(a, b, mode="constant")`` for odd *b*); the FFT for
    large kernels, where direct convolution would be quadratic in their
    size."""
    if b.size > _get_fft_min_taps():
        from scipy.signal import fftconvolve

        return fftconvolve(a, _odd_kernel(b), mode="same")
    return _scipy_convolve(a, b, mode="constant", cval=0.0)


# Compound kernels depend only on the views' PSFs and the update rule, which
# are the same for every output chunk of a fusion; computing them costs
# seconds for measured PSFs (3.8 s for the five 133 x 11 x 129 kernels of
# the multiview dataset at half resolution) against a fraction of that for
# an iteration on the chunk. They are kept per process, keyed by content.
_COMPOUND_CACHE = {}
_COMPOUND_CACHE_MAX = 16


def _compound_kernels(psfs, psf_type):
    import hashlib

    h = hashlib.sha1(str(psf_type).encode())
    for p in psfs:
        h.update(str(p.shape).encode())
        h.update(np.ascontiguousarray(p).tobytes())
    key = h.hexdigest()
    if key not in _COMPOUND_CACHE:
        if len(_COMPOUND_CACHE) >= _COMPOUND_CACHE_MAX:
            _COMPOUND_CACHE.pop(next(iter(_COMPOUND_CACHE)))
        _COMPOUND_CACHE[key] = [
            _compute_compound_kernel(v, psfs, psf_type) for v in range(len(psfs))
        ]
    return _COMPOUND_CACHE[key]


def _compute_compound_kernel(v_idx, psfs, psf_type):
    """Compute the back-projection kernel2 for view *v_idx*.

    All calculations are performed on the CPU with numpy/scipy regardless of
    where the image data lives; the result is moved to the target device in
    :func:`multi_view_deconvolution`.

    Parameters
    ----------
    v_idx : int
        Index of the current view in *psfs*.
    psfs : list of np.ndarray
        Normalised PSF (kernel1) for each view, all with the same shape.
    psf_type : str or PSFType
        Compound kernel variant.

    Returns
    -------
    np.ndarray, float32
        The back-projection kernel2 for view *v_idx*.
    """
    n_views = len(psfs)
    # Normalise psf_type to its string value so that both enum members and
    # plain strings work: str(PSFType.INDEPENDENT) gives "PSFType.INDEPENDENT"
    # (the full enum repr), not "INDEPENDENT", so we must use .value.
    if isinstance(psf_type, PSFType):
        psf_type = psf_type.value
    else:
        psf_type = str(psf_type)
    psf_v = psfs[v_idx].astype(np.float64)

    if n_views == 1 or psf_type == PSFType.INDEPENDENT:
        # Standard Richardson-Lucy: kernel2 = flip(PSF_v)
        return _norm(_flip(psf_v))

    if psf_type == PSFType.OPTIMIZATION_II:
        # kernel2 = flip( normalise( PSF_v ^ n_views ) )
        return _norm(_flip(psf_v ** n_views))

    if psf_type == PSFType.OPTIMIZATION_I:
        # kernel2 = flip( normalise( PSF_v · ∏_{w≠v} (flip(PSF_v) ⊛ PSF_w) ) )
        tmp = psf_v.copy()
        psf_v_flip = _flip(psf_v)
        for w_idx, psf_w in enumerate(psfs):
            if w_idx == v_idx:
                continue
            conv = _kernel_convolve(psf_v_flip, psf_w.astype(np.float64))
            tmp = tmp * conv
        return _norm(_flip(tmp))

    # EFFICIENT_BAYESIAN (default)
    # kernel2_v = normalise( flip(PSF_v) · ∏_{w≠v} (flip(PSF_v) ⊛ PSF_w ⊛ flip(PSF_w)) )
    psf_v_flip = _flip(psf_v)
    tmp = psf_v_flip.copy()
    for w_idx, psf_w in enumerate(psfs):
        if w_idx == v_idx:
            continue
        psf_w_d = psf_w.astype(np.float64)
        # flip(PSF_v) ⊛ PSF_w  (output same shape as flip(PSF_v))
        conv1 = _kernel_convolve(psf_v_flip, psf_w_d)
        # (flip(PSF_v) ⊛ PSF_w) ⊛ flip(PSF_w)
        conv2 = _kernel_convolve(conv1, _flip(psf_w_d))
        tmp = tmp * conv2
    return _norm(tmp)


# ---------------------------------------------------------------------------
# Main fusion function
# ---------------------------------------------------------------------------

def multi_view_deconvolution(
    transformed_views,
    blending_weights,
    psfs=None,
    psf_type=PSFType.EFFICIENT_BAYESIAN,
    n_iterations=10,
    lambda_reg=0.0,
    min_value=1e-4,
    output_spacing=None,
    na=0.8,
    wavelength_um=0.5,
    sample_boundary_erosion_px=0,
    convolution="auto",
    cpu_threads=None,
):
    """Multi-view deconvolution fusion.

    Implements the efficient Bayesian-based multiview deconvolution method from:

        Preibisch et al., "Efficient Bayesian-based multiview deconvolution",
        Nature Methods 11, 645–648 (2014). https://doi.org/10.1038/nmeth.2929

    Algorithm (sequential per-view update):
        Initialise *ψ* as a blending-weighted average of the input views.
        For each iteration:
            For each view v:

            1. Forward:     blurred  = convolve(ψ, PSF_v)
            2. Quotient:    ratio    = img_v / blurred  (1 where no image data)
            3. Back-project: integral = convolve(ratio, kernel2_v)
            4. Update:      ψ ← ψ + (clamp(ψ · integral) − ψ) · w_v

    The back-projection kernel (``kernel2``) is a compound kernel derived from
    all view PSFs.  Four variants are provided (see :class:`PSFType`).

    Based on the BigStitcher / multiview-reconstruction implementation:
    https://github.com/JaneliaSciComp/multiview-reconstruction

    Fuses multiple pre-transformed views via iterative Richardson-Lucy
    deconvolution with per-view compound back-projection kernels.  Blending
    weights gate the update at each pixel so that only views that
    genuinely contribute are used.

    This function follows the signature convention of the built-in fusion
    functions and can be passed directly as ``fusion_func`` to
    :func:`multiview_stitcher.fusion.fuse`.

    Parameters
    ----------
    transformed_views : np.ndarray or cp.ndarray, shape (n_views, [z,] y, x)
        Pre-transformed views in the output space.
        ``NaN`` marks pixels outside a view's field of view.
    blending_weights : np.ndarray or cp.ndarray, shape (n_views, [z,] y, x)
        Per-pixel blending weights (normalised, sum ≤ 1 per pixel across views).
        Typically produced by :func:`multiview_stitcher.weights.get_blending_weights`.
    psfs : list of np.ndarray, optional
        Explicit PSF for each view (len == n_views).  Each PSF must have
        *ndim* dimensions matching the spatial data.  PSFs are normalised
        internally.  If ``None``, a Gaussian PSF is estimated (see below).
    psf_type : str or PSFType, optional
        Compound back-projection kernel variant.  One of:

        * ``"EFFICIENT_BAYESIAN"`` – full compound kernel (default, most accurate)
        * ``"OPTIMIZATION_I"`` – simplified compound kernel (faster)
        * ``"OPTIMIZATION_II"`` – exponential kernel (fastest)
        * ``"INDEPENDENT"`` – standard RL per view (no cross-view coupling)

        By default :attr:`PSFType.EFFICIENT_BAYESIAN`.
    n_iterations : int, optional
        Number of deconvolution iterations.  By default ``10``.
    lambda_reg : float, optional
        Tikhonov regularisation strength.  ``0`` disables regularisation
        (default).  Values around ``1e-4`` – ``1e-2`` provide mild smoothing.
    min_value : float, optional
        Minimum pixel value for the deconvolved image and denominators.
        By default ``1e-4``.
    output_spacing : dict, optional
        Pixel spacing in physical units (µm) keyed by dimension name, used to
        estimate a physically motivated PSF when *psfs* is ``None``.
        Requires *na* and *wavelength_um*.  When absent a 1.5-pixel isotropic
        Gaussian PSF is used as a default.
    na : float, optional
        Numerical aperture, used together with *output_spacing* for PSF
        estimation.  Default ``0.8``.
    wavelength_um : float, optional
        Emission wavelength in µm, used together with *output_spacing*.
        Default ``0.5`` (500 nm, green channel).
    sample_boundary_erosion_px : int, optional
        Number of pixels to erode the union of all view coverage masks before
        masking the deconvolved output.  Pixels outside the eroded mask are
        set to zero.  This removes the bright-ring artefact that RL
        deconvolution produces at the outer sample boundary (where valid data
        meets background) because the PSF window reaches into the no-data
        region.  Default ``0`` (no masking).
    convolution : {"auto", "direct", "fft"}, optional
        How the iterations convolve: directly, through the FFT, or (default)
        the FFT for kernels of more than ``FFT_MIN_TAPS`` taps.
    cpu_threads : int, optional
        Threads for the FFTs and the element-wise steps on the CPU. By
        default one, which suits fusion parallelised over chunks; a single
        large chunk wants the machine's cores.

    Returns
    -------
    np.ndarray or cp.ndarray, same dtype as *transformed_views*
        Fused (deconvolved) image of shape ``([z,] y, x)``.

    Notes
    -----
    When *transformed_views* is a **cupy** array the convolutions are executed
    on the GPU via ``cupyx.scipy.ndimage``.  The compound kernels are always
    computed on the CPU and transferred to the device at the start of the
    fusion call.
    """
    n_views = transformed_views.shape[0]
    ndim = transformed_views.ndim - 1
    input_dtype = transformed_views.dtype

    logger.info(
        "Bayesian multi-view fusion: %d view(s), %dD, shape %s, "
        "psf_type=%s, n_iterations=%d, lambda_reg=%g",
        n_views, ndim, transformed_views.shape[1:],
        psf_type, n_iterations, lambda_reg,
    )

    # ------------------------------------------------------------------
    # Replace NaN → 0 in observed images (0 = "no data" sentinel)
    # ------------------------------------------------------------------

    view_coverage = ~np.isnan(transformed_views)  # True = pixel is inside this view
    observed = np.nan_to_num(transformed_views, nan=0.0)

    # ------------------------------------------------------------------
    # Build / validate PSFs
    # ------------------------------------------------------------------
    if psfs is None:
        if output_spacing is not None:
            psf0 = estimate_psf(output_spacing, na=na, wavelength_um=wavelength_um)
        else:
            psf0 = make_gaussian_psf(1.5, ndim=ndim)
        psfs_cpu = [psf0] * n_views
    else:
        if len(psfs) != n_views:
            raise ValueError(
                f"len(psfs) = {len(psfs)}, but n_views = {n_views}. "
                "Provide one PSF per view."
            )
        psfs_cpu = [_norm(p.astype(np.float32)) for p in psfs]

    # Ensure all PSFs have the same shape (pad with zeros to the maximum
    # extent along each dimension)
    psfs_cpu = [_odd_kernel(p) for p in psfs_cpu]
    max_shape = tuple(
        max(p.shape[d] for p in psfs_cpu) for d in range(ndim)
    )
    padded = []
    for p in psfs_cpu:
        if p.shape != max_shape:
            pad_widths = []
            for a, t in zip(p.shape, max_shape):
                diff = t - a
                pad_widths.append((diff // 2, diff - diff // 2))
            p = np.pad(p, pad_widths, mode="constant")
        padded.append(_norm(p))
    psfs_cpu = padded

    # ------------------------------------------------------------------
    # Compute compound back-projection kernels (always on CPU)
    # ------------------------------------------------------------------
    # kernels stay as numpy arrays; _convolve handles device transfer
    logger.info("Computing compound back-projection kernels (psf_type=%s) ...", psf_type)
    kernels1 = psfs_cpu
    kernels2 = _compound_kernels(psfs_cpu, psf_type)
    logger.info("PSF shape: %s", psfs_cpu[0].shape)

    # ------------------------------------------------------------------
    # Initialisation: blending-weighted average of observed views
    # ------------------------------------------------------------------
    psi = np.nansum(observed * blending_weights, axis=0).astype(np.float32)
    psi = psi.clip(np.float32(min_value))

    # The in-place host paths below consume every convolution's result before
    # the next one, so their convolvers share one set of FFT buffers.
    fast_host = _FAST_HOST_PATH and isinstance(psi, np.ndarray) and lambda_reg <= 0
    workspace = _FFTWorkspace() if fast_host else None

    def _convolver(kernel, mode, cval):
        if convolution not in ("auto", "direct", "fft"):
            raise ValueError(f"convolution must be 'auto', 'direct' or 'fft', not {convolution!r}")
        if convolution == "fft" or (
            convolution == "auto" and kernel.size > _get_fft_min_taps()
        ):
            return _FFTConvolver(kernel, mode=mode, cval=cval, workers=cpu_threads, workspace=workspace)
        return lambda arr: _convolve(arr, kernel, mode=mode, cval=cval)

    forward = [_convolver(k, "mirror", 0.0) for k in kernels1]
    backward = [_convolver(k, "constant", 1.0) for k in kernels2]

    max_intensity = float(psi.max())
    if max_intensity <= 0:
        max_intensity = 1.0

    # ------------------------------------------------------------------
    # Iterative deconvolution (sequential per-view update)
    # ------------------------------------------------------------------
    # The blending weight w_v is baked into the ratio *before* the
    # back-projection (step 3), not applied after (step 4).  This ensures
    # the total correction at every pixel sums to exactly 1 across views
    # (since blending_weights are normalised to sum to 1), giving uniform
    # convergence everywhere and eliminating seam artefacts at view
    # boundaries where some views taper to zero.
    logger.info("Starting %d iteration(s) ...", n_iterations)
    n_iterations_seq = n_iterations
    if n_iterations_seq and fast_host:
        # The same arithmetic in place, in slabs over threads: at a few
        # hundred megavoxels per view the element-wise steps, single
        # threaded with their temporaries, cost five times the FFTs.
        # The weight is zeroed outside the view once, which gives the
        # ratio of 1 there that the general path sets explicitly.
        w_eff = np.where(view_coverage, blending_weights, np.float32(0.0)).astype(np.float32)
        min_v = np.float32(min_value)

        def _ratio(blurred, img, w):
            np.maximum(blurred, min_v, out=blurred)
            np.divide(img, blurred, out=blurred)
            blurred -= np.float32(1.0)
            blurred *= w
            blurred += np.float32(1.0)

        def _update(psi_s, integral):
            psi_s *= integral
            np.fmax(psi_s, min_v, out=psi_s)   # NaN -> min_value, as below

        for _it in range(n_iterations_seq):
            logger.debug("Iteration %d / %d", _it + 1, n_iterations)
            for v in range(n_views):
                blurred = forward[v](psi)   # a fresh array (a view of the FFT's output)
                _slab_map(_ratio, (blurred, observed[v], w_eff[v]), cpu_threads)
                integral = backward[v](blurred)
                _slab_map(_update, (psi, integral), cpu_threads)
        n_iterations_general = 0
    else:
        n_iterations_general = n_iterations_seq
    for _it in range(n_iterations_general):
        logger.debug("Iteration %d / %d", _it + 1, n_iterations)
        for v in range(n_views):
            w_v = blending_weights[v]    # cosine-taper weight; 0 outside view
            img_v = observed[v]          # shape: spatial

            # 1. Forward projection: blur current estimate with PSF_v
            #    Boundary: mirror extension (avoids edge ringing at chunk
            #    boundaries; chunk halo — see required_overlap — ensures that
            #    view boundaries are never at the chunk edge).
            blurred = forward[v](psi)

            # 2. Quotient: img_v / blurred
            #    Where img_v == 0 (no data), ratio = 1 (no correction)
            ratio = np.where(
                view_coverage[v],
                img_v / np.maximum(blurred, np.float32(min_value)),
                np.ones_like(blurred),
            )

            # 3. Back-projection with soft boundary weighting.
            #    Multiply (ratio - 1) by w_v before convolving so that pixels
            #    outside the view (w_v = 0) contribute zero correction to the
            #    integral.  This avoids the sentinel-value contamination that
            #    would otherwise occur at view borders.
            #    Boundary: constant=1 (outside array → no correction)
            weighted_ratio = np.float32(1.0) + w_v * (ratio - np.float32(1.0))
            integral = backward[v](weighted_ratio)

            # 4. Multiplicative update (weight already baked into weighted_ratio)
            value = psi * integral

            if lambda_reg > 0:
                # Tikhonov regularisation:
                #   f(x) = (sqrt(1 + 2·λ·x) − 1) / λ
                # applied after normalising to [0, 1] range
                x = np.maximum(value, np.float32(0.0)) / max_intensity
                adjusted = (
                    np.sqrt(
                        np.float32(1.0) + np.float32(2.0 * lambda_reg) * x
                    ) - np.float32(1.0)
                ) / np.float32(lambda_reg) * max_intensity
            else:
                adjusted = value

            psi = np.where(
                np.isnan(adjusted),
                np.float32(min_value),
                np.maximum(adjusted, np.float32(min_value)),
            )

    # ------------------------------------------------------------------
    # Sample-boundary masking: erode the union coverage mask and zero out
    # pixels outside it.  This removes the bright-ring artefact at the
    # outer edge of the sample where RL amplifies values near the
    # valid-data / background transition.
    # ------------------------------------------------------------------
    if sample_boundary_erosion_px > 0:
        union_mask = np.any(view_coverage, axis=0)  # shape: spatial
        eroded_mask = _binary_erosion(union_mask, iterations=sample_boundary_erosion_px)
        psi = np.where(eroded_mask, psi, np.float32(0.0))

    return psi.astype(input_dtype)


def _required_overlap_for_deconvolution(func_kwargs):
    """Return the PSF half-width as the required chunk-halo size.

    The RL deconvolution uses a PSF-sized convolution window.  Without a
    halo, chunk boundaries coincide with view boundaries and the mirror
    padding used at chunk edges creates ringing artefacts in the
    deconvolved output.  Requesting a halo of at least ``PSF_half_width``
    pixels ensures that the PSF window never straddles an unpadded chunk
    edge at a view boundary.
    """
    kwargs = func_kwargs or {}
    output_spacing = kwargs.get("output_spacing", None)
    if output_spacing is not None:
        na = kwargs.get("na", 0.8)
        wavelength_um = kwargs.get("wavelength_um", 0.5)
        psf = estimate_psf(output_spacing, na=na, wavelength_um=wavelength_um)
        psf_size = max(psf.shape)
    else:
        # Default: assume 1.5px isotropic Gaussian
        psf_size = int(np.ceil(6.0 * 1.5)) | 1
    return psf_size // 2


multi_view_deconvolution.required_overlap = _required_overlap_for_deconvolution
