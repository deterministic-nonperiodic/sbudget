from typing import Tuple, Union

import numpy as np
import numpy.linalg as npl
import xarray as xr
from scipy.signal.windows import dpss as _dpss

from .cf_coords import get_spatial_dims, _coord_is_degrees, _is_geographic
from .constants import epsilon
from .numeric_tools import domain_mean, is_periodic

# -----------------------------
# Global spectral configuration
# -----------------------------
# Defaults: no taper, and the domain mean removed (and restored at k = 0) without a trend. A
# taper weights the domain, so the transfers it gives include the energy flux into the window,
# <F . grad W^2>/<W^2>, which can exceed the inter-scale transfer. Errico end-point detrending
# (along non-periodic axes) removes the edge jump and the leakage tail of the spectra, but it
# removes a different ramp from each field of a cross-spectrum, which breaks Parseval's
# sum_k (a, b)_k = <a b>: the interior transfers then no longer sum to zero (by up to ~40% of
# max|Pi| on bounded model domains), and the lateral fluxes no longer sum to the boundary flux.
SPECTRAL_CFG = {
    "taper": {
        "enabled": False,
        # Per-axis taper specification; accepts string or dict.
        # String options: {"hann","hanning","hamming","cosine","none","dpss"}
        # Dict form for DPSS (recommended for FFTs):
        #   {"kind":"dpss", "NW": 2.5, "Kmax": 1, "periodic": True}
        #   - NW: time-bandwidth product (>= 0.5)
        #   - Kmax: number of DPSS tapers to generate (we use the first to keep API unchanged)
        #   - periodic=True uses FFT-friendly tapers (SciPy sym=False)
        "x": "dpss",
        "y": "dpss",
    },
    "area_weighting": {
        "enabled": True,  # enable sqrt(area) weighting on lon–lat grids
        "normalize_row_mean": True  # divide by <cos(phi)> so mean-squared window is consistent
    },
    "detrend": {
        "type": "constant",  # one of {"constant", "errico", "linear", None}
    },
}


# -----------------------------
# Utilities (internal)
# -----------------------------
def _make_taper(n: int, kind_or_spec) -> np.ndarray:
    """Build a 1D window of length ``n``.

    Accepts either a string shorthand ("hann"/"hanning", "hamming", "cosine",
    "none", "dpss") or a dict spec for DPSS, e.g. {"kind":"dpss", "NW":2.5,
    "Kmax":1, "periodic":True}.

    Notes
    -----
    - For DPSS we return **only the first taper** to keep the public API unchanged.
      (Multitaper averaging would require expanding a new dimension.)
    - ``periodic=True`` yields FFT-friendly tapers (SciPy's ``sym=False``), which
      avoid endpoint duplication under the FFT's periodic extension.
    """
    # Dict form (e.g., DPSS detailed spec)
    if isinstance(kind_or_spec, dict):
        kind = (kind_or_spec.get("kind") or kind_or_spec.get("name") or "").lower()
        if kind == "dpss":
            if _dpss is None:
                raise RuntimeError("DPSS requested but SciPy is not available. Install scipy>=1.5.")
            nw = float(kind_or_spec.get("NW", 2.5))
            Kmax = int(kind_or_spec.get("Kmax", 1))
            periodic = bool(kind_or_spec.get("periodic", True))
            tapers = _dpss(M=n, NW=nw, Kmax=max(1, Kmax), sym=not periodic)
            return np.asarray(tapers[0], dtype=np.float64)
        # fall through to string handling if unknown dict kind
        # no-op
    else:
        kind = str(kind_or_spec).lower()
        if kind in {"hann", "hanning"}:
            return np.hanning(n)
        if kind == "hamming":
            return np.hamming(n)
        if kind == "cosine":
            return np.sin(np.pi * (np.arange(n) + 0.5) / n)
        if kind == "dpss":
            # sensible defaults if only "dpss" string is provided
            tapers = _dpss(M=n, NW=2.5, Kmax=1, sym=False)
            return np.asarray(tapers[0], dtype=np.float64)
        if kind == "none":
            return np.ones(n, dtype=np.float64)

    # default fallback
    return np.ones(n, dtype=np.float64)


def _taper_2d(field: xr.DataArray) -> tuple[xr.DataArray, float]:
    """Return separable 2-D taper W(lat,lon) and its mean-square for normalization.

    If disabled, returns W=1 and ms=1. Along a periodic coordinate (see
    numeric_tools.mark_periodic) the field needs no taper: W is 1 along it.
    """
    y_dim, x_dim = get_spatial_dims(field)
    ny, nx = field.sizes[y_dim], field.sizes[x_dim]

    if not SPECTRAL_CFG.get("taper", {}).get("enabled", False):
        return xr.DataArray(np.ones((ny, nx)), dims=(y_dim, x_dim)), 1.0

    taper_cfg = SPECTRAL_CFG.get("taper", {})
    ty_spec = taper_cfg.get("y", "hann")
    tx_spec = taper_cfg.get("x", "hann")

    ty = _make_taper(ny, "none" if is_periodic(field[y_dim]) else ty_spec)
    tx = _make_taper(nx, "none" if is_periodic(field[x_dim]) else tx_spec)

    # <Ty^2>*<Tx^2> (simple, unweighted mean)
    ms = float((ty ** 2).mean() * (tx ** 2).mean())

    w = xr.DataArray(ty[:, None] * tx[None, :], dims=(y_dim, x_dim),
                     coords={y_dim: field[y_dim], x_dim: field[x_dim]})
    return w, ms


def _sqrt_area_weight(field: xr.DataArray) -> xr.DataArray:
    """Return row-wise sqrt(area) weighting s(phi) for lon–lat grids; else ones.

    s(phi) = sqrt( cos(phi) / <cos(phi)> )  (if enabled)
    """
    y_dim, _ = get_spatial_dims(field)
    y_coord = field.coords.get(y_dim, "")

    geographic = _is_geographic(y_coord, "lat")
    enabled = SPECTRAL_CFG.get("area_weighting", {}).get("enabled", True)

    if not geographic or not enabled:
        return xr.DataArray(np.ones((field.sizes[y_dim],), dtype=np.float64),
                            dims=(y_dim,), coords={y_dim: field[y_dim]})

    # Apply area weighting on geographic grids
    phi = np.deg2rad(y_coord) if _coord_is_degrees(y_coord) else y_coord
    cos_phi = np.cos(phi).clip(min=epsilon)

    if SPECTRAL_CFG["area_weighting"].get("normalize_row_mean", True):
        cos_phi = cos_phi / float(cos_phi.mean())

    s = np.sqrt(cos_phi)
    return s.rename(y_dim)


# -----------------------------
# Utilities (internal)
# -----------------------------
def _detrend_2d_wls(arr: np.ndarray, weights: np.ndarray, fit_y: bool = True,
                    fit_x: bool = True) -> np.ndarray:
    """
    Core NumPy function for 2D WLS using the square root weight matrix formulation (FAST).
    Weights are expected to be the area weights (cos(phi)). fit_y, fit_x: include the linear
    trend along y, x (False along a periodic axis, where only the mean is removed).
    """
    assert arr.ndim == 2 and weights.ndim == 2
    ny, nx = arr.shape

    # Handle NaNs/Masking
    nan_mask = np.isnan(arr)
    d_obs_flat = arr[~nan_mask]

    if d_obs_flat.size < 1 + fit_y + fit_x:
        return np.zeros((ny, nx), dtype=arr.dtype)

    # Weights and Sqrt(Weights)
    weights_flat = weights[~nan_mask]
    sqrt_weights = np.sqrt(weights_flat)  # W^(1/2) diagonal entries

    # Construct Design Matrix (G)
    idx_y = np.repeat(np.arange(ny), nx)
    idx_x = np.tile(np.arange(nx), ny)
    G_full = np.stack([np.ones(ny * nx)] + ([idx_y] if fit_y else [])
                      + ([idx_x] if fit_x else [])).transpose()
    G = G_full[~nan_mask.flatten(), :]

    # Transform G and d_obs using W^(1/2) (Element-wise multiplication)
    # Speedup by avoiding inverting the weight matrix
    G_star = G * sqrt_weights[:, np.newaxis]
    d_obs_star = d_obs_flat * sqrt_weights

    # Solve the transformed OLS problem (G_star @ m_est = d_obs_star)
    m_est, _, _, _ = npl.lstsq(G_star, d_obs_star, rcond=None)

    # 5. Predict the fit (the plane) over the full grid and return
    linear_fit = G_full @ m_est

    return np.reshape(linear_fit, (ny, nx))


def detrend(da: xr.DataArray, weights: Union[xr.DataArray, None] = None,
            detrend_type="constant") -> xr.DataArray:
    """
    Detrend a DataArray

    Parameters
    ----------
    da : xarray.DataArray
        The data to detrend
    weights: {xarray.DataArray, None}
        Weight data before detrending and apply normalization

    detrend_type : {'constant', 'linear', 'errico'}
        If ``constant``, a constant offset will be removed from each dim.
        If ``linear``, a linear least-squares fit will be estimated and removed
        from the data. Along a periodic coordinate (see numeric_tools.mark_periodic) a linear
        trend is not part of the field and is not fitted.
        If ``errico``, the domain mean and, along each non-periodic axis, the linear trend
        joining the two end values are removed (Errico 1985, MWR 113, 1554-1562): the field then
        matches across the boundary of the periodic extension, without a jump. The mean is
        restored at k = 0, as for the other types.

    Returns
    -------
    da : xarray.DataArray
        The detrended data.

    Notes
    -----
    This function will act lazily in the presence of dask arrays on the input.
    """
    detrend_types = ["constant", "linear", "errico", None]
    if detrend_type not in detrend_types:
        raise NotImplementedError(f"Unknown  '{detrend_type}'. Expecting one of {detrend_types}")

    if detrend_type is None:
        return da.copy()

    # Use the raw data for the fit (standard unweighted detrending)
    data = da.copy()

    # Get data spatial dimensions
    dims = get_spatial_dims(da)

    # The mean removed: weighted with ``weights`` alone (the squared spectral window, so that the
    # mean restored at k = 0 matches it and Parseval's theorem holds), or, without weights, the
    # domain mean (cos(lat)-weighted on lon-lat grids).
    mean = (lambda f: weighted_mean(f, weights)) if weights is not None else domain_mean

    if weights is None:
        # Create a DataArray of ones with the same dimensions and coordinates as the spatial slice
        da_shape = tuple(da.sizes[dim] for dim in dims)
        weights = xr.DataArray(np.ones(da_shape), dims=dims,
                               coords={dim: da.coords[dim] for dim in dims})

    if detrend_type == "errico":
        trendless = _errico_detrend(da, dims)
        return trendless - mean(trendless)

    # Calculate the fit (constant or plane)
    fit_to_remove = 0

    if detrend_type == "constant":
        fit_to_remove = mean(data)

    elif detrend_type == "linear":
        # Pass both the data and the (real or one-filled) weights to the WLS ufunc
        linear_fit = xr.apply_ufunc(
            _detrend_2d_wls,
            da, weights,
            input_core_dims=[dims, dims],
            output_core_dims=[dims],
            kwargs={"fit_y": not is_periodic(da[dims[0]]),
                    "fit_x": not is_periodic(da[dims[1]])},
            output_dtypes=[da.dtype],
            vectorize=True,
            dask='parallelized',
            dask_gufunc_kwargs={"allow_rechunk": True}
        )
        fit_to_remove = linear_fit

    return da - fit_to_remove


def _errico_detrend(da: xr.DataArray, dims) -> xr.DataArray:
    """Remove, along each non-periodic axis in ``dims``, the centred linear trend joining the end
    values: f(j) - (f[N-1] - f[0]) (j - (N - 1)/2) / (N - 1), so that f[0] = f[N-1] after it."""
    out = da
    for dim in dims:
        n = da.sizes[dim]
        if is_periodic(da[dim]) or n < 2:
            continue
        ramp = xr.DataArray((np.arange(n) - 0.5 * (n - 1)) / (n - 1), dims=dim)
        jump = out.isel({dim: -1}, drop=True) - out.isel({dim: 0}, drop=True)
        out = out - jump * ramp
    return out


def weighted_mean(field: xr.DataArray, weights: xr.DataArray) -> xr.DataArray:
    """Mean of ``field`` over its horizontal dimensions with ``weights`` (broadcast to them)."""
    dims = get_spatial_dims(field)
    # broadcast to the horizontal plane only: broadcast to the whole field, Dask would embed a
    # full-size copy of the weights in the graph of every spectrum
    w = weights.broadcast_like(field.isel({d: 0 for d in field.dims if d not in dims}, drop=True))
    return (field * w).sum(dims) / w.sum(dims)


def _apply_weighting(field: xr.DataArray) -> tuple[xr.DataArray, float, xr.DataArray]:
    """Apply taper and sqrt(area) weighting, detrend, and return weighted field, taper ms, and (mean)^2."""

    # -- Get taper and sqrt(area) weighting --
    window_taper, taper_ms = _taper_2d(field)
    window_area = _sqrt_area_weight(field)
    window_total = window_taper * window_area

    # -- Get detrending config --
    detrend_type = SPECTRAL_CFG.get("detrend", {}).get("type", None)

    # -- Detrend field (f' = f - fit) --
    detrended_field = detrend(
        field,
        weights=window_total ** 2,  # Use area weights for weighted mean calculation
        detrend_type=detrend_type
    )

    # -- Mean to restore at DC: only what the detrending removed (without detrending the mean is
    # still in the field, and restoring it would count the k = 0 product twice). It is the mean
    # weighted with the squared window, the weights of the spectra themselves: the cos(lat)-
    # weighted mean with area weighting, the plain mean without. Any other mean (as before:
    # cos(lat) twice, or cos(lat) on unweighted fields) breaks Parseval's theorem on lon-lat
    # grids. --
    mu_restore = weighted_mean(field, window_total ** 2)
    if detrend_type is None:                                 # mean left in place
        mu_restore = xr.zeros_like(mu_restore)

    # -- Apply the final total window (f_w = f' * W_total) --
    return detrended_field * window_total, taper_ms, mu_restore


# -----------------------------------------------------------------------------
# Spectral primitives (unchanged API; now read global options)
# -----------------------------------------------------------------------------

def _real_fft2_shifted(a) -> np.ndarray:
    """2-D real-input FFT over the last two axes with ky-shift and rFFT half-plane weighting.

    - rFFT on (y, x): last axis returns non-negative kx (half-plane).
    - Legacy scaling when norm is None: divide by Ny * Nx.
    - Apply √2 on interior kx columns so that |F|^2 doubles there (DC and Nyquist stay 1).
    """
    a = np.asanyarray(a).real

    # rFFT core: half-plane along x. forward normalization to fulfill Parseval's theorem
    a_sc = np.fft.rfftn(a, axes=(-2, -1), norm="forward")

    # center ky only (symmetric)
    a_sc = np.fft.fftshift(a_sc, axes=(-2,))

    # --- rFFT half-plane amplitude weights (√2 on interior kx) ---
    nx = a.shape[-1]
    nkx = nx // 2 + 1
    has_nyq = (nx % 2) == 0  # even Nx has explicit Nyquist column at the end
    idx = np.arange(nkx)

    # 1 at DC (i==0) and Nyquist (if present), √2 elsewhere
    weights = np.where(idx == 0, 1.0, np.where(has_nyq & (idx == nkx - 1), 1.0, np.sqrt(2.0)))

    return a_sc * weights


def horizontal_wavenumbers(nx: int, ny: int, dx: float, dy: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return 1D horizontal wavenumber components (ky, kx) for the last two spatial axes,
    assuming the Fourier transform convention used for rFFT.

    Args:
        nx (int): Size of the x-dimension.
        ny (int): Size of the y-dimension.
        dx (float): Grid spacing in x (spatial units).
        dy (float): Grid spacing in y (spatial units).

    Returns:
        Tuple[np.ndarray, np.ndarray]: (kx, ky) arrays.
    """
    # kx: Real FFT half-plane, non-negative wavenumbers (length nx//2 + 1)
    # The factor of 2*pi converts spatial units to wavenumber (k = 2*pi / L).
    # np.fft.rfftfreq handles the half-plane correctly.
    kx = np.fft.rfftfreq(nx, dx / (2 * np.pi))

    # ky: Full FFT, shifted (centered at zero) for a standard 2D representation (length ny)
    ky = np.fft.fftshift(np.fft.fftfreq(ny, dy / (2 * np.pi)))

    return kx, ky


def horizontal_wavenumber_magnitude(nx: int, ny: int, dx: float, dy: float) -> np.ndarray:
    """
    Return the 2D horizontal wavenumber magnitude (kh) grid.

    kh = sqrt(kx^2 + ky^2)

    Args:
        nx (int): Size of the x-dimension.
        ny (int): Size of the y-dimension.
        dx (float): Grid spacing in x (spatial units).
        dy (float): Grid spacing in y (spatial units).

    Returns:
        np.ndarray: 2D array of wavenumber magnitudes (kh_grid) with shape (ny, nx//2 + 1).
    """
    # Use the helper function to get the 1D wavenumber components
    kx, ky = horizontal_wavenumbers(nx, ny, dx, dy)

    # Create 2D grids of kx and ky, and calculate the magnitude
    # np.meshgrid with indexing="xy" ensures the output shape is (len(ky), len(kx))
    kh_grid = np.hypot(*np.meshgrid(kx, ky, indexing="xy")).astype(np.float64)

    return kh_grid


def truncate(spectrum, truncation_scale=None):
    """Truncate a 1-D isotropic spectrum at the given truncation scale."""

    if truncation_scale is None:
        return spectrum

    if np.isscalar(truncation_scale):
        truncation_scale = float(truncation_scale)
        return spectrum.sel({"wavenumber": slice(2.0 * np.pi / truncation_scale)})

    raise ValueError("Unknown type for truncation_scale. Expecting a float.")


# --------------------------------------------------------------------------------------------------
# Spectra (scalar / cross / vector) with pre-FFT weighting (unchanged API)
# --------------------------------------------------------------------------------------------------

def _add_at_dc(power: xr.DataArray, mean_product: xr.DataArray, ny: int) -> xr.DataArray:
    """power plus mean_product at k = 0 (kx index 0, ky index ny // 2 of the shifted axis).

    Always added, also when it is zero: testing it first (mean_product.any()) would compute the
    whole field on a Dask array while the graph is built, once per spectrum.
    """
    mask = np.zeros((power.sizes["ky"], power.sizes["kx"]), dtype=bool)
    mask[ny // 2, 0] = True
    mask = xr.DataArray(mask, dims=("ky", "kx"))
    return power + mean_product.where(mask, other=0.0)


def scalar_spectrum(field: xr.DataArray) -> xr.DataArray:
    """Return 2-D power spectrum |F(k)|^2 over the last two spatial axes.

    rFFT path:
      - _real_fft2_shifted returns (ky shifted, kx non-negative) complex spectrum
      - we compute |F|^2
      - interior-kx doubling is already encoded by √2 amplitude in _real_fft2_shifted
    """
    dims = get_spatial_dims(field)  # e.g., ("y","x")
    ny, nx = field.sizes[dims[0]], field.sizes[dims[1]]
    nx_pos = nx // 2 + 1

    # Pre-FFT: taper and sqrt(area) weighting
    field_w, ms_normalize, mu_removed = _apply_weighting(field)

    def _pow(a):
        spec = _real_fft2_shifted(a)
        pwr = (spec.conj() * spec).real  # power
        return pwr

    power = xr.apply_ufunc(
        _pow, field_w,
        input_core_dims=[list(dims)],
        output_core_dims=[["ky", "kx"]],
        dask="parallelized",
        vectorize=True,
        keep_attrs=True,
        dask_gufunc_kwargs={
            "allow_rechunk": True,
            "output_sizes": {"ky": ny, "kx": nx_pos},
            "meta": np.array((), dtype=np.float64),
        }
    )

    # Undo taper energy loss (Parseval consistency). Area sqrt-weight is self-normalizing.
    if ms_normalize != 0:
        power = power / ms_normalize

    # ensure dimensions exist
    if "ky" not in power.dims or "kx" not in power.dims:
        power = power.rename({dims[0]: "ky", dims[1]: "kx"})

    # Restore the field mean removed by the detrending at k = 0 (zero without detrending)
    power = _add_at_dc(power, mu_removed * mu_removed, ny)

    # the rFFT length nx // 2 + 1 does not tell an odd nx from the even nx - 1: keep it
    return power.assign_coords(nx_grid=nx)


def scalar_cross_spectrum(field1: xr.DataArray, field2: xr.DataArray) -> xr.DataArray:
    """Return 2-D cross-spectrum Re{F1*(k) F2(k)} over the horizontal dims.

    Notes
    -----
    rFFT path (half-plane in kx, ky shifted). Interior-kx ×2 is implicitly handled
    via the √2 amplitude in _real_fft2_shifted.
    """
    dims = get_spatial_dims(field1)
    ny, nx = field1.sizes[dims[0]], field1.sizes[dims[1]]
    nx_pos = nx // 2 + 1

    field1_w, ms1, mu_removed_1 = _apply_weighting(field1)
    field2_w, ms2, mu_removed_2 = _apply_weighting(field2)

    def _cross(a, b):
        s1 = _real_fft2_shifted(a)
        s2 = _real_fft2_shifted(b)
        return (s1.conj() * s2).real

    power = xr.apply_ufunc(
        _cross, field1_w, field2_w,
        input_core_dims=[list(dims), list(dims)],
        output_core_dims=[["ky", "kx"]],
        dask="parallelized",
        vectorize=True,
        keep_attrs=True,
        dask_gufunc_kwargs={
            "allow_rechunk": True,
            "output_sizes": {"ky": ny, "kx": nx_pos},
            "meta": np.array((), dtype=np.float64),
        }
    )

    # Apply window correction
    ms_normalize = (ms1 * ms2) ** 0.5 if (ms1 > epsilon and ms2 > epsilon) else 1.0

    if ms_normalize != 0:
        power = power / ms_normalize

    # ensure dimensions exist
    if "ky" not in power.dims or "kx" not in power.dims:
        power = power.rename({dims[0]: "ky", dims[1]: "kx"})

    # Restore the field means removed by the detrending at k = 0 (zero without detrending)
    power = _add_at_dc(power, mu_removed_1 * mu_removed_2, ny)

    # the rFFT length nx // 2 + 1 does not tell an odd nx from the even nx - 1: keep it
    return power.assign_coords(nx_grid=nx)


def vector_cross_spectrum(vec1: xr.DataArray, vec2: xr.DataArray) -> xr.DataArray:
    """Sum of cross-spectra of matching components of two 2D vectors.

    Returns ⟨u1, u2⟩ + ⟨v1, v2⟩ in spectral space.
    """
    if "comp" not in vec1.dims or "comp" not in vec2.dims:
        raise ValueError("vector_cross_spectrum expects inputs with 'comp' dimension")
    u_term = scalar_cross_spectrum(vec1.sel(comp="u"), vec2.sel(comp="u"))
    v_term = scalar_cross_spectrum(vec1.sel(comp="v"), vec2.sel(comp="v"))
    return u_term + v_term


def dc_component(spectrum: xr.DataArray) -> xr.DataArray:
    """The k = 0 (domain-mean) value of a 2-D spectrum from scalar_spectrum,
    scalar_cross_spectrum or vector_cross_spectrum (ky shifted: k = 0 at ky index ny // 2, kx
    index 0). isotropize leaves it out unless include_dc."""
    ny = int(spectrum.sizes["ky"])
    dc = spectrum.isel(ky=ny // 2, kx=0)
    return dc.drop_vars([c for c in ("ky", "kx", "nx_grid") if c in dc.coords])


def taper_bounded(field: xr.DataArray, dims) -> xr.DataArray:
    """The field tapered along each of ``dims`` (the window of SPECTRAL_CFG["taper"] for that
    axis, DPSS by default), rescaled so that its mean square is kept, with the axes marked
    periodic: mean + W (f - mean) / rms(W), the mean taken with weights W².

    On a bounded axis the FFT treats the domain as periodic, so the jump between the two ends
    leaks into every wavenumber of the energy spectra; the tapered field goes to zero at both
    ends and has no jump. The tapered field is periodic, so the Helmholtz split of a tapered wind
    is exact (RKE + DKE = HKE in every mode). The cost is the resolution of the window: each
    mode is spread over the width of its transform (a few of the lowest shells for DPSS with
    NW = 2.5), and the mean square is weighted towards the centre of the domain.
    """
    y_dim, x_dim = get_spatial_dims(field)
    taper_cfg = SPECTRAL_CFG.get("taper", {})
    weight = xr.DataArray(1.0)
    for dim in dims:
        spec = taper_cfg.get("y" if dim == y_dim else "x", "dpss")
        window = _make_taper(field.sizes[dim], spec)
        window = window / np.sqrt(np.mean(window ** 2))
        weight = weight * xr.DataArray(window, dims=dim, coords={dim: field[dim]})
    spatial = (y_dim, x_dim)
    w2 = (weight ** 2).broadcast_like(field.isel({d: 0 for d in field.dims if d not in spatial},
                                                 drop=True))
    mean = (field * w2).sum(spatial) / w2.sum(spatial)
    out = mean + weight * (field - mean)
    for dim in dims:
        out = out.assign_coords({dim: (dim, field[dim].values, dict(field[dim].attrs, periodic=1))})
    return out.transpose(*field.dims)


def _prep_bins(nx_fft: int, ny: int, dx: float, dy: float, nyquist=True, include_dc=False,
               nx: int | None = None):
    """
    Precompute bin index. Non-overlapping, variance-conserving radial bins.

    Parameters
    ----------
    nx_fft : int
        Spectral size along x (rFFT half-plane): Nx//2 + 1
    ny : int
        Spectral size along y: Ny
    dx : float
        Physical spacing along x (meters)
    dy : float
        Physical spacing along y (meters)
    nyquist : bool
        Whether to retain only radii <= pi / max(dx, dy), including the circle.
        False retains all radii through the Fourier-grid corners.
    nx : int, optional
        Physical size along x. nx_fft = nx // 2 + 1 holds for nx and nx + 1 alike (odd nx); without
        it, nx = 2 (nx_fft - 1) is assumed, which shifts every kx of an odd grid by nx / (nx - 1).
    Returns
    -------
    centers : (n_bins,) float64
        Bin center wavenumbers (radians/meter), aligned to legacy spacing.
    bin_idx2d : (ny, nx_fft) int32
        2-D bin index array; -1 for out-of-bounds.
    Notes
    -----
      - rFFT-aware
      - kx is non-negative via rfftfreq(nx), while ky is symmetric
      - Δ = 2π / min(dx*Nx_full, dy*ny)  (legacy center spacing)
      - centers at nΔ (drop inner < Δ/2 ring), identical to legacy layout
    """
    # physical Nx: given, or reconstructed from the rFFT size (exact for even Nx only)
    if nx is None:
        nx = 2 * (nx_fft - 1)
    elif nx // 2 + 1 != nx_fft:
        raise ValueError(f"nx = {nx} does not match the rFFT size {nx_fft}")

    kh_grid = horizontal_wavenumber_magnitude(nx, ny, dx, dy)

    delta = 2.0 * np.pi / min(dx * nx, dy * ny)

    # Explicit Nyquist cutoff (if requested)
    nyq = np.pi / max(dx, dy)
    k_cut = min(nyq, float(kh_grid.max())) if nyquist else float(kh_grid.max())

    # build edges for k >= Δ/2
    start = 0.5 * delta
    n_bins = int(np.floor((k_cut - start) / delta + epsilon))
    if (k_cut - start) - n_bins * delta > epsilon:
        n_bins += 1

    # bin edges and centers
    edges = start + np.arange(0, n_bins, dtype=np.float64) * delta
    # last edge just above k_cut: modes exactly at k_cut (the Nyquist column, or the corner mode
    # with nyquist=False) belong to the last bin. epsilon * delta alone is below the resolution of
    # k_cut, which dropped them.
    last = max(k_cut, start + n_bins * delta)
    edges = np.concatenate([edges, [last * (1.0 + 1e-9)]])

    centers = 0.5 * (edges[:-1] + edges[1:])
    centers = delta * np.rint(centers / delta)

    # On a non-square domain, Δ follows the shorter side, so the first modes along the longer side
    # have 0 < |k| < Δ/2: they belong to the first bin (dropping them lost their variance). The DC
    # pixel stays out unless include_dc.
    edges[0] = 0.0

    # 2-D bin index array
    bin_idx2d = np.digitize(kh_grid, edges, right=False) - 1
    if nyquist:
        # Shell edges may extend past the cutoff to preserve the legacy centers.
        # Enforce the circle independently; allow only roundoff at its boundary.
        cutoff_tol = 8.0 * np.finfo(kh_grid.dtype).eps * nyq
        bin_idx2d[kh_grid > nyq + cutoff_tol] = -1
    bin_idx2d[ny // 2, 0] = -1

    if include_dc:
        # Insert DC bin at index 0 for the single pixel (ky0, kx0)
        ky0 = ny // 2  # ky is centered
        # Shift existing non-negative rings up by +1
        bin_idx2d += (bin_idx2d >= 0)
        # Place DC at 0
        bin_idx2d[ky0, 0] = 0
        # Prepend DC center 0.0
        centers = np.concatenate([[0.0], centers])

    n_bins = centers.size
    # **Sanitize**: anything outside [0, n_bins-1] → -1
    bin_idx2d[(bin_idx2d < 0) | (bin_idx2d >= n_bins)] = -1

    return centers, bin_idx2d


def _azimuthal_bincount(block: np.ndarray, bin_idx2d: np.ndarray, n_bins: int) -> np.ndarray:
    """
    Sum values into fine non-overlapping bins via bincount.

    Parameters
    ----------
    block : (ny, nx) spectrum values for one (time,z,...) slice
    bin_idx2d : (ny, nx) 2-D bin index array
    n_bins: number of final bins

    Returns
    -------
        binned spectrum
    """
    flat = block.reshape(-1)
    bins = bin_idx2d.reshape(-1)
    valid = bins >= 0

    binned_block = np.bincount(np.where(valid, bins, 0),
                               weights=np.where(valid, flat, 0.0),
                               minlength=n_bins)
    return binned_block


def accumulate(da: xr.DataArray) -> xr.DataArray:
    """Cumulative integral toward low wavenumbers along ``k`` → ``wavenumber``."""
    sorted_da = da.sortby("wavenumber", ascending=False)
    return sorted_da.cumsum("wavenumber").sortby("wavenumber")


def isotropize(spectrum: xr.DataArray, dx: float, dy: float,
               nyquist: bool = True, cumulative: bool = False,
               include_dc: bool = False) -> xr.DataArray:
    """Variance-conserving azimuthally average a 2-D spectrum to a 1-D isotropic spectrum.

    Accepts spectra with dims ('ky','kx'), where kx is the rFFT half-plane.
      - doubles interior kx columns (except DC and Nyquist)

    Returns
    -------
    xr.Dataset
        Contains wavenumber coordinate ``k`` and the 1‑D spectrum in
        variable ``spectrum_1d``. Leading dims (e.g., time, z) are preserved.
    """
    if not {"ky", "kx"} <= set(spectrum.dims):
        # allow physical dims as a fallback, but you should be feeding spectra here
        y_dim, x_dim = get_spatial_dims(spectrum)
        spectrum = spectrum.rename({y_dim: "ky", x_dim: "kx"})

    # Get kappa bins and 2D bin index array
    nky, nkx = int(spectrum.sizes["ky"]), int(spectrum.sizes["kx"])
    # physical length along x, carried by the 2-D spectra (scalar_spectrum, scalar_cross_spectrum)
    nx_grid = int(spectrum["nx_grid"]) if "nx_grid" in spectrum.coords else None
    spectrum = spectrum.drop_vars("nx_grid", errors="ignore")

    # bins & index
    wavenumber, idx2d = _prep_bins(nkx, nky, dx, dy, nyquist=nyquist, include_dc=include_dc,
                                   nx=nx_grid)
    idx2d = xr.DataArray(idx2d, dims=("ky", "kx"))

    # Apply binning of 2D to 1D spectrum
    spec1d = xr.apply_ufunc(
        _azimuthal_bincount,
        spectrum, idx2d, wavenumber.size,
        input_core_dims=[("ky", "kx"), ("ky", "kx"), []],
        output_core_dims=[["wavenumber"]],
        vectorize=True,
        dask="parallelized",
        dask_gufunc_kwargs={
            "output_sizes": {"wavenumber": wavenumber.size},
            "allow_rechunk": False,
            "meta": np.array((), dtype=spectrum.dtype),
        },
        keep_attrs=True,
    )

    # assign coords and name: Should retain name from input if present
    spec1d = spec1d.rename(spec1d.name or "spectrum_1d")
    spec1d = spec1d.assign_coords(wavenumber=("wavenumber", wavenumber))

    if cumulative:
        spec1d = accumulate(spec1d)

    return spec1d
