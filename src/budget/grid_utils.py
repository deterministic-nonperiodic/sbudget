"""
increments.py

Utilities for generating scale increments, separation vectors, angular
weights, and r-bin masks for structure-function analysis on Cartesian
or geographic grids.

This module guarantees full consistency with compensated-kernel
integration rules.
"""

from typing import Optional, Union, Tuple, List

import numpy as np
import xarray as xr
from pint import Quantity
from pyproj import Geod

from .cf_coords import is_geographic_grid, _is_global_longitude, get_spatial_dims
from .constants import epsilon

_GEODE = Geod(ellps="WGS84")


# ============================================================================
# Section 1 — Small Utilities (Internal functions omitted for brevity)
# ============================================================================

def _ensure_1d_numeric(arr) -> Optional[np.ndarray]:
    """ Convert arr to a 1D float numpy array if arr is not None. """
    if arr is None:
        return None
    arr = np.atleast_1d(arr)
    return arr.astype(float, copy=False)


# ============================================================================
# Section 2 — Grid Metrics (Internal functions omitted for brevity)
# ============================================================================

def _get_spacing(
        coord: xr.DataArray,
        center: float,
        use_geode: bool,
        axis: str,
) -> float:
    """ Compute approximate grid spacing between first two coordinate entries. """
    if not use_geode:
        return float(np.abs(np.median(np.diff(coord.values))))

    if axis == "x":
        _, _, dist = _GEODE.inv(coord[0].item(), center, coord[1].item(), center)
    else:
        _, _, dist = _GEODE.inv(center, coord[0].item(), center, coord[1].item())

    return float(dist)


def periodic_dims(ds: xr.Dataset, axes=None) -> list[str]:
    """Horizontal dimensions on which the data are periodic: those named in ``axes`` ("x"/"y"
    or the dimension names) plus a global longitude."""
    y_dim, x_dim = get_spatial_dims(ds)
    names = {"x": x_dim, "y": y_dim, x_dim: x_dim, y_dim: y_dim}
    unknown = [a for a in (axes or []) if a not in names]
    if unknown:
        raise ValueError(f"periodic_axes {unknown}: expected x, y, {x_dim} or {y_dim}")
    dims = {names[a] for a in (axes or [])}
    if _is_global_longitude(ds[x_dim]):
        dims.add(x_dim)
    return sorted(dims)


# Seam test: RMS jump between the last and first points over the RMS neighbour difference.
# A periodic axis sampled without its end point gives ~1 (the seam is one more neighbour pair),
# one that repeats its first point at the end gives ~0, a bounded (cut) axis gives >> 1 (smooth
# synthetic fields: 0.97-1.13 periodic, 2.6-3.7 cut; fields with small-scale structure give
# larger values when cut). An axis misread as periodic has a seam jump of at most two
# neighbour differences, which the wrap-around derivative tolerates.
SEAM_DUPLICATE_MAX = 0.25
SEAM_PERIODIC_MAX = 2.0


def seam_ratio(ds: xr.Dataset, dim: str, variables=("u", "v"), max_levels: int = 5) -> float:
    """RMS of f[-1] - f[0] over the RMS of f[i+1] - f[i] along ``dim``, for the horizontal wind,
    on at most ``max_levels`` levels and the first and last times (cheap on large inputs)."""
    fields = [ds[v] for v in variables if v in ds]
    if not fields:
        raise ValueError(f"seam_ratio: none of {variables} in the dataset")
    sub = {}
    for d in fields[0].dims:
        if d == "time" and ds.sizes[d] > 2:
            sub[d] = [0, ds.sizes[d] - 1]
        elif d == "z" and ds.sizes[d] > max_levels:
            sub[d] = np.linspace(0, ds.sizes[d] - 1, max_levels).round().astype(int).tolist()
    seam = neighbour = 0.0
    for f in fields:
        f = f.isel(sub).astype("float64")
        seam += float(((f.isel({dim: -1}) - f.isel({dim: 0})) ** 2).mean())
        neighbour += float((f.diff(dim) ** 2).mean())
    return float(np.sqrt(seam / neighbour)) if neighbour > 0 else 0.0


END_POINT_CHOICES = ("auto", "drop", "keep")


def resolve_periodic_axes(ds: xr.Dataset, axes=None, end_point: str = "auto"):
    """Periodic horizontal dimensions, and the dataset reduced to one period along them.

    axes None or "auto" (default): an axis is periodic if its seam ratio (see seam_ratio) is at
    most SEAM_PERIODIC_MAX, or it is a global longitude; a list names them explicitly ([] or
    "none": none but a global longitude).

    end_point sets which points of a periodic axis make up one period, so that the FFT and the
    wrap-around derivative see it once:
      "auto" (default): the last point is dropped if the seam ratio is below SEAM_DUPLICATE_MAX,
          i.e. if it repeats the first point;
      "drop": the last point is dropped on every periodic axis, for grids whose last point
          closes the period (sampled on [a, a + L]); where the fields are nearly uniform near the
          edges, the seam test cannot tell such a point from a distinct one;
      "keep": no point is dropped, for grids sampled on [a, a + L).
    Bounded axes are never trimmed.

    Returns (dataset, periodic dims, {dim: (seam ratio, status)}).
    """
    end_point = _check_end_point(end_point)
    y_dim, x_dim = get_spatial_dims(ds)
    if isinstance(axes, str):
        axes = None if axes.lower() == "auto" else [] if axes.lower() == "none" else [axes]
    if axes is not None and [str(a).lower() for a in axes] in (["auto"], ["none"]):
        axes = None if str(axes[0]).lower() == "auto" else []
    ratios = {d: seam_ratio(ds, d) for d in (y_dim, x_dim)}
    if axes is None:
        periodic = {d for d, r in ratios.items() if r <= SEAM_PERIODIC_MAX}
        periodic |= set(periodic_dims(ds, []))
    else:
        periodic = set(periodic_dims(ds, axes))
    ds, report = reduce_to_period(ds, periodic, end_point, ratios)
    for d in (y_dim, x_dim):
        report.setdefault(d, (ratios[d], "bounded"))
    return ds, sorted(periodic), {d: report[d] for d in (y_dim, x_dim)}


def _check_end_point(end_point):
    end_point = "auto" if end_point is None else str(end_point).lower()
    if end_point not in END_POINT_CHOICES:
        raise ValueError(f"end_point {end_point!r}: expected one of {END_POINT_CHOICES}")
    return end_point


def reduce_to_period(ds: xr.Dataset, dims, end_point: str = "auto", ratios=None):
    """The dataset reduced to one period along the periodic dimensions ``dims``, by the rule of
    ``end_point`` (see resolve_periodic_axes); ``ratios`` are seam ratios already computed.

    Returns (dataset, {dim: (seam ratio, status)}) for the dimensions in ``dims``.
    """
    end_point = _check_end_point(end_point)
    ratios = dict(ratios or {})
    report = {}
    for d in sorted(dims):
        if d not in ratios:
            ratios[d] = seam_ratio(ds, d)
        if end_point == "drop":
            ds = ds.isel({d: slice(0, -1)})
            report[d] = (ratios[d], "periodic, end point dropped (end_point drop)")
        elif end_point == "auto" and ratios[d] < SEAM_DUPLICATE_MAX:
            ds = ds.isel({d: slice(0, -1)})
            report[d] = (ratios[d], "periodic, repeated end point dropped")
        elif end_point == "keep":
            report[d] = (ratios[d], "periodic, end point kept (end_point keep)")
        else:
            report[d] = (ratios[d], "periodic")
    return ds, report


def infer_boundary_conditions(x_coord: xr.DataArray, **kwargs) -> tuple[str, str]:
    """ Infer boundary conditions (periodic for global domains). """
    x_boundary = kwargs.get("x_coord_boundary", "reflect")

    if x_boundary != "periodic" and _is_global_longitude(x_coord):
        print(f"[boundary_condition] Global domain detected; "
              f"overriding user defined {x_boundary} with {'periodic'}")
        x_boundary = "periodic"

    y_boundary = kwargs.get("y_coord_boundary", "reflect")
    return x_boundary, y_boundary


def compute_geodesic_domain_lengths(
        x: xr.DataArray,
        y_min: float,
        y_max: float,
        x_center: float,
        y_center: float,
) -> Tuple[float, float]:
    """ Compute domain extent (Lx, Ly) in meters on a geographic grid. """

    if _is_global_longitude(x):
        _, _, half = _GEODE.inv(0, y_center, 180, y_center)
        lx = 2 * half
    else:
        x_min, x_max = float(x.min()), float(x.max())
        _, _, lx = _GEODE.inv(x_min, y_center, x_max, y_center)

    _, _, ly = _GEODE.inv(x_center, y_min, x_center, y_max)
    return float(lx), float(ly)


def compute_grid_metrics(
        x: xr.DataArray,
        y: xr.DataArray,
) -> Tuple[bool, Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    """ Compute grid metrics (geode flag, resolution, center, domain size). """
    use_geode = is_geographic_grid(x, y)

    # grid center
    x_center, y_center = float(x.mean()), float(y.mean())

    # grid spacing
    dx = max(_get_spacing(x, y_center, use_geode, axis="x"), epsilon)
    dy = max(_get_spacing(y, x_center, use_geode, axis="y"), epsilon)

    # domain size
    x_min, x_max = float(x.min()), float(x.max())
    y_min, y_max = float(y.min()), float(y.max())

    if use_geode:
        lx, ly = compute_geodesic_domain_lengths(x, y_min, y_max, x_center, y_center)
    else:
        lx, ly = (x_max - x_min, y_max - y_min)

    return use_geode, (dx, dy), (x_center, y_center), (lx, ly)


# ============================================================================
# Section 3 — Kernel Grid Generation (r-values and scales)
# ============================================================================

def _sanitize_scales(
        scales: Optional[Union[List[float], np.ndarray, float]],
        r_step: float,
        verbose: bool = False,
) -> Optional[np.ndarray]:
    """ Sanitize user-provided scale list. """
    if scales is None:
        return None

    arr = _ensure_1d_numeric(scales)
    if arr.size == 0 or not np.all(np.isfinite(arr)) or np.any(arr < r_step):
        raise ValueError(f"scales must be finite and at least the grid spacing ({r_step:g} m)")
    return np.unique(arr)


def compute_kernel_grid(
        grid_res: Tuple[float, float],
        domain_size: Tuple[float, float],
        scales: Optional[Union[float, Quantity, List[float], np.ndarray]] = None,
        max_distance: Optional[Union[float, Quantity]] = None,
        verbose: bool = False,
) -> Tuple[xr.DataArray, xr.DataArray]:
    """
    Compute the radial separation grid `r` and the filter-scale coordinate `scale`.
    """
    r_step = max(grid_res)
    half_domain = min(domain_size) / 2.0

    # Normalize max_distance
    max_r = None
    if max_distance is not None:
        if isinstance(max_distance, Quantity):
            max_r = float(max_distance.to("meter").magnitude)
        else:
            max_r = float(max_distance)
        if max_r <= 0: raise ValueError("max_distance must be positive.")

    # Sanitize scales
    scales_arr = _sanitize_scales(scales, r_step, verbose)
    max_scale = float(scales_arr.max()) if scales_arr is not None else None

    # Determine r_max (Effective max radial separation)
    eff_max_r = half_domain
    if max_r is not None:
        eff_max_r = min(eff_max_r, max_r)
    if scales_arr is not None:
        eff_max_r = min(eff_max_r, 2 * max_scale)  # Kernel support condition

    if eff_max_r < r_step:
        raise ValueError(f"Effective r_max ({eff_max_r:.2f}) < r_step ({r_step:.2f}).")

    # Create r-values
    r_values = np.arange(r_step, eff_max_r + r_step * 0.51, r_step)
    if r_values.size == 0: raise ValueError("Failed to generate r-values.")

    # Explicit scales are never substituted or silently dropped. The mollifier
    # has radius 2*ell; a bin's mean radius is not its support boundary.
    if scales_arr is None:
        final_scales = r_values[r_values <= eff_max_r / 2.0]
        if final_scales.size == 0:
            raise ValueError("Domain/separation limit is too small for a supported filter scale")
    else:
        if np.any(2.0 * scales_arr > eff_max_r * (1.0 + 1e-12)):
            raise ValueError(f"Requested scales need separation radius 2*ell; maximum supported "
                             f"scale is {eff_max_r / 2:g} m. Increase the domain/max_r or "
                             "request smaller scales.")
        final_scales = scales_arr

    # Create kernel coordinates
    r_da = xr.DataArray(r_values, name="r", dims="r",
                        attrs={"standard_name": "radial_distance",
                               "long_name": "Separation distance", "units": "m",
                               "max_separation": eff_max_r})

    scale_da = xr.DataArray(final_scales, name="scale", dims="scale",
                            attrs={"standard_name": "horizontal_scale",
                                   "long_name": "horizontal scale", "units": "m"})

    return r_da, scale_da


# ============================================================================
# Section 4 — Shift Grid Construction
# ============================================================================

def build_shift_grid(
        max_r: float,
        grid_res: Tuple[float, float]
) -> Tuple[xr.DataArray, xr.DataArray]:
    """ Construct integer shift grids and their 1D coordinates. """
    max_nx = int(np.ceil(max_r / grid_res[0]))
    max_ny = int(np.ceil(max_r / grid_res[1]))

    # Grid search space centered at 0
    nx_values = np.arange(-max_nx, max_nx + 1, 1, dtype=int)
    ny_values = np.arange(-max_ny, max_ny + 1, 1, dtype=int)

    nx = xr.DataArray(nx_values, dims="nx")
    ny = xr.DataArray(ny_values, dims="ny")

    return nx, ny


# ============================================================================
# Section 5 — Distance and Angle Computation
# ============================================================================

def compute_cartesian_distance_angle(
        nx_da: xr.DataArray,
        ny_da: xr.DataArray,
        grid_res: Tuple[float, float],
) -> Tuple[xr.DataArray, xr.DataArray]:
    """ Compute distances and angles from index offsets on Cartesian grids. """
    dx, dy = grid_res
    dxg = nx_da * dx
    dyg = ny_da * dy

    dist = np.sqrt(dxg ** 2 + dyg ** 2)
    ang = np.arctan2(dyg, dxg)

    return (
        xr.DataArray(dist, dims=("ny", "nx"), name="distance_grid"),
        xr.DataArray(ang, dims=("ny", "nx"), name="angle_grid"),
    )


def compute_geodesic_distance_angle(
        nx_da: xr.DataArray,
        ny_da: xr.DataArray,
        grid_res: Tuple[float, float],
        center: Tuple[float, float],
) -> Tuple[xr.DataArray, xr.DataArray]:
    """ Compute distances and angles using geodesic geometry. """
    dx, dy = grid_res
    lon0, lat0 = center

    dxm = nx_da * dx
    dym = ny_da * dy
    approx_dist = np.sqrt(dxm ** 2 + dym ** 2)

    cart_ang = np.arctan2(dym, dxm)
    az_deg = 90 - np.rad2deg(cart_ang)

    lon_f, lat_f, _ = _GEODE.fwd(
        np.full_like(approx_dist, lon0),
        np.full_like(approx_dist, lat0),
        az_deg,
        approx_dist,
    )

    az1, _, dist = _GEODE.inv(
        np.full_like(lon_f, lon0),
        np.full_like(lat_f, lat0),
        lon_f,
        lat_f,
    )

    math_angle = np.deg2rad(90 - az1)

    return (
        xr.DataArray(dist, dims=("ny", "nx"), name="distance_grid"),
        xr.DataArray(math_angle, dims=("ny", "nx"), name="angle_grid"),
    )


def compute_distance_angle(
        nx_da: xr.DataArray,
        ny_da: xr.DataArray,
        grid_res: Tuple[float, float],
        use_geode: bool,
        center: Tuple[float, float],
) -> Tuple[xr.DataArray, xr.DataArray]:
    """ Dispatch Cartesian or geodesic distance calculation. """
    # 2D grids with dims ("ny", "nx")
    ny_grid, nx_grid = xr.broadcast(ny_da, nx_da)

    if use_geode:
        return compute_geodesic_distance_angle(nx_grid, ny_grid, grid_res, center)

    # fallback: Cartesian
    return compute_cartesian_distance_angle(nx_grid, ny_grid, grid_res)


# ============================================================================
# Section 6 — Angle Weights
# ============================================================================

def compute_angle_weights(angle_vals: np.ndarray) -> xr.DataArray:
    """ Compute normalized weights for each angle based on multiplicity. """
    flat = angle_vals.flatten().round(10)
    uniq, counts = np.unique(flat, return_counts=True)
    inv = {u: 1.0 / c for u, c in zip(uniq, counts)}

    weights = np.vectorize(inv.get)(angle_vals.round(10))
    return xr.DataArray(weights, dims=("ny", "nx"), name="angle_weight")


# ============================================================================
# Section 7 — r-Bin Mask
# ============================================================================

def compute_lattice_r_bins(
        distances: np.ndarray,
        r_step: float,
        r_max: float,
        exact_factor: float = 8.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Radial bins for the lattice quadrature of the scale-transfer integral.

    Every distinct lattice distance below ``exact_factor * r_step`` gets its own bin, so the
    integral is an exact lattice sum where the kernel varies fastest (small scales). Beyond,
    bins have width ``r_step`` and are centred on multiples of ``r_step``.

    Returns
    -------
    bounds : (2, n_bins) lower and upper bin edges
    centers : (n_bins,) mean distance of the shifts in each bin (kernel evaluation points)
    """
    d = distances[(distances > 0) & (distances <= r_max + 0.5 * r_step)]
    r_exact = min(exact_factor * r_step, r_max)

    small = np.unique(np.round(d[d < r_exact], 6))
    if small.size:
        mids = 0.5 * (small[:-1] + small[1:])
        small_edges = np.concatenate([[0.5 * small[0]], mids, [small[-1] + 1e-6 * r_step]])
    else:
        small_edges = np.array([0.0])

    start = small_edges[-1]
    j0 = int(np.ceil(start / r_step - 0.5))
    big_edges = (np.arange(j0, int(np.floor(r_max / r_step)) + 1) + 0.5) * r_step
    big_edges = big_edges[big_edges > start]
    edges = np.concatenate([small_edges, big_edges])

    # Bin centres: mean distance of the shifts falling in each bin; drop empty bins
    idx = np.digitize(d, edges) - 1
    valid = (idx >= 0) & (idx < edges.size - 1)
    counts = np.bincount(idx[valid], minlength=edges.size - 1)
    sums = np.bincount(idx[valid], weights=d[valid], minlength=edges.size - 1)
    centers = sums / np.maximum(counts, 1)

    keep = counts > 0
    bounds = np.stack([edges[:-1][keep], edges[1:][keep]])
    return bounds, centers[keep]


def compute_r_mask_from_bins(
        distances: np.ndarray,
        bounds: np.ndarray,
        centers: np.ndarray,
        nx: xr.DataArray,
        ny: xr.DataArray,
) -> xr.DataArray:
    """ Boolean mask (r, ny, nx) assigning each shift to the bin [lower, upper). """
    lower = bounds[0][:, None, None]
    upper = bounds[1][:, None, None]
    mask = (distances[None] >= lower) & (distances[None] < upper)

    coords = {"r": centers, "ny": ny, "nx": nx}
    return xr.DataArray(mask, dims=("r", "ny", "nx"), coords=coords, name="r_mask")


def compute_r_mask(
        distances: np.ndarray,
        r_values: np.ndarray,
        nx: xr.DataArray,
        ny: xr.DataArray,
) -> xr.DataArray:
    """ Build a boolean mask selecting which shifts fall into which r-bin (uniform bins). """
    r_step = np.diff(r_values)[0] if r_values.size > 1 else r_values[0]  # Handle single r-step case

    lower = r_values[:, None, None] - r_step / 2
    upper = r_values[:, None, None] + r_step / 2

    mask = (distances[None] >= lower) & (distances[None] < upper)

    coords = {"r": r_values, "ny": ny, "nx": nx}
    return xr.DataArray(mask, dims=("r", "ny", "nx"), coords=coords, name="r_mask")


# ============================================================================
# Section 8 — Post-Filtering Scale Adjustment
# ============================================================================

def adjust_scales_after_r_filter(
        scale_da: xr.DataArray,
        r_da: xr.DataArray,
        verbose: bool = False,
        *, support_radius: float | None = None,
        explicit: bool = True,
) -> xr.DataArray:
    """Validate support without replacing requested scales by bin-center values.

    The caller supplies the geometric support radius (or metadata), reduced to
    the first missing lattice shift if radial filtering has left any holes.
    """
    if support_radius is None:
        support_radius = r_da.attrs.get("max_separation")
    if support_radius is None:
        raise ValueError("Geometric support_radius is required; bin centers do not define support")
    values = np.asarray(scale_da.values)
    keep = 2.0 * values <= float(support_radius) * (1.0 + 1e-12)
    if explicit and not np.all(keep):
        raise ValueError("Requested scales have incomplete lattice support after radial filtering; "
                         "reduce scales or use min_valid_shifts=1")
    if not np.any(keep):
        raise ValueError("No filter scales have complete lattice support")
    return scale_da.isel(scale=np.flatnonzero(keep))


# ============================================================================
# Section 9 — Directional Coverage Filter
# ============================================================================

def filter_by_directional_coverage(ds: xr.Dataset, min_valid_shifts: int = 10) -> np.ndarray:
    """ Determine which r-bins have enough directional sampling. """
    counts = ds["mask"].sum(("ny", "nx")).values
    return counts >= min_valid_shifts


# ============================================================================
# Section 10 — Main High-Level Function: scale_increments (ORCHESTRATOR)
# ============================================================================

def summarize_scales(values: np.ndarray, max_items: int = 7) -> str:
    """ Summarize scale values into a compact string representation. """
    values = np.asarray(values)

    if values.size <= max_items:
        return "[" + ", ".join(f"{v:g}" for v in values) + "]"

    head = "[" + ", ".join(f"{v:g}" for v in values[:2])
    tail = ", ".join(f"{v:g}" for v in values[-2:]) + "]"

    return head + ", ..., " + tail


def scale_increments(
        x_coord: xr.DataArray,
        y_coord: xr.DataArray,
        **kwargs,
) -> xr.Dataset:
    """
    Compute geometric separation quantities required for structure-function
    kernels by orchestrating all specialized helper functions.

    This function ensures full consistency with compensated integration rules:
        r_max ≥ 2*scale
    even after directional filtering.

    Parameters
    ----------
    x_coord, y_coord : xr.DataArray
        1D coordinate arrays.
    **kwargs :
        scales : float or array-like
            User-defined filter scales.
        max_r : float or Quantity
            Maximum separation limit.
        resolution_factor : int
            Shift-grid density factor.
        min_valid_shifts : int
            Minimum number of shifts per r-bin (default 1: keep every non-empty bin, which the
            lattice quadrature requires; larger values drop area from the integral).
        exact_factor : float
            Distinct lattice distances below exact_factor * r_step get their own bin (default 8).
        verbose : bool
            Print diagnostics.

    Returns
    -------
    xr.Dataset
        Dataset containing: r (mean shift distance per bin), scale, mask, distance_grid,
        angle_grid, shift_area (area per lattice shift), bin_area (r), cell_area.
    """
    verbose = kwargs.get("verbose", False)
    min_shifts = kwargs.get("min_valid_shifts", 1)
    res_factor = kwargs.get("resolution_factor", 1)
    if not np.isfinite(res_factor) or res_factor < 1:
        raise ValueError("resolution_factor must be finite and >= 1 to cover kernel support")

    # Validation & Grid Metrics
    if not isinstance(x_coord, xr.DataArray) or x_coord.ndim != 1:
        raise TypeError("x_coord must be a 1D xarray.DataArray")
    if not isinstance(y_coord, xr.DataArray) or y_coord.ndim != 1:
        raise TypeError("y_coord must be a 1D xarray.DataArray")

    use_geode, grid_res, center, domain = compute_grid_metrics(x_coord, y_coord)
    # Endpoint-exclusive periodic coordinates include the closing grid cell.
    # Geographic global extents are handled by their existing geodesic metrics.
    if not use_geode:
        xb, yb = infer_boundary_conditions(x_coord, **kwargs)
        domain = tuple(length + step if boundary in ("periodic", "wrap") else length
                       for length, step, boundary in zip(domain, grid_res, (xb, yb)))

    # Kernel Coordinates (r, scale) - Defines the maximum extent
    r_da, scale_da = compute_kernel_grid(
        grid_res, domain,
        scales=kwargs.get("scales"),
        max_distance=kwargs.get("max_r"),
        verbose=verbose,
    )
    support_radius = float(r_da.attrs["max_separation"])
    r_max_pre_filter = max(float(r_da.max()), support_radius)

    # Shift Grid Construction: Use res_factor for larger grid
    nx_da, ny_da = build_shift_grid(r_max_pre_filter * res_factor, grid_res)

    # Distance, Angle, and Weights Calculation
    dist_da, angle_da = compute_distance_angle(nx_da, ny_da, grid_res, use_geode, center)

    # Lattice quadrature: every shift carries the area of one grid cell, so that summing over
    # shifts approximates the area integral over separations. Bins are exact lattice distances
    # at small r and r_step-wide annuli beyond.
    r_step = max(grid_res)
    cell_area = float(grid_res[0] * grid_res[1])
    bounds, centers = compute_lattice_r_bins(dist_da.values, r_step, r_max_pre_filter,
                                             exact_factor=kwargs.get("exact_factor", 8.0))
    r_mask = compute_r_mask_from_bins(dist_da.values, bounds, centers, nx_da, ny_da)
    r_da = r_mask["r"].assign_attrs(r_da.attrs)
    r_mask = r_mask.assign_coords(r=r_da)
    bin_area = (r_mask.sum(("ny", "nx")) * cell_area).rename("bin_area")

    # Assemble Initial Dataset
    ds = xr.Dataset(
        coords={"r": r_da, "scale": scale_da},
        data_vars={
            "mask": r_mask,
            "distance_grid": dist_da,
            "angle_grid": angle_da,
            "shift_area": xr.full_like(dist_da, cell_area).assign_attrs(units="m**2"),
            "bin_area": bin_area.assign_attrs(units="m**2"),
            "cell_area": xr.DataArray(cell_area, attrs={"units": "m**2"}),
            "delta_x_spacing": xr.DataArray(grid_res[0], attrs={"units": "m"}),
            "delta_y_spacing": xr.DataArray(grid_res[1], attrs={"units": "m"}),
        }
    )

    if verbose:
        print("====================  Scale Increments Summary  ====================")

    # Boundary Conditions
    x_boundary, y_boundary = infer_boundary_conditions(x_coord, **kwargs)
    if verbose:
        print(f"[GRID] Boundary conditions -> x: {x_boundary}, y: {y_boundary}")
    ds.attrs.update({"x_boundary_type": x_boundary, "y_boundary_type": y_boundary})

    # Directional Coverage Filtering (avoid poorly sampled r-bins)
    ds = ds.sel(r=filter_by_directional_coverage(ds, min_shifts))

    # Scale Adjustment after Filtering (Trimming the 'scale' coordinate)
    used = ds["mask"].any("r").values
    distances = ds["distance_grid"].values
    missing = distances[(distances > 0) & (distances < support_radius) & ~used]
    if missing.size:
        support_radius = min(support_radius, float(missing.min()))
    supported = adjust_scales_after_r_filter(
        scale_da, ds["r"], verbose, support_radius=support_radius,
        explicit=kwargs.get("scales") is not None)
    ds = ds.sel(scale=supported.values)
    ds.attrs["filter_support_radius"] = support_radius

    # Diagnostics
    if verbose:
        print(f"[GRID] Domain extension   : Lx={domain[0]:.2f} m, Ly={domain[1]:.2f} m")
        print(f"[GRID] Grid resolution    : dx = {grid_res[0]:8.2f} m, dy = {grid_res[1]:8.2f} m")
        print(f"[GRID] Effective range    : [{float(ds.r.min()):.2f}, {float(ds.r.max()):.2f}] m")
        print(f"[GRID] Retained {ds.scale.size:2d} scales : {summarize_scales(ds.scale.values)} m")
        print("====================================================================")

    # Force computation to NumPy on client for efficient Dask serialization
    return ds.compute()
