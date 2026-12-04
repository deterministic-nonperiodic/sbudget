from typing import Union, Literal

import numpy as np
import xarray as xr
from scipy.integrate import cumulative_trapezoid

from . import constants as cn
from .cf_coords import _is_z


# ---------------------------
# Helpers
# ---------------------------

def _infer_vertical_dim(pressure: xr.DataArray, temperature: xr.DataArray,
                        vertical_dim: str | None):
    """Pick the vertical dimension. If not given, infer from pressure (1D) or temperature."""
    if vertical_dim is not None:
        return vertical_dim
    if pressure.ndim == 1:
        # use its only dim (e.g., "level", "p", "z")
        return pressure.dims[0]
    # fallback: first shared dim
    common = [d for d in temperature.dims if
              d in pressure.dims and _is_z(str(d), temperature.coords)]
    if not common:
        raise ValueError("Cannot infer vertical dimension; please pass vertical_dim.")
    return common[0]


def _cumulative_trapezoidal(f: xr.DataArray, x: xr.DataArray,
                            dim: str, initial: float = 0.0):
    """
    Cumulative ∫ f(x) d(ln x) along dim using trapezoids, returning same length as input:
    result[0] = initial; result[i] = ∫_{x0}^{xi} f(x) d(ln x).
    """
    ln_x = np.log(x)

    # forward differences: Δ(x)_i = ln(p_{i+1}) - ln(p_i)
    dln_x = ln_x.shift({dim: -1}) - ln_x
    f_avg = 0.5 * (f + f.shift({dim: -1}))

    # increments aligned at i (exclude last NaN from shift)
    inc = (f_avg * dln_x).isel({dim: slice(0, -1)})

    # cumulative sum along dim and prepend the initial value at the first index
    cum = inc.cumsum(dim, skipna=True)

    # make a scalar "initial" with the same non-dim coords as a single slice
    init0 = xr.full_like(f.isel({dim: 0}), float(initial))
    out = xr.concat([init0, cum], dim=dim)

    # assign original coords for the output dim
    out = out.assign_coords({dim: f.coords[dim]})
    return out


def nh_pressure_derivative(f: xr.DataArray, p: xr.DataArray, zdim: str = "z",
                           edge_order: Literal[1, 2] = 2):
    # both f and p live on (..., z); this uses the actual dp/dz numerically
    df_dz = f.differentiate(zdim, edge_order=edge_order)
    dp_dz = p.differentiate(zdim, edge_order=edge_order)

    return df_dz / dp_dz


# ---------------------------
# Core functions
# ---------------------------

def height_to_geopotential(height: Union[xr.DataArray | float]) -> Union[xr.DataArray | float]:
    r"""Φ = g R_e z / (R_e + z)"""
    return (cn.g * cn.earth_radius * height) / (cn.earth_radius + height)


def geopotential_to_height(geopotential: Union[xr.DataArray | float]) -> Union[
    xr.DataArray | float]:
    r"""z = Φ R_e / (g R_e - Φ)"""
    return (geopotential * cn.earth_radius) / (cn.g * cn.earth_radius - geopotential)


def exner_function(pressure: xr.DataArray, reference_pressure: float = cn.ps) -> xr.DataArray:
    r"""Π = (p / p0)^κ"""
    return (pressure / reference_pressure) ** cn.chi


def potential_temperature(pressure: xr.DataArray, temperature: xr.DataArray) -> xr.DataArray:
    r"""θ = T / Π"""
    return temperature / exner_function(pressure)


def static_stability(
        pressure: xr.DataArray,
        temperature: xr.DataArray,
        vertical_dim: str | None = None,
        edge_order: Literal[1, 2] = 2
) -> xr.DataArray:
    """
    Static stability σ.

    - If coordinate="z": σ = ( (Rd*T/p)**2 / g ) * d(ln θ)/dz
      (assumes the coordinate for `vertical_dim` is height in meters)
    - If coordinate="p": σ = - (Rd*T/p) * d(ln θ)/dp
    """
    vertical_dim = _infer_vertical_dim(pressure, temperature, vertical_dim)
    theta = potential_temperature(pressure, temperature)

    ddp_ln_theta = nh_pressure_derivative(np.log(theta), pressure,
                                          zdim=vertical_dim, edge_order=edge_order)

    return - cn.Rd * (temperature / pressure) * ddp_ln_theta


def density(pressure: xr.DataArray, temperature: xr.DataArray,
            mixing_ration: xr.DataArray = None) -> xr.DataArray:
    r"""ρ = p / (R_d T)"""

    if mixing_ration is not None:
        # TODO: virtual temperature correction
        pass

    return pressure / (cn.Rd * temperature)


def specific_volume(pressure: xr.DataArray, temperature: xr.DataArray) -> xr.DataArray:
    r"""α = 1/ρ"""
    return 1.0 / density(pressure, temperature)


def vertical_velocity(omega: xr.DataArray, temperature: xr.DataArray,
                      pressure: xr.DataArray) -> xr.DataArray:
    r"""
    Convert ω = Dp/Dt (Pa s⁻¹) to w = Dz/Dt (m s⁻¹) via hydrostatic:
      ω ≈ - ρ g w  →  w ≈ - ω / (ρ g)
    """
    # Rely on xarray broadcasting by matching dims
    rho = density(pressure, temperature)
    return - omega / (cn.g * rho)


def pressure_vertical_velocity(w: xr.DataArray, temperature: xr.DataArray,
                               pressure: xr.DataArray) -> xr.DataArray:
    r"""
    Convert w = Dz/Dt (m s⁻¹) → ω = Dp/Dt (Pa s⁻¹) via hydrostatic:
      ω ≈ - ρ g w
    """
    rho = density(pressure, temperature)
    return - cn.g * rho * w


def brunt_vaisala_squared(
        theta: xr.DataArray,
        vertical_dim: str = "z",
        edge_order: Literal[1, 2] = 2,
) -> xr.DataArray:
    """
    N^2 = g d(ln θ)/dz
    """
    ddz_ln_theta = np.log(theta).differentiate(vertical_dim, edge_order=edge_order)
    return cn.g * ddz_ln_theta


def lorenz_parameter(
        theta: xr.DataArray,
        N2: xr.DataArray = None,
        vertical_dim: str = "z",
        edge_order: Literal[1, 2] = 2,
) -> xr.DataArray:
    """
    Lorenz static stability parameter γ:
      γ = g^2 / (N^2 θ^2)
    """
    if N2 is None:
        N2 = brunt_vaisala_squared(theta, vertical_dim=vertical_dim, edge_order=edge_order)

    return cn.g ** 2 / (N2 * theta ** 2)


def hydrostatic_exner_function(
        theta: xr.DataArray,
        pi_sfc: xr.DataArray,
        vertical_dim: str = "z",
        name: str = "exner_hydrostatic",
) -> xr.DataArray:
    """
    Compute the hydrostatic Exner pressure Π(z) by upward integration.

    Uses the hydrostatic relation

        ∂Π/∂z = -g / (c_p · θ)

    integrated upward with Π(z_min) = pi_sfc at the lowest supplied height.

    Parameters
    ----------
    theta : xr.DataArray
        Potential temperature [K].  May be chunked with Dask.
    pi_sfc : xr.DataArray
        Surface Exner pressure (dimensionless), broadcast-compatible with theta.
    vertical_dim : str
        Name of the height coordinate (default ``"z"``).  Coordinates may be
        in either ascending or descending order; orientation is handled internally.
    name : str
        Name assigned to the returned DataArray.

    Returns
    -------
    xr.DataArray
        Hydrostatic Exner pressure on the same grid as *theta*.
    """
    # Sort to ascending so integration always proceeds from surface upward;
    # remember the original coordinate order to restore it afterwards.
    original_order = theta[vertical_dim]
    theta_sorted = theta.sortby(vertical_dim)

    # Cumulative integration requires a single contiguous chunk along the vertical
    if hasattr(theta_sorted.data, "chunks"):
        theta_sorted = theta_sorted.chunk({vertical_dim: -1})

    # Integrand: ∂Π/∂z = -g / (c_p · θ)
    integrand = -(cn.g / cn.cp) / theta_sorted

    # Named inner function closes over z; apply_ufunc operates on the last axis
    z = theta_sorted[vertical_dim].values

    def _integrate(f: np.ndarray) -> np.ndarray:
        return cumulative_trapezoid(f, x=z, axis=-1, initial=0)

    cum_integral = xr.apply_ufunc(
        _integrate,
        integrand,
        input_core_dims=[[vertical_dim]],
        output_core_dims=[[vertical_dim]],
        dask="parallelized",
        output_dtypes=[float],
    )

    # Apply surface boundary condition, then label-reindex to the original order
    pi = (pi_sfc + cum_integral).sel({vertical_dim: original_order})

    return pi.rename(name)


def reference_time_derivative(profile: xr.DataArray):
    """Differentiate a reference profile per second; return (term, availability).

    Missing time information gives None, never an assumed zero. Three or more
    samples use second-order nonuniform differences, including at endpoints;
    two samples use a secant. Only the small profile's time axis is rechunked.
    """
    if "time" not in profile.coords or profile.sizes.get("time", 0) < 2:
        return None, "unavailable: at least two time samples required"
    coord = profile.time
    values = coord.values
    if np.issubdtype(values.dtype, np.datetime64):
        seconds = (values - values[0]) / np.timedelta64(1, "s")
    elif np.issubdtype(values.dtype, np.number):
        unit = str(coord.attrs.get("units", coord.encoding.get("units", ""))).lower().split(" since ")[0].strip()
        factors = {"s": 1., "sec": 1., "second": 1., "seconds": 1.,
                   "min": 60., "minute": 60., "minutes": 60.,
                   "h": 3600., "hour": 3600., "hours": 3600.,
                   "d": 86400., "day": 86400., "days": 86400.,
                   "ms": .001, "milliseconds": .001}
        if unit not in factors:
            return None, "unavailable: numeric time requires recognized physical units"
        seconds = (values.astype(float) - float(values[0])) * factors[unit]
    else:
        try:
            seconds = np.array([(t - values[0]).total_seconds() for t in values])
        except (AttributeError, TypeError):
            return None, "unavailable: unsupported time coordinate"
    seconds = np.asarray(seconds, dtype=float)
    if not np.all(np.isfinite(seconds)) or not np.all(np.diff(seconds) > 0):
        raise ValueError("Reference tendency requires finite, strictly increasing times")
    edge_order = 2 if len(seconds) >= 3 else 1
    work = profile.assign_coords(time=seconds)
    if profile.chunks is not None:
        work = work.chunk({"time": -1})
    result = work.differentiate("time", edge_order=edge_order).assign_coords(time=coord)
    if profile.chunks is not None:
        result = result.chunk({"time": profile.chunksizes["time"]})
    return result, ("second-order time differences" if edge_order == 2 else "two-sample secant")
