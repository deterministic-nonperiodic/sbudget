"""Energy fluxes through the side faces of a bounded Cartesian domain, by tangential wavenumber.

On a bounded horizontal axis the first and last samples are the faces. For a quantity X carried
by the horizontal wind, the flux of X²/2 through a face normal to x is resolved along y by the
one-dimensional co-spectrum of X and u X on that face,

    F(k_y) = s / L_x · ½ (X, u X)_{k_y},    s = +1 on the lower face, -1 on the upper face,

so that positive values are imports. The co-spectrum is the plain discrete Fourier transform
along the face, without taper or detrending, normalized so that its sum over all tangential
wavenumbers (k = 0 counted once, ±k folded into k > 0) is the equal-weight mean of X u X over the
face samples, as in every domain mean of the spectral budget. L_x = N_x δx is the period of the
x axis, the length the domain means of the budget refer to. The face flux is then in W kg⁻¹,
comparable with the lateral flux divergence lf_* summed over all wavenumbers.

On a bounded tangent the distribution over k depends on the Fourier window (the jump between the
two ends of the face leaks to all k); the sum does not. At an impermeable face (u = 0) every mode
vanishes.
"""

import numpy as np
import xarray as xr

from .cf_coords import get_spatial_dims, is_geographic_grid
from .constants import cp
from .numeric_tools import is_periodic, uniform_spacing

_UNITS = "watt / kilogram"
_ENERGIES = {"hke": "horizontal kinetic energy", "vke": "vertical kinetic energy",
             "ape": "available potential energy", "pres": "pressure work"}


def check_face_grid(field: xr.DataArray) -> None:
    """Raise unless the horizontal grid is Cartesian with uniform spacing."""
    y_dim, x_dim = get_spatial_dims(field)
    if is_geographic_grid(field[x_dim], field[y_dim]):
        raise ValueError("face spectra require a Cartesian grid (x, y in metres)")
    for dim in (x_dim, y_dim):
        if uniform_spacing(field[dim]) is None:
            raise ValueError(f"face spectra require a uniform horizontal axis: {dim}")


def face_cospectrum(a: xr.DataArray, b: xr.DataArray, dim: str, k_dim: str) -> xr.DataArray:
    """One-sided co-spectrum of a and b along dim; sums over k_dim to the mean of a b along dim."""
    n = a.sizes[dim]

    def _cross(x, y):
        fx = np.fft.rfft(x, axis=-1, norm="forward")
        fy = np.fft.rfft(y, axis=-1, norm="forward")
        c = (fx.conj() * fy).real
        c[..., 1:(n + 1) // 2] *= 2.0          # ±k; k = 0 and the Nyquist mode of even n once
        return c

    return xr.apply_ufunc(
        _cross, a, b,
        input_core_dims=[[dim], [dim]],
        output_core_dims=[[k_dim]],
        dask="parallelized",
        dask_gufunc_kwargs={"allow_rechunk": True, "output_sizes": {k_dim: n // 2 + 1}},
        output_dtypes=[np.result_type(a.dtype, b.dtype, np.float32)],
    )


def _accumulate(spectrum: xr.DataArray, k_dim: str) -> xr.DataArray:
    """Sum from the largest tangential wavenumber down; the value at k = 0 is the face flux."""
    reverse = {k_dim: slice(None, None, -1)}
    return spectrum.isel(reverse).cumsum(k_dim).isel(reverse)


def face_flux_spectra(u: xr.DataArray, v: xr.DataArray, w: xr.DataArray,
                      theta_prime: xr.DataArray | None = None, gamma=None,
                      exner: xr.DataArray | None = None, theta_mean=None,
                      cumulative: bool = False) -> xr.Dataset:
    """Spectra of the HKE, VKE, APE and pressure-work fluxes through the faces of bounded axes.

    Returns lf_face_<energy>_x (face_x, ky_face) for the faces normal to x and
    lf_face_<energy>_y (face_y, kx_face) for those normal to y, positive for imports; periodic
    axes have no faces. APE needs theta_prime and gamma, the pressure work exner (the Exner
    perturbation) and theta_mean. With cumulative, each spectrum is summed from the largest
    tangential wavenumber down, so that its value at k = 0 is the face flux.
    """
    check_face_grid(u)
    y_dim, x_dim = get_spatial_dims(u)
    out = {}
    for normal, tangent, direction, k_name, velocity in (
            (x_dim, y_dim, "x", "ky_face", u), (y_dim, x_dim, "y", "kx_face", v)):
        if is_periodic(u[normal]):
            continue
        spacing = uniform_spacing(u[normal])
        length = u.sizes[normal] * spacing
        tangent_spacing = uniform_spacing(u[tangent])
        n_tangent = u.sizes[tangent]

        pairs = {"hke": ((u, velocity * u, 0.5), (v, velocity * v, 0.5)),
                 "vke": ((w, velocity * w, 0.5),)}
        if theta_prime is not None:
            pairs["ape"] = ((theta_prime, velocity * theta_prime, 0.5 * gamma),)
        if exner is not None:
            pairs["pres"] = ((exner, velocity, cp * theta_mean),)

        face = xr.IndexVariable(f"face_{direction}", [0, 1], attrs={
            "long_name": f"face normal to {direction}",
            "flag_values": [0, 1], "flag_meanings": "lower upper",
            "comment": f"lower: first sample along {normal}; upper: last sample"})
        k = 2.0 * np.pi * np.arange(n_tangent // 2 + 1) / (n_tangent * tangent_spacing)

        for energy, terms in pairs.items():
            sides = []
            for index, sign in ((0, 1.0), (-1, -1.0)):
                spectrum = 0
                for state, transported, factor in terms:
                    a = state.isel({normal: index}, drop=True)
                    b = transported.isel({normal: index}, drop=True)
                    spectrum = spectrum + factor * face_cospectrum(a, b, tangent, k_name)
                sides.append(sign / length * spectrum)
            spectrum = (xr.concat(sides, face).assign_coords({k_name: k})
                        .transpose(..., face.dims[0], k_name))
            if cumulative:
                spectrum = _accumulate(spectrum, k_name)
            name = f"lf_face_{energy}_{direction}"
            spectrum.attrs = {
                "standard_name": f"face_{energy}_flux_spectrum_{direction}",
                "long_name": (f"Flux of {_ENERGIES[energy]} into the domain through the faces "
                              f"normal to {direction}, by wavenumber along the face, per unit "
                              f"area (positive: import)"
                              + ("; cumulative from the largest wavenumber, the value at k = 0 "
                                 "is the face flux" if cumulative else "")),
                "units": _UNITS}
            out[name] = spectrum.rename(name)

    faces = xr.Dataset(out)
    for direction, k_name in (("x", "ky_face"), ("y", "kx_face")):
        if k_name in faces.coords:
            faces[k_name].attrs.update({"long_name": f"wavenumber along the faces normal to "
                                                     f"{direction}", "units": "rad / m"})
    return faces
