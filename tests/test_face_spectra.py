"""Spectra of the energy fluxes through the faces of bounded axes (face_spectra, lf_face_*).

Two balances are checked separately:
  * on each face, the spectrum summed over all tangential wavenumbers is the directly evaluated
    face flux, to round-off, and every mode vanishes at an impermeable face;
  * the net face flux and the production lateral flux lf_* summed over all wavenumbers (k = 0
    once) converge to each other under refinement. The rate is measured, not assumed.

Run with pytest, or directly (prints the refinement table quoted in docs/lateral_fluxes.md):
    python tests/test_face_spectra.py
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from budget.budget import (compute_budget, lateral_hke_flux, lateral_vke_flux,  # noqa: E402
                           lateral_ape_flux, lateral_pressure_flux)
from budget.constants import cp  # noqa: E402
from budget.face_spectra import face_flux_spectra  # noqa: E402
from budget.numeric_tools import mark_horizontal_derivative, mark_periodic  # noqa: E402

L = 500e3
Z = np.array([0.0, 1.0, 2.0])
THETA_MEAN = xr.DataArray(np.full(3, 300.0), dims="z", coords={"z": Z})
GAMMA = xr.DataArray(np.full(3, 0.01), dims="z", coords={"z": Z})
ENERGIES = ("hke", "vke", "ape", "pres")


def _fields(n, scheme="compact6", periodic=()):
    """Smooth fields on a square domain of side L, not periodic along the bounded axes."""
    x = np.arange(n) * L / n if "x" in periodic else np.linspace(0, L, n)
    y = np.arange(n) * L / n if "y" in periodic else np.linspace(0, L, n)
    X, Y = np.meshgrid(x / L, y / L)
    tp = 2 * np.pi

    def f(a):
        return xr.DataArray(np.broadcast_to(a, (Z.size, n, n)).copy(), dims=("z", "y", "x"),
                            coords={"z": Z, "y": y, "x": x})

    ds = xr.Dataset({
        "u": f(10 + 5 * np.sin(tp * (0.6 * X + 0.3 * Y) + 0.4) + 2 * np.cos(tp * 3 * X) * np.sin(tp * Y)),
        "v": f(3 * np.cos(tp * (0.4 * X - 0.7 * Y)) + np.sin(tp * 2.5 * Y)),
        "w": f(0.5 * np.sin(tp * (1.3 * X + 0.9 * Y))),
        "t": f(2 * np.cos(tp * (0.8 * X + 1.1 * Y) + 1) + 0.5 * X),
        "p": f(1e-3 * np.sin(tp * (0.5 * X + 0.2 * Y)) + 3e-4 * Y)})
    ds.x.attrs["units"] = ds.y.attrs["units"] = "m"
    return mark_horizontal_derivative(mark_periodic(ds, list(periodic)), scheme)


def _faces(ds, cumulative=False):
    return face_flux_spectra(ds.u, ds.v, ds.w, ds.t, GAMMA, ds.p, THETA_MEAN,
                             cumulative=cumulative)


def _direct_face_flux(ds, energy, direction):
    """Inward flux through the lower and upper faces, equal-weight mean of the face samples,
    divided by the period N δ of the normal axis."""
    normal, velocity = ("x", ds.u) if direction == "x" else ("y", ds.v)
    density = {"hke": 0.5 * (ds.u ** 2 + ds.v ** 2), "vke": 0.5 * ds.w ** 2,
               "ape": 0.5 * GAMMA * ds.t ** 2, "pres": cp * THETA_MEAN * ds.p}[energy]
    flux = velocity * density
    tangent = "y" if normal == "x" else "x"
    length = ds.sizes[normal] * float(ds[normal][1] - ds[normal][0])
    lower = flux.isel({normal: 0}).mean(tangent) / length
    upper = -flux.isel({normal: -1}).mean(tangent) / length
    return xr.concat([lower, upper], f"face_{direction}").assign_coords({f"face_{direction}": [0, 1]})


def test_face_spectra_sum_to_the_direct_face_flux():
    for periodic in ((), ("y",)):
        ds = _fields(48, periodic=periodic)
        faces, cumulative = _faces(ds), _faces(ds, cumulative=True)
        directions = [d for d in "xy" if d not in periodic]
        for energy in ENERGIES:
            for d in directions:
                name, k = f"lf_face_{energy}_{d}", ("ky_face" if d == "x" else "kx_face")
                direct = _direct_face_flux(ds, energy, d)
                scale = float(abs(direct).max())
                err = float(abs(faces[name].sum(k) - direct).max()) / scale
                err_cum = float(abs(cumulative[name].isel({k: 0}) - direct).max()) / scale
                assert err < 1e-13 and err_cum < 1e-13, (periodic, name, err, err_cum)
                assert faces[name].dims == ("z", f"face_{d}", k)
                assert faces[name].attrs["units"] == "watt / kilogram"
            assert f"lf_face_{energy}_y" not in faces or "y" not in periodic
    assert not _faces(_fields(16, periodic=("x", "y"))).data_vars


def test_every_mode_vanishes_at_an_impermeable_face():
    ds = _fields(40)
    ds["u"] = ds.u.where((ds.x > 0) & (ds.x < L), 0.0)      # zero on both x faces
    ds["v"] = ds.v.where((ds.y > 0) & (ds.y < L), 0.0)      # zero on both y faces
    faces = _faces(ds)
    for name in faces.data_vars:
        np.testing.assert_array_equal(faces[name], 0.0, err_msg=name)


def face_refinement(n, scheme, periodic=()):
    """Relative difference between the net face flux and lf_* summed over all wavenumbers,
    per energy, with the faces at the end samples and, for HKE, extrapolated half a grid
    spacing outward (the edges of the N cells centred on the samples)."""
    ds = _fields(n, scheme, periodic).isel(z=[0])
    lateral = {"hke": lateral_hke_flux(ds.u, ds.v), "vke": lateral_vke_flux(ds.u, ds.v, ds.w),
               "ape": lateral_ape_flux(ds.u, ds.v, ds.t, GAMMA),
               "pres": lateral_pressure_flux(ds.u, ds.v, THETA_MEAN, ds.p)}
    faces = _faces(ds)
    out = {}
    for energy, lf in lateral.items():
        total = float(lf.sum(("ky", "kx")).squeeze())
        face = sum(float(faces[name].sum().squeeze()) for name in faces.data_vars
                   if name.startswith(f"lf_face_{energy}_"))
        out[energy] = abs(face - total) / abs(total)

    flux = 0.5 * (ds.u ** 2 + ds.v ** 2)
    total = float(lateral["hke"].sum(("ky", "kx")).squeeze())
    shifted = 0.0
    for normal, velocity in (("x", ds.u), ("y", ds.v)):
        if normal in periodic:
            continue
        f = (velocity * flux).squeeze("z")
        tangent = "y" if normal == "x" else "x"
        lower = 1.5 * f.isel({normal: 0}) - 0.5 * f.isel({normal: 1})
        upper = 1.5 * f.isel({normal: -1}) - 0.5 * f.isel({normal: -2})
        length = ds.sizes[normal] * float(ds[normal][1] - ds[normal][0])
        shifted += float((lower - upper).mean(tangent)) / length
    out["hke_half_cell"] = abs(shifted - total) / abs(total)
    return out


@pytest.mark.parametrize("scheme", ["fd2", "compact6"])
def test_face_flux_and_lateral_total_converge(scheme):
    coarse, fine = face_refinement(81, scheme), face_refinement(161, scheme)
    rate = {key: np.log2(coarse[key] / fine[key]) for key in coarse}
    for energy in ENERGIES:
        assert fine[energy] < 1.2e-2, (scheme, energy, fine[energy])
    for key in ("hke", "pres"):
        assert 0.85 < rate[key] < 1.3, (scheme, key, rate[key])
    assert 1.8 < rate["hke_half_cell"] < 2.3, (scheme, rate["hke_half_cell"])


def _budget_dataset(n=24, nz=9):
    x = np.linspace(0, 240e3, n)
    z = np.linspace(0, 16e3, nz)
    zz, yy, xx = np.meshgrid(z, x, x, indexing="ij")
    da = lambda a: xr.DataArray(a, dims=("z", "y", "x"), coords={"z": z, "y": x, "x": x})
    pres = 1e5 * np.exp(-zz / 7000.0) * (1 + 1e-3 * np.cos(2 * np.pi * yy / 3e5))
    ds = xr.Dataset({"u": da(15 + 3 * np.sin(2 * np.pi * (xx + 0.5 * yy) / 2e5 + zz / 4e3)),
                     "v": da(2 * np.cos(2 * np.pi * (xx - yy) / 1.5e5)),
                     "w": da(0.2 * np.sin(2 * np.pi * (xx + yy) / 1e5 + zz / 3e3)),
                     "theta": da(290 + 0.004 * zz + np.sin(2 * np.pi * xx / 2.4e5)),
                     "pressure": da(pres), "density": da(pres / (287.0 * 250.0))})
    ds.x.attrs["units"] = ds.y.attrs["units"] = "m"
    return ds, x[1] - x[0]


def _cfg(dx, **options):
    base = dict(dx=dx, dy=dx, cumulative=True, transfer_form="conservative", periodic_axes=[],
                rechunk_spatial=False, horizontal_derivative="compact6")
    return SimpleNamespace(compute=SimpleNamespace(**{**base, **options}))


def test_compute_budget_face_spectra_opt_in():
    ds, dx = _budget_dataset()
    base = compute_budget(ds, _cfg(dx)).compute()
    out = compute_budget(ds, _cfg(dx, face_spectra=True)).compute()
    per_mode = compute_budget(ds, _cfg(dx, face_spectra=True, cumulative=False)).compute()
    assert not any(name.startswith("lf_face_") for name in base.data_vars)
    assert base.attrs["face_spectra"] == 0 and out.attrs["face_spectra"] == 1
    xr.testing.assert_identical(out[list(base.data_vars)].drop_attrs(),
                                base.drop_attrs())
    for energy in ENERGIES:
        for d, k in (("x", "ky_face"), ("y", "kx_face")):
            name = f"lf_face_{energy}_{d}"
            assert out[name].dims == ("z", f"face_{d}", k)
            np.testing.assert_allclose(out[name].isel({k: 0}), per_mode[name].sum(k), rtol=1e-12)
    np.testing.assert_array_equal(out.face_x, [0, 1])
    assert out.face_x.attrs["flag_meanings"] == "lower upper"


def test_face_spectra_reject_lonlat_grids():
    ds, dx = _budget_dataset(n=12)
    ds = ds.rename(x="lon", y="lat").assign_coords(lon=np.linspace(10, 12, 12),
                                                   lat=np.linspace(50, 52, 12))
    ds.lon.attrs["units"], ds.lat.attrs["units"] = "degrees_east", "degrees_north"
    with pytest.raises(ValueError, match="Cartesian"):
        compute_budget(ds, _cfg(dx, face_spectra=True))


if __name__ == "__main__":
    print("|face flux - sum_k lf| / |sum_k lf|; hke_half_cell: faces half a spacing outward")
    for periodic in ((), ("y",)):
        for scheme in ("fd2", "compact6"):
            print(f"{scheme}, periodic axes: {','.join(periodic) or 'none'}")
            for n in (41, 81, 161, 321):
                r = face_refinement(n, scheme, periodic)
                print(f"  n = {n:3d}  " + "  ".join(f"{k} {v:.1e}" for k, v in r.items()))
