"""Energy spectra of fields tapered along bounded axes (spectra_extension: taper): the taper
leaves a constant unchanged and the axes periodic, removes the end-jump leakage, the Helmholtz
split of the tapered wind is exact, and RKE + DKE from FD2 derivatives of the tapered wind is
the FD2 symbol times HKE mode by mode."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import xarray as xr
from budget.budget import (kinetic_energy_spectra, rotational_kinetic_energy_spectra,
                           divergent_kinetic_energy_spectra, helmholtz_kinetic_energy_spectra)
from budget.numeric_tools import horizontal_divergence, relative_vorticity
from budget.spectral_primitives import isotropize, taper_bounded, horizontal_wavenumbers


def _cut_fields(ny=96, nx=160, n=512, seed=7):
    """u, v band-limited on a periodic n x n grid (no energy at wavelengths below 2.5 grid
    spacings), cut to ny x nx: bounded along both axes, with jumps between the ends."""
    rng = np.random.default_rng(seed)
    k = 2 * np.pi * np.fft.fftfreq(n)
    K = np.hypot(*np.meshgrid(k, k))
    shape = np.where((K > 0) & (K < 2 * np.pi / 2.5), (1 + (K * n / 40) ** 2) ** -1.5, 0.0)
    field = lambda: np.real(np.fft.ifft2(shape * np.fft.fft2(rng.standard_normal((n, n)))))
    coords = {"y": np.arange(ny, dtype=float), "x": np.arange(nx, dtype=float)}
    cut = lambda a: xr.DataArray(a[:ny, :nx] / a.std(), dims=("y", "x"), coords=coords)
    return cut(field()), cut(field())


def test_taper_layout():
    u, _ = _cut_fields()
    t = taper_bounded(u, ["y"])
    assert t.dims == u.dims and t["y"].attrs["periodic"] == 1 and "periodic" not in t["x"].attrs
    c = taper_bounded(xr.full_like(u, 3.0), ["y", "x"])
    np.testing.assert_allclose(c.values, 3.0, rtol=1e-12)
    # ends pulled to the (weighted) mean: no jump left between them
    jump = np.abs(t.isel(y=0) - t.isel(y=-1)).mean()
    assert float(jump) < 0.1 * float(np.abs(u.isel(y=0) - u.isel(y=-1)).mean())
    stacked = xr.concat([u, 2 * u], "time")
    np.testing.assert_allclose(taper_bounded(stacked, ["y"]).isel(time=1).values, 2 * t.values,
                               rtol=1e-10, atol=1e-14)


def test_helmholtz_split_of_the_tapered_wind_is_exact():
    u, v = _cut_fields()
    ut, vt = taper_bounded(u, ["y", "x"]), taper_bounded(v, ["y", "x"])
    hke = kinetic_energy_spectra(ut, vt)
    rke, dke = helmholtz_kinetic_energy_spectra(ut, vt, 1.0, 1.0)
    dc = np.zeros(hke.shape, bool)
    dc[u.sizes["y"] // 2, 0] = True
    np.testing.assert_allclose(np.where(dc, 0, rke + dke), np.where(dc, 0, hke),
                               rtol=1e-10, atol=1e-13 * float(hke.max()))


def test_taper_proxies_follow_the_fd2_symbol_mode_by_mode():
    u, v = _cut_fields()
    ut, vt = taper_bounded(u, ["y", "x"]), taper_bounded(v, ["y", "x"])
    hke = kinetic_energy_spectra(ut, vt)
    rd = (rotational_kinetic_energy_spectra(relative_vorticity(ut, vt), 1.0, 1.0)
          + divergent_kinetic_energy_spectra(horizontal_divergence(ut, vt), 1.0, 1.0))
    kx, ky = horizontal_wavenumbers(u.sizes["x"], u.sizes["y"], 1.0, 1.0)
    KX, KY = np.meshgrid(kx, ky)
    k2 = KX ** 2 + KY ** 2
    symbol = np.where(k2 > 0, (np.sin(KX) ** 2 + np.sin(KY) ** 2) / np.where(k2 > 0, k2, 1), 0)
    np.testing.assert_allclose(rd.values, symbol * hke.values, atol=1e-12 * float(hke.max()))


def test_taper_removes_the_leakage_tail():
    # as they are, the end jumps fill the high wavenumbers; tapered, they do not
    u, v = _cut_fields()
    iso = lambda a, b: isotropize(kinetic_energy_spectra(a, b), 1.0, 1.0)
    raw = iso(u, v)
    tap = iso(taper_bounded(u, ["y", "x"]), taper_bounded(v, ["y", "x"]))
    tail = 2 * np.pi / raw.wavenumber < 2.3
    assert float(tap.where(tail).sum()) < 0.01 * float(raw.where(tail).sum())


if __name__ == "__main__":
    test_taper_layout()
    test_helmholtz_split_of_the_tapered_wind_is_exact()
    test_taper_proxies_follow_the_fd2_symbol_mode_by_mode()
    test_taper_removes_the_leakage_tail()
    print("taper: layout, exact split, FD2 symbol and leakage tail pass")
