"""Exact Helmholtz split of HKE on a doubly periodic grid (helmholtz_kinetic_energy_spectra)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import xarray as xr

from budget import spectral_primitives as sp
from budget.budget import helmholtz_kinetic_energy_spectra, kinetic_energy_spectra


def _periodic_flow(ny, nx, seed=0):
    """Random streamfunction and velocity potential on a periodic grid, winds by spectral
    derivatives (so that the rotational and divergent parts are known exactly)."""
    rng = np.random.default_rng(seed)
    dx, dy = 1.0, 1.3
    kx = 2 * np.pi * np.fft.fftfreq(nx, dx)[None, :]
    ky = 2 * np.pi * np.fft.fftfreq(ny, dy)[:, None]
    k2 = kx ** 2 + ky ** 2
    amp = np.where(k2 > 0, (1 + k2) ** -2.0, 0.0)
    psi_h, chi_h = (amp * np.fft.fft2(rng.standard_normal((ny, nx))) for _ in range(2))
    # drop Nyquist rows/columns: there a spectral derivative of a real field is not real
    if nx % 2 == 0:
        psi_h[:, nx // 2] = chi_h[:, nx // 2] = 0
    if ny % 2 == 0:
        psi_h[ny // 2, :] = chi_h[ny // 2, :] = 0
    d = lambda f_h, k: np.real(np.fft.ifft2(1j * k * f_h))
    ur, vr = -d(psi_h, ky), d(psi_h, kx)
    ud, vd = d(chi_h, kx), d(chi_h, ky)
    coords = {"y": np.arange(ny) * dy, "x": np.arange(nx) * dx}
    da = lambda a: xr.DataArray(a, dims=("y", "x"), coords=coords)
    out = [da(a) for a in (ur, vr, ud, vd)]
    for a in out:
        for c in ("x", "y"):
            a[c].attrs["periodic"] = 1
    return out, dx, dy


def _with_plain_fft(test):
    def run():
        saved = sp.SPECTRAL_CFG["taper"]["enabled"], sp.SPECTRAL_CFG["detrend"]["type"]
        try:
            sp.SPECTRAL_CFG["taper"]["enabled"] = False
            sp.SPECTRAL_CFG["detrend"]["type"] = None
            test()
        finally:
            sp.SPECTRAL_CFG["taper"]["enabled"], sp.SPECTRAL_CFG["detrend"]["type"] = saved
    run.__name__ = test.__name__
    return run


@_with_plain_fft
def test_split_adds_up_to_hke_in_every_mode():
    for ny, nx in ((48, 64), (47, 61)):
        (ur, vr, ud, vd), dx, dy = _periodic_flow(ny, nx)
        u, v = ur + ud, vr + vd
        rke, dke = helmholtz_kinetic_energy_spectra(u, v, dx, dy)
        hke = kinetic_energy_spectra(u, v)
        assert rke.dims == hke.dims == dke.dims
        dc = np.zeros(hke.shape, bool)
        dc[ny // 2, 0] = True                              # ky is shifted, kx the rFFT half-plane
        np.testing.assert_allclose(np.where(dc, 0, rke + dke), np.where(dc, 0, hke), rtol=1e-10,
                                   atol=1e-14 * float(hke.max()))
        assert float(rke.values[dc][0]) == 0 and float(dke.values[dc][0]) == 0


@_with_plain_fft
def test_split_recovers_the_rotational_and_divergent_parts():
    (ur, vr, ud, vd), dx, dy = _periodic_flow(40, 56, seed=3)
    rke, dke = helmholtz_kinetic_energy_spectra(ur + ud, vr + vd, dx, dy)
    tol = 1e-10 * float(kinetic_energy_spectra(ur + ud, vr + vd).max())
    np.testing.assert_allclose(rke, kinetic_energy_spectra(ur, vr), atol=tol)
    np.testing.assert_allclose(dke, kinetic_energy_spectra(ud, vd), atol=tol)


@_with_plain_fft
def test_split_is_chunk_invariant():
    (ur, vr, ud, vd), dx, dy = _periodic_flow(32, 48, seed=5)
    u, v = ur + ud, vr + vd
    ref = helmholtz_kinetic_energy_spectra(u, v, dx, dy)
    got = helmholtz_kinetic_energy_spectra(u.chunk({"y": 8}), v.chunk({"y": 8}), dx, dy)
    for a, b in zip(ref, got):
        np.testing.assert_allclose(b.compute(), a, rtol=1e-12, atol=1e-18)


if __name__ == "__main__":
    test_split_adds_up_to_hke_in_every_mode()
    test_split_recovers_the_rotational_and_divergent_parts()
    test_split_is_chunk_invariant()
    print("ok")
