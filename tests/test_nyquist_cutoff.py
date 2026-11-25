"""Radial cutoff geometry, boundary retention and signed shell sums."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import xarray as xr
from budget import spectral_primitives as sp


def test_nyquist_circle():
    rng = np.random.default_rng(10)
    for nx, ny in [(64,64),(63,64),(64,63),(63,63),(103,121),(205,121),(601,121),(601,601)]:
        for dx, dy in [(1.,1.),(600.,1000.),(1000.,600.)]:
            kx = 2*np.pi*np.fft.rfftfreq(nx,dx)
            ky = 2*np.pi*np.fft.fftshift(np.fft.fftfreq(ny,dy))
            radius = np.hypot(ky[:,None],kx[None,:])
            cutoff = np.pi/max(dx,dy)
            inside = radius <= cutoff*(1+8*np.finfo(float).eps)
            for include_dc in [False,True]:
                expected = inside.copy()
                expected[ny//2,0] = include_dc
                _, bins = sp._prep_bins(nx//2+1,ny,dx,dy,True,include_dc,nx)
                np.testing.assert_array_equal(bins>=0,expected)
                all_expected = np.ones_like(expected)
                all_expected[ny//2,0] = include_dc
                _, all_bins = sp._prep_bins(nx//2+1,ny,dx,dy,False,include_dc,nx)
                np.testing.assert_array_equal(all_bins>=0,all_expected)
                # Signed co-spectrum: verify both shell sums and reverse accumulation.
                values = rng.normal(size=radius.shape)
                spec = xr.DataArray(values,dims=['ky','kx'],coords={'nx_grid':nx})
                iso = sp.isotropize(spec,dx,dy,include_dc=include_dc)
                np.testing.assert_allclose(iso.sum(),values[expected].sum(),atol=1e-10)
                cumulative = sp.isotropize(spec,dx,dy,include_dc=include_dc,cumulative=True)
                np.testing.assert_allclose(cumulative.isel(wavenumber=0),iso.sum(),atol=1e-10)
    # Even-grid boundary points must survive, including oblique Pythagorean modes.
    _, bins = sp._prep_bins(51,100,1.,1.,True,False,100)
    for mx,my in [(50,0),(0,-50),(30,40),(40,-30)]:
        assert bins[my+50,mx]>=0
    assert bins[51,50]==-1  # just beyond the axial Nyquist point


if __name__ == '__main__':
    test_nyquist_circle()
    print('Nyquist circle, all-modes option, DC, boundary points and cumulative sums passed.')
