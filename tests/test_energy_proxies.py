"""Exact-mode normalization, DC convention, odd lengths and chunk consistency."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np,xarray as xr
from budget.budget import divergent_kinetic_energy_spectra,rotational_kinetic_energy_spectra
from budget import spectral_primitives as sp
def test_energy_proxies():
    saved = sp.SPECTRAL_CFG['taper']['enabled'], sp.SPECTRAL_CFG['detrend']['type']
    try:
        sp.SPECTRAL_CFG['taper']['enabled']=False;sp.SPECTRAL_CFG['detrend']['type']=None
        for n in [60,61]:
         x=np.arange(n,dtype=float); y=np.arange(16,dtype=float);k=2*np.pi*12/n
         derivative=xr.DataArray(np.broadcast_to(k*np.cos(k*x),(16,n)),dims=['y','x'],coords={'y':y,'x':x})
         for func in [divergent_kinetic_energy_spectra,rotational_kinetic_energy_spectra]:
          out=func(derivative,1.,1.);np.testing.assert_allclose(float(out.sum()),.25,rtol=1e-12)
          out=func(derivative+3,1.,1.);np.testing.assert_allclose(float(out.sum()),.25,rtol=1e-12)
          assert float(out.isel(kx=0,ky=8))==0.
          chunked=func(derivative.chunk({'y':4,'x':10}),1.,1.).compute()
          np.testing.assert_allclose(chunked,func(derivative,1.,1.),atol=1e-14)
        print('Both energy proxy routines pass exact single-mode normalization on even/odd grids, nonzero-mean DC exclusion, and Dask consistency.')
        # Why simply substituting the FD symbol does not fully solve the split.
        u=(-1.)**np.arange(60)
        assert np.all((np.roll(u,-1)-np.roll(u,1))/2==0)
        assert .5*np.mean(u*u)==.5
        print('Nyquist checkerboard: positive kinetic energy, identically zero centered-FD derivative.')
    finally:
        sp.SPECTRAL_CFG['taper']['enabled'], sp.SPECTRAL_CFG['detrend']['type'] = saved


if __name__ == '__main__':
    test_energy_proxies()
