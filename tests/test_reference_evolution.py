"""Reference evolution: physical time units, spectral identity, and pipeline output."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import xarray as xr
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from budget.thermodynamics import reference_time_derivative
from budget.budget import ape_reference_tendency, compute_budget
from budget import spectral_primitives as sp


class ReferenceEvolution(unittest.TestCase):
    def test_time_coordinates_and_chunks(self):
        seconds = np.array([0., 10., 30., 60.])
        coords = [xr.DataArray(seconds, dims="time", attrs={"units": "seconds"}),
                  xr.DataArray(seconds / 3600, dims="time", attrs={"units": "hours since 2000-01-01"}),
                  xr.DataArray(np.datetime64("2000-01-01") + seconds.astype("timedelta64[s]"), dims="time")]
        try:
            import cftime
            coords.append(xr.DataArray(cftime.num2date(seconds, "seconds since 2000-01-01", calendar="360_day"), dims="time"))
        except ImportError:
            pass
        for t in coords:
            a = xr.DataArray(seconds**2, dims="time", coords={"time": t}).chunk(time=1)
            out, status = reference_time_derivative(a)
            np.testing.assert_allclose(out.compute(), 2 * seconds, atol=1e-12)
            self.assertEqual(out.chunksizes["time"], (1, 1, 1, 1))
            xr.testing.assert_identical(out.time, a.time)
            self.assertIn("second-order", status)
        out, status = reference_time_derivative(a.isel(time=slice(0, 2)))
        np.testing.assert_allclose(out, [10, 10])
        self.assertIn("secant", status)
        for a in [xr.DataArray(1.), xr.DataArray([1.], dims="time"), xr.DataArray([1., 2.], dims="time", coords={"time": [0, 1]})]:
            self.assertIsNone(reference_time_derivative(a)[0])
        for t in [[0., 0., 1.], [0., 2., 1.], [0., np.nan, 2.]]:
            a = xr.DataArray(t, dims="time", coords={"time": t})
            a.time.attrs["units"] = "s"
            with self.assertRaises(ValueError):
                reference_time_derivative(a)

    def test_spectral_chain_rule_and_mean_term(self):
        old = sp.SPECTRAL_CFG["taper"]["enabled"], sp.SPECTRAL_CFG["detrend"]["type"]
        sp.SPECTRAL_CFG["taper"]["enabled"] = False
        sp.SPECTRAL_CFG["detrend"]["type"] = None
        try:
            x = np.arange(16.)
            field = xr.DataArray(np.broadcast_to(np.sin(2*np.pi*x/16), (16, 16)), dims=("y", "x"), coords={"x": x, "y": x})
            one = xr.DataArray(1.)
            result = ape_reference_tendency(field, 2*one, 3*one, 4*one)
            np.testing.assert_allclose(result.sum(), .75, atol=1e-12)
            # A uniform theta' isolates the otherwise vanishing moving-mean term.
            result = ape_reference_tendency(xr.ones_like(field), 2*one, 0*one, 4*one)
            np.testing.assert_allclose(result.sum(), -8., atol=1e-12)
        finally:
            sp.SPECTRAL_CFG["taper"]["enabled"], sp.SPECTRAL_CFG["detrend"]["type"] = old

    def test_pipeline_evolving_norm(self):
        x = np.arange(16.) * 1000
        z = np.arange(5.) * 1000
        time = xr.DataArray([0., 10., 30.], dims="time", attrs={"units": "seconds"})
        template = xr.DataArray(np.ones((3, 5, 16, 16)), dims=("time", "z", "y", "x"), coords={"time": time, "z": z, "y": x, "x": x})
        theta = 300 * np.exp(template.z * 1e-4) / np.sqrt(1 + .001 * template.time) + .5 * np.sin(2*np.pi*template.x/16000)
        ds = xr.Dataset({"u": 0*template, "v": 0*template, "w": 0*template,
                         "theta": theta * template, "pressure": 1e5*np.exp(-template.z/7000)*template,
                         "density": template})
        cfg = SimpleNamespace(compute=SimpleNamespace(dx=1000., dy=1000., cumulative=False,
                              transfer_form="conservative", periodic_axes=["x", "y"], rechunk_spatial=False))
        out = compute_budget(ds, cfg).compute()
        expected, _ = reference_time_derivative(out.ape)
        np.testing.assert_allclose(out.ref_ape, expected, rtol=1e-8, atol=1e-12)
        self.assertGreater(float(abs(out.ref_ape).max()), 1e-6)
        self.assertEqual(out.ref_ape.attrs["units"], "watt / kilogram")
        cfg.compute.cumulative = True
        cum = compute_budget(ds, cfg).compute()
        expected = out.ref_ape.isel(wavenumber=slice(None,None,-1)).cumsum("wavenumber").isel(wavenumber=slice(None,None,-1))
        np.testing.assert_allclose(cum.ref_ape, expected, atol=1e-12)
        single = compute_budget(ds.isel(time=[0]), cfg).compute()
        self.assertNotIn("ref_ape", single)
        self.assertIn("unavailable", single.attrs["ape_reference_tendency"])


if __name__ == "__main__":
    unittest.main()
