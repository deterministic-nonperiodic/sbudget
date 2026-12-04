# sbudget

Spectral energy budgets and inter-scale energy transfers of a dry, fully compressible,
non-hydrostatic atmosphere on regional domains. sbudget reads model output on regular
lon–lat or Cartesian horizontal grids with a geometric-height vertical coordinate and computes,
with xarray and Dask:

* **`spectral_budget`**: the budgets of horizontal kinetic energy (HKE), vertical kinetic energy
  (VKE) and available potential energy (APE) as functions of the horizontal wavenumber: transfer
  between scales, conversion between energies, vertical and lateral transport, and the remaining
  small terms (Peng et al. 2015; Wang et al. 2018).
* **`scale_transfer`**: the local energy transfer across a filter scale $\ell$ in physical space
  (Duchon and Robert 2000), and optionally a generalized transfer for divergent flow with vertical
  motion whose domain mean matches the spectral transfer.

## Install

```bash
pip install git+https://github.com/deterministic-nonperiodic/sbudget.git
```

or, in a clean environment (recommended):

```bash
git clone https://github.com/deterministic-nonperiodic/sbudget.git
cd sbudget
conda env create -f environment.yml
conda activate budget
pip install -e .
```

## Quick start

Every run is set up by a YAML file; command-line options override it. `examples/config.yaml`
(lon–lat grid) and `examples/config_cartesian.yaml` (Cartesian grid) are templates whose paths
are placeholders.

```bash
sbudget compute --help

# spectral budget
sbudget compute examples/config.yaml
sbudget compute examples/config.yaml --output-path ./out/budget.nc --store netcdf --overwrite

# inter-scale transfer at filter scales in metres, on selected levels
sbudget compute examples/config.yaml --mode scale_transfer --scales 20e3,35e3 --levels 60e3

# plot the spectral budget in density-weighted layers (needs matplotlib)
python examples/plot_budget.py ./out/budget.nc --layers 20e3,50e3 50e3,80e3 -o budget.png
```

`--levels` applies to `scale_transfer` only: the spectral budget needs the full column for its
vertical derivatives.

## Spectral budget: reading the output

Every term is per unit mass (W kg⁻¹), with dimensions (`time`, `z`, `wavenumber`); `wavenumber` is
in rad m⁻¹. By default each term is **cumulative**, summed from the smallest resolved scale: its
value at $k$ is the net gain of all scales smaller than $2\pi/k$ by that term. For a transfer,
$\Pi(k) > 0$ is a net transfer from larger to smaller scales (downscale). Where a cumulative curve
decreases with $k$, the term is a source at those scales. Energy spectra (`hke`, `rke`, `dke`,
`vke`, `ape`) are not cumulative.

| Budget | Between scales | Conversion | Vertical transport | Lateral transport | Small terms |
|---|---|---|---|---|---|
| HKE | `pi_nke`, `pi_lke` (Coriolis) | `cad` (APE → HKE) | `vfd_dke + j_hke`, `vfd_pres + j_pres` | `lf_hke`, `lf_pres` | `div_hke`, `div_pres`, `np_hke` |
| VKE | `pi_vke` | `caz` (APE → VKE) | `vfd_vke + j_vke` | `lf_vke` | `div_vke`, `np_vke` |
| APE | `pi_ape` | `-(cad + caz)` | `vfd_ape + j_ape` | `lf_ape` | `div_ape`, `ref_ape` |

* **Transfers** (`pi_*`) redistribute energy among scales; including the exchange with the
  domain-mean flow (`mf_*`, at $k = 0$) they sum to zero.
* **Conversions** exchange energy between the budgets at the same scale.
* **Vertical transport** moves energy between levels; the pressure flux is the energy flux of
  gravity waves. Plot each flux divergence together with its reference-profile term (`vfd_* + j_*`).
* **Lateral transport** is the import through the side boundaries of a bounded domain (zero on
  periodic axes); `lf0_*` holds its $k = 0$ part. With `--face-spectra`, `lf_face_*_x`
  (`face_x`, `ky_face`) and `lf_face_*_y` (`face_y`, `kx_face`) resolve the flux through each
  face (first and last sample of a bounded axis) by wavenumber along the face, positive for
  imports; summed over the face wavenumbers they are the sampled face fluxes.
* **Small terms** (compressibility, pressure work by $\theta'$, the APE reference) close the
  budget exactly.
* Diabatic and dissipative terms are not computed: with the tendency from consecutive outputs,
  they are the residual.

To compare levels, average over `time` and integrate over a layer with the reference density
(`rho_mean`), $\int\bar\rho X\,dz$ in W m⁻²; the vertical terms then become the fluxes through the
top and bottom of the layer. `examples/plot_budget.py` does this, adds the $k = 0$ points and
prints the checks below:

```bash
# density from another file; averaged over all dims except z
python examples/plot_budget.py budget.nc --layers 20e3,50e3 \
    --density model_output.nc --density-var rho --density-zdim height
```

Checks on your own output:

1. `pi_*` at the lowest wavenumber plus `mf_*` is close to zero (a few percent at most on very
   anisotropic grids; round-off with `--no-nyquist-cutoff`).
2. On periodic axes, `lf_*` and `lf0_*` are zero.
3. `lf_*` at the lowest wavenumber plus `lf0_*` (every mode with `--no-nyquist-cutoff`) is the
   lateral flux of the discrete operator. It approaches the flux through the end samples at first
   order in the grid spacing; `lf_face_*` summed over faces and wavenumbers gives that flux
   directly. For the pressure flux the $k = 0$ value depends on the reference of $\pi'$.

The settings that change how the output is read are stored as global attributes.

## Inter-scale transfer: output

`energy_transfer` is the Duchon–Robert transfer across each scale $\ell$ (positive: downscale),
per unit mass, with the coordinate `scale` and the equivalent wavelength
$\lambda_{eq} \approx 5.58\,\ell$ (the half-power point of the filter) for comparison with spectral
fluxes. With `--divergence-correction --vertical-advection`, `energy_transfer_generalized` adds the
exchanges by horizontal divergence and vertical advection; its domain mean on a periodic domain
equals the spectral transfer seen through the same filter. `--perturbation` removes the
level-mean wind first, and `--increment-components u,v,w` adds the transfer of VKE.

## Options

The main options, as command-line flags (YAML keys under `compute:` use underscores):

| Option | Default | Effect |
|---|---|---|
| `--mode` | `spectral_budget` | `spectral_budget` or `scale_transfer` |
| `--scales` | automatic | filter scales $\ell$ in metres (`scale_transfer`) |
| `--horizontal-derivative` | `compact6` | sixth-order compact or second-order (`fd2`) differences |
| `--periodic-axes` | `auto` | detected from the data; `x`, `x,y` or `none` override |
| `--transfer-form` | `conservative` | skew-symmetric advection, whose transfers sum to zero |
| `--reference-divergence` | `anelastic` | `pseudo_incompressible` groups the reference-profile terms for gravity waves |
| `--energy-split` | `helmholtz` | how `rke` and `dke` are formed |
| `--spectra-extension` | `taper` | treatment of bounded axes in the energy spectra only |
| `--cumulative` / `--no-cumulative` | cumulative | cumulative or per-shell terms |
| `--include-k0` | off | add a $k = 0$ bin to every term |
| `--face-spectra` | off | add the face fluxes of bounded axes by wavenumber along the face (`lf_face_*`; Cartesian grids) |
| `--precision` | `float64` | floating-point type of the computation |
| `--scheduler` | automatic | `threads` (workstation) or `distributed` (HPC; default under SLURM) |

Resources are sized automatically from the SLURM allocation or the workstation;
`--n-workers` and `--threads-per-worker` override them.

## Documentation

The derivations, numerical choices and tests are in `docs/`:

* [spectral_budget.md](docs/spectral_budget.md): budget equations and terms, staggered vertical
  grids, conservative transfers and periodic axes, the APE reference, horizontal derivatives,
  rotational and divergent energy;
* [lateral_fluxes.md](docs/lateral_fluxes.md): the split into interior transfer and lateral flux
  on bounded domains, how to read it, and the face spectra;
* [reference_divergence.md](docs/reference_divergence.md): anelastic and pseudo-incompressible
  grouping of the vertical terms;
* [scale_transfer.md](docs/scale_transfer.md): the Duchon–Robert transfer, its exact evaluation by
  FFT, filter scales, memory and run time;
* [generalized_transfer.md](docs/generalized_transfer.md): the physical-space counterpart of the
  spectral transfer.

## References

- Duchon, J., and R. Robert, 2000: Inertial energy dissipation for weak solutions of
  incompressible Euler and Navier-Stokes equations. *Nonlinearity*, **13**, 249.
  https://doi.org/10.1088/0951-7715/13/1/312
- Peng, J., L. Zhang, and J. Guan, 2015: Applications of a moist nonhydrostatic formulation of the
  spectral energy budget to baroclinic waves. Part I: The lower-stratospheric energy spectra.
  *J. Atmos. Sci.*, **72**, 2090–2108. https://doi.org/10.1175/JAS-D-14-0306.1
- Wang, Y., L. Zhang, J. Peng, and S. Liu, 2018: Mesoscale horizontal kinetic energy spectra of a
  tropical cyclone. *J. Atmos. Sci.*, **75**, 3579–3596. https://doi.org/10.1175/JAS-D-17-0391.1
