# sbudget

Tools for computing the spectral kinetic energy budget of a dry, fully compressible,
non-hydrostatic atmosphere on regional domains. Designed to analyze energy transfers across
scales in both wavenumber and physical space. The package targets model outputs on either
regular lon–lat (equiangular) or Cartesian horizontal grids, with a geometric-height vertical
coordinate.

### Spectral transfer mode (```--mode spectral_budget```)

This mode computes the budget of horizontal kinetic energy (HKE) in wavenumber space using FFTs,
suitable for studying spectral energy transfers across scales. The budget is formulated following
[Peng et al. (2015)](https://doi.org/10.1175/JAS-D-14-0306.1),
and [Wang et al.(2018)](https://doi.org/10.1175/JAS-D-17-0391.1) as:

$$\partial_t E_h(k)=T_h(k)+L_h(k)+\nabla_h\cdot F_h(k)+\partial_z F_{h\uparrow}(k)+J_h(k)
+\mathrm{Div}_h(k)+\nabla_h\cdot F_p(k)+\partial_z F_{p\uparrow}(k)+J_p(k)+C_{A\to h}(k)
+\mathrm{Div}_p(k)+N_h(k)+H_h(k)+D_h(k),$$
the budget of vertical kinetic energy (VKE) as:
$$\partial_t E_z(k)=T_z(k)+\nabla_h\cdot F_z(k)+\partial_z F_{z\uparrow}(k)+J_z(k)
+\mathrm{Div}_z(k)+C_{A\to z}(k)+N_z(k)+D_z(k),$$
and the budget of available potential energy (APE) as:
$$\partial_t E_A(k)=-C_A(k)+T_A(k)+\nabla_h\cdot F_A(k)+\partial_z F_{A\uparrow}(k)+J_A(k)
+\mathrm{Div}_A(k)+H_A(k)+D_A(k).$$

Where subscripts $h$, $z$ and $A$ denote terms for HKE, VKE and APE, respectively, and
$(a,b)_k$ is the co-spectrum summed over the wavenumber shell $k$:
* $E_h(k), E_z(k), E_A(k)$ — isotropic spectrum of energy at wavenumber $k$.
* $T_h(k), T_z(k), T_A(k)$ — nonlinear **spectral transfer** of energy (across scales), interior
  part: sums to zero over $k$ on any domain (see *Lateral fluxes* below).
* $L_h(k)$ — linear **spectral transfer** of HKE due to Coriolis.
* $\nabla_h\cdot F _h(k)$, $\nabla_h\cdot F _z(k)$, $\nabla_h\cdot F _A(k)$, $\nabla_h\cdot F _p(k)$ —
  **lateral flux** divergence of energy and of pressure work: transport through the side
  boundaries, zero on periodic axes (see *Lateral fluxes* below).
* $F_{h\uparrow} = -\tfrac12(\mathbf{u}, w\mathbf{u})_k$, $F _{z\uparrow} = -\tfrac12(w, ww)_k$,
  $F _{A\uparrow}$ — **vertical flux** of energy (positive downward, so $\partial_z F > 0$ is a
  gain).
* $F_{p\uparrow} = -c_p\bar\theta(w,\pi')_k$ — vertical **pressure** flux.
* $J_h = F_{h\uparrow}\partial_z\ln\bar\rho$, $J_A = F_{A\uparrow}\partial_z\ln(\bar\rho/\gamma)$,
  $J_p = F_{p\uparrow}\partial_z\ln(\bar\rho/\bar\theta)$ — **reference-profile** terms; with them,
  $\partial_z F + J = \bar\rho^{-1}\partial_z(\bar\rho F)$ (HKE), so density-weighted layer
  integrals reduce to boundary fluxes.
* $\mathrm{Div}_X = \tfrac12(X, X D)_k$, $\mathrm{Div}_p = c_p\bar\theta(\pi', D)_k$ — **compressibility**
  terms, with $D = \bar\rho^{-1}\nabla\cdot(\bar\rho\mathbf{v})$ (zero for anelastic flow).
* $C_{A\to h} = c_p\bar\theta(w,\partial_z\pi') _k$ — **conversion** from APE to HKE (pressure work);
  $C _{A\to z} = (g/\bar\theta)(w,\theta') _k - c_p\bar\theta(w,\partial_z\pi') _k$ — conversion to
  VKE (buoyancy minus vertical pressure work); $C _A = (g/\bar\theta)(w,\theta') _k$ is the total
  APE→KE conversion, $C _A = C _{A\to h} + C _{A\to z}$.
* $N_h = -c_p(\mathbf{u}, \theta'\nabla_h\pi')_k$ — pressure work by $\theta'$ (and
  $N_z = -c_p(w, \theta'\partial_z\pi')_k$ for VKE).
* $H_h(k), H_A(k)$ — **diabatic** tendency (heating/cooling).
* $D_h(k), D_A(k)$ — **diffusive/dissipative** tendency (viscosity, filters).

With these definitions the advective and pressure terms reproduce the exact per-unit-mass
tendencies (tested in `tests/test_synthetic_budget.py`). Terms $H_{h,A}(k)$ and $D_{h,A}(k)$ are
model-physics dependent and therefore omitted here; $D$ is the budget residual.

#### Vertical discretization on staggered model grids

Models such as ICON use a Lorenz-staggered vertical grid: $u, v, \theta', \pi'$ on full levels
(layer centres) and $w$ on half levels (interfaces). When the input stores $w$ on its own
half-level dimension, the reader keeps it as `w_half` (coordinate `z_half`, metres) next to the
interpolated full-level `w`, and the spectral budget uses the grid's own operators:

* $\partial_z w$ (in all $\mathrm{Div}$ terms) is the compact difference of `w_half` across each layer;
* the vertical fluxes $F_{h\uparrow}, F_{z\uparrow}, F_{A\uparrow}, F_{p\uparrow}$ are formed at the
  interfaces with the native $w$ (full-level fields interpolated there) and their divergences are
  compact differences, so layer sums telescope exactly to interface fluxes; the fluxes are
  reported on full levels as the mean of the bounding interfaces;
* the pressure-work conversions $C_{A\to h}, C_{A\to z}$ and $N_z$ use the compact $\partial_z\pi'$
  at the interfaces, co-located with $w$, and are averaged to full levels.

The nonlinear transfers keep the full-level form (their antisymmetric vertical part conserves
energy exactly). Inputs without a half-level $w$ use centred differences on full levels.

Why: interpolating $w$ to full levels damps it by $\cos(m\Delta z/2)$, and a centred difference
over $2\Delta z$ by $\sin(m\Delta z)/(m\Delta z)$. Against analytic vertical waves
(`dev/vertical_discretization_study.py`, tested in `tests/test_synthetic_budget.py`), at 5 levels
per vertical wavelength the error of $\partial_z w$ falls from 39% to 6.5% and that of
$C_{A\to h}$ from 39% to 6%; at 8 levels, from 17% to 2–3%. The cubic flux terms are limited by
unresolved harmonics of the product (≈40% at 5 levels for every formulation), so the operator
choice matters there only for telescoping and closure.

#### Conservative transfers and periodic axes (`--transfer-form conservative`, `--periodic-axes`)

Every nonlinear transfer sums to zero over wavenumbers on a periodic domain. On the grid this
holds only if the advection of a quantity $a$ is written in skew-symmetric form (e.g. Morinishi
et al. 1998),

$$\tfrac12\left[(\mathbf{u}\cdot\nabla)a + \nabla\cdot(\mathbf{u}\,a)\right],$$

with a centred difference that wraps around: `transfer_form: conservative` (the default) uses
this form for the HKE, VKE and APE transfers, and its sum is zero to round-off. The `flux` form,
$(\mathbf{u}\cdot\nabla)a + \tfrac12\delta\,a$, relies on the product rule and leaves a
residual of a few per cent of $\max|\Pi|$ for smooth fields (more if there is energy near the
grid scale); both forms converge to the same transfer.

Periodic axes are detected from the data by default (`periodic_axes: auto`): the RMS jump
between the last and first points is compared with the RMS neighbour difference. It is about 1
on a periodic axis, about 0 when the last point repeats the first (that point is then dropped),
and well above 2 on a bounded axis. `periodic_axes: [x]`, `[x, y]` or `none` override the test;
a global longitude is always periodic. Along periodic axes derivatives wrap around, and spectra
are neither tapered nor detrended. The scale-transfer mode uses the same test: periodic axes are
padded by wrapping and other axes by reflection (explicit `x_coord_boundary`/`y_coord_boundary`
keywords take precedence). Spectra remove the domain mean and restore it at $k = 0$
(`SPECTRAL_CFG["detrend"]["type"] = "constant"`), with no trend and no taper, so that every
co-spectrum sums to the domain mean of the product (Parseval), on which the conservation of the
transfers and the closure of the budget rest. Errico (1985) end-point detrending (`"errico"`:
along bounded axes, the linear trend joining the two edges is also removed) suppresses the edge
jump of the periodic extension and its leakage tail in the energy spectra, but removes a
different ramp from each field of a co-spectrum: the transfers then no longer sum to zero (by up
to ~40% of $\max|\Pi|$ on bounded model domains, while the shape of $\Pi(k)$ changes by about
5%). Use it for energy spectra, not for budgets. A taper (`SPECTRAL_CFG["taper"]`) weights the
domain: its transfers include the energy flux into the window,

$$\frac{\langle \mathbf{F}\cdot\nabla W^2\rangle}{\langle W^2\rangle},
\qquad \mathbf{F} = \tfrac12\,\mathbf{u}\,|\mathbf{u}|^2,$$

which projects onto the largest scales, grows with the mean wind along the tapered axis and can
exceed the inter-scale transfer itself.

Defaults: `transfer_form: conservative`, `periodic_axes: auto`, mean removal only, no taper.
The interior transfers then sum to zero to round-off on any domain and the lateral fluxes to the
flux through the side boundaries (see below); on undeclared periodic data the transfers equal
those with the axes declared (`tests/test_synthetic_budget.py`).

```bash
sbudget compute config.yaml --mode spectral_budget                       # defaults
sbudget compute config.yaml --mode spectral_budget --periodic-axes x     # declare x periodic
```

#### Lateral fluxes on bounded domains

On a bounded domain the horizontal advection also carries energy through the side boundaries,
and a transfer computed from it no longer sums to zero over wavenumbers. sbudget splits it the
way the vertical advection is split. For a quantity $X$ advected by $\mathbf{u} = (u, v)$, at
every $k$,

$$-\big(X, \tfrac12[(\mathbf{u}\cdot\nabla)X + \nabla\cdot(\mathbf{u}X)]\big)_k
= \underbrace{\tfrac12\big[(\nabla X, \mathbf{u}X)_k - (X, (\mathbf{u}\cdot\nabla)X)_k\big]}_{\text{interior transfer}}
\underbrace{-\tfrac12\big[(X, \nabla\cdot(\mathbf{u}X))_k + (\nabla X, \mathbf{u}X)_k\big]}_{\nabla_h\cdot F _X(k)}.$$

* The interior transfer sums to zero over wavenumbers on **any** domain: its two terms are equal
  point by point ($\nabla X\cdot\mathbf{u}X = X\,\mathbf{u}\cdot\nabla X$), as are those of the
  vertical part $\tfrac12[(\partial_z X, wX)_k - (X, w\,\partial_z X)_k]$.
* The lateral term sums to $-\langle\nabla\cdot(\tfrac12\mathbf{u}X^2)\rangle$, the flux of
  $\tfrac12 X^2$ through the side boundaries divided by the area. It vanishes at every $k$ along
  periodic axes, where the wrap-around centred difference is skew-adjoint wavenumber by
  wavenumber.

For the pressure work,

$$-c_p\bar\theta(\mathbf{u}, \nabla\pi') _k = c_p\bar\theta(\nabla\cdot\mathbf{u}, \pi') _k
-c_p\bar\theta\big[(\mathbf{u}, \nabla\pi') _k + (\nabla\cdot\mathbf{u}, \pi') _k\big]:$$

the first term is what $\partial_z F _{p\uparrow} + J _p + C _{A\to h} + \mathrm{Div} _p$
decompose, and the second, $\nabla_h\cdot F _p(k)$, closes the pressure work at every $k$ on
bounded axes.

Outputs: `pi_nke`, `pi_vke`, `pi_ape` are the interior transfers; `lf_hke`, `lf_vke`, `lf_ape`,
`lf_pres` the lateral flux divergences (cumulative, like the other terms). The full transfer of
the chosen form is their sum, e.g. `pi_nke + lf_hke`; on periodic axes `lf_*` is zero and
`pi_*` is the full transfer. How the boundary flux spreads over $k$ depends on the Fourier basis
of the bounded domain, as does every spectrum there; their sum over $k$ is the boundary flux.

The isotropic spectra exclude the domain-mean mode $k = 0$, and the interior transfer at $k = 0$
is the exchange between the fluctuations and the domain-mean flow, which is not zero even on a
periodic domain (e.g. wave drag on a mean wind). It is written as `mf_hke`, `mf_vke`, `mf_ape`
(per time and level, no wavenumber dimension; positive when the mean flow gains energy), so
that `pi_*` at the lowest wavenumber plus `mf_*` is zero, up to the transfer in the modes beyond
the Nyquist circle, which the isotropic spectra also leave out (small unless the grid is very
anisotropic; `nyquist_cutoff: false` extends the bins to the grid corner and includes them). On
lon–lat grids the spectra are those of the area-weighted fields, and $k = 0$ is the area-weighted
mean.

The lateral terms are written at $k = 0$ in the same way, as `lf0_hke`, `lf0_vke`, `lf0_ape`,
`lf0_pres`: `lf_*` at the lowest wavenumber plus `lf0_*` is the flux through the side boundaries
divided by the area (again up to the modes beyond the Nyquist circle), and `lf0_*` is zero on
periodic axes. At $k = 0$ a co-spectrum is the product of the domain means, so for a field
with a large-scale gradient across the domain and a mean wind most of the boundary flux sits in
this one mode: without it, the lateral spectra alone can miss most of the boundary flux.
`lf0_pres` depends on the reference of the Exner perturbation $\pi'$: a constant $C$ added to
$\pi'$ changes it by $-c_p\bar\theta\, C\,\langle\nabla\cdot\mathbf{u}\rangle$, which the
$k = 0$ parts of the other pressure terms compensate (written with `include_k0: true`, which
adds a $k = 0$ bin to every term). `lf_pres` at $k > 0$ does not depend on it.

#### Reading the output

The APE reference is the instantaneous horizontal-mean potential temperature. Its
stratification defines gamma, while hydrostatic integration anchored to mean Exner
at the lowest analyzed height defines the pressure reference (not generally the
horizontal-mean model Exner above that height). `ref_ape` adds the evolution of this
quadratic APE reference: `0.5 gamma_t spectrum(theta') - gamma cospectrum(theta', theta_mean_t)`.
It is a reference tendency, not an interscale transfer or a KE conversion. The second
term vanishes for nonzero ordinary unwindowed Fourier modes but is retained for the
configured spectral preprocessing. Positive quadratic APE requires stable stratification.

Reference time derivatives use second-order nonuniform differences in seconds
(two samples give a secant). Supply multiple outputs with datetime/cftime coordinates
or numeric time with physical units. Single snapshots and uninterpretable time axes
omit `ref_ape`; `ape_reference_tendency` records why it is unavailable. Absence is
not zero. These sampled derivatives have temporal truncation error and do not enforce
an exact discrete product rule. A fixed reference would require consistently changing
the perturbation, stratification, conversions and hydrostatic reference together.

Every term is written per unit mass (W kg⁻¹), with dimensions (`time`, `z`, `wavenumber`);
`wavenumber` is in rad m⁻¹ and the wavelength is $2\pi/k$. With `cumulative: true` (the default)
each transfer, flux and conversion term $X$ is accumulated from the smallest resolved scale,
$X(k) = \sum_{k' \ge k} X(k')$: the net effect of all scales smaller than $2\pi/k$. The energy
spectra (`hke`, `rke`, `dke`, `vke`, `ape`) are not accumulated, and the $k = 0$ terms (`mf_*`,
`lf0_*`) have no `wavenumber` dimension. With `include_k0: true` the first bin is $k = 0$ and its
cumulative value is the domain total of each term. The settings that change how the output is
read (`cumulative`, `nyquist_cutoff`, `include_k0`, `transfer_form`, `periodic_axes`, detrending,
taper and the treatment of the energy spectra on bounded axes) are stored as global attributes.

How to read a cumulative curve:

* **Value at $k$**: the net gain, by this term, of all scales smaller than $2\pi/k$. For a
  transfer, $\Pi(k) > 0$ means a net transfer from scales larger than $2\pi/k$ to smaller ones
  (downscale) and $\Pi(k) < 0$ upscale.
* **Slope**: where $X(k)$ decreases as $k$ increases, the term is a source at those scales (the
  difference between two neighbouring values is the term in that shell); where it increases, a
  sink.
* **Value at the lowest wavenumber**: the total over all resolved scales except $k = 0$. For
  `pi_*` and `lf_*`, add the $k = 0$ term (`mf_*`, `lf0_*`) to get the total over the domain;
  the other terms have no $k = 0$ output.

What to plot: average over `time` first (the terms are linear in the co-spectra, so this is
exact), then integrate over a layer with the reference density, $\int\bar\rho X dz$ from $z_b$
to $z_t$ (W m⁻²). Values per unit mass at different heights are not comparable, and the
density weight turns the vertical flux terms into fluxes through the layer's top and bottom. For HKE and VKE,

$$\int_{z_b}^{z_t}\bar\rho\,(\partial_z F + J)\,dz = \bar\rho F\big|_{z_t} - \bar\rho F\big|_{z_b},$$

the net flux into the layer. For the pressure flux and APE,
$\partial_z F + J = (\bar\theta/\bar\rho)\partial_z(\bar\rho F/\bar\theta)$ and
$(\gamma/\bar\rho)\partial_z(\bar\rho F/\gamma)$, so the same holds up to the variation of
$\bar\theta$ or $\gamma$ across the layer. With `reference_divergence: pseudo_incompressible`
(see [Reference divergence](#reference-divergence)) it holds exactly for the pressure flux too.
Plot `vfd_* + j_*` together for that reason. The profiles $\bar\rho(z)$ and $\bar\theta(z)$ are
in the output as `rho_mean` and `theta_mean`.

What the terms do:

| Budget | Between scales | Conversion | Vertical transport | Lateral transport | Small terms |
|---|---|---|---|---|---|
| HKE | `pi_nke`, `pi_lke` (Coriolis) | `cad` ($C_{A\to h}$, positive: HKE gains) | `vfd_dke + j_hke`, `vfd_pres + j_pres` | `lf_hke`, `lf_pres` | `div_hke`, `div_pres`, `np_hke` |
| VKE | `pi_vke` | `caz` ($C_{A\to z}$) | `vfd_vke + j_vke` | `lf_vke` | `div_vke`, `np_vke` |
| APE | `pi_ape` | `-(cad + caz)` ($-C_A$) | `vfd_ape + j_ape` | `lf_ape` | `div_ape`, `ref_ape` |

* **Transfers** (`pi_*`) only redistribute energy among scales: including $k = 0$ they sum to
  zero. A transfer that is positive and flat over a range of $k$ is a constant downscale flux
  (an inertial range).
* **Conversions** exchange energy between budgets at the same scale. The APE budget loses what
  the kinetic energy budgets gain: $C_A = C_{A\to h} + C_{A\to z}$.
* **Vertical transport** moves energy between layers at the same scale. For gravity waves the
  vertical pressure flux $c_p\bar\theta(w, \pi')_k$ is the wave energy flux, and its convergence
  in a layer marks where waves deposit energy.
* **Lateral transport** is the import through the side boundaries (zero on periodic axes).
* **Small terms**: compressibility ($D = \bar\rho^{-1}\nabla\cdot(\bar\rho\mathbf{v})$, zero for
  anelastic flow) and pressure work by $\theta'$. They are needed for exact closure and are
  usually small where the flow is nearly anelastic. With
  `reference_divergence: pseudo_incompressible` the compressibility terms use
  $D^* = (\bar\rho\bar\theta)^{-1}\nabla\cdot(\bar\rho\bar\theta\mathbf{v})$ instead, and the
  stratification terms `strat_hke`, `strat_vke`, `strat_ape` join the budgets. They are not
  small where the stratification is strong.
* The diabatic and dissipative terms are not computed. With the tendency $\partial_t E(k)$ from
  consecutive outputs, they are the residual.

Checks to run on your own output:

1. `pi_*` at the lowest wavenumber plus `mf_*` is close to zero. The remainder is the modes
   beyond the Nyquist circle, a few percent at most on strongly anisotropic grids, and zero to
   round-off with `nyquist_cutoff: false`: about 1e-15 of the transfer with the default
   `precision: float64`, about 1e-8 with `precision: float32`. A larger remainder means the
   spectra do not satisfy Parseval's theorem (end-point detrending or a taper).
2. On periodic axes, `lf_*` and `lf0_*` are zero.
3. `pi_* + lf_*` is the transfer before the split, as in a code without lateral fluxes.
4. `lf_*` at the lowest wavenumber plus `lf0_*` is the flux through the side boundaries, except
   for the pressure flux, whose $k = 0$ value depends on the reference of $\pi'$ (see above).

`examples/plot_budget.py` does all of this for a set of layers (it needs matplotlib, which is
not a dependency of sbudget). It plots one row per budget (HKE, APE) and one column per layer,
adds the $k = 0$ points, leaves out the lateral terms on doubly periodic domains, and prints the
layer totals and checks 1 and 4:

```bash
python examples/plot_budget.py budget.nc --layers 20e3,50e3 50e3,80e3 -o budget.png
# density-weighted layers (W m-2): any file with the density; averaged over all dims except z
python examples/plot_budget.py budget.nc --layers 20e3,50e3 \
    --density model_output.nc --density-var rho --density-zdim height
# outputs older than the global attributes, written with cumulative: false
python examples/plot_budget.py budget.nc --not-cumulative --layers 20e3,50e3
```

#### Features

- FFT backed chunk-friendly xarray/dask implementation (out-of-core). Fully parallel along
  non-horizontal spatial dimensions
- NetCDF output with CF-style metadata (horizontal coordinates replaced with wavenumber in rad/m)

### Inter-scale transfer mode (```--mode scale_transfer```)

This mode computes local scale-to-scale transfers at specified wavelengths based on third-order
structure functions. The energy transfer from scales larger than $\ell$ to scales smaller than
$\ell$ is derived in
[Duchon & Robert (2000)](https://iopscience.iop.org/article/10.1088/0951-7715/13/1/312) as:

$$\mathcal{T}_{\ell} := \frac{1}{4} \int \nabla G _\ell(\mathbf{r}) \cdot \delta \mathbf{u}
|\delta \mathbf{u}|^2 \mathrm{d}^d \mathbf{r},$$

where, $\delta\mathbf{u}:=\mathbf{u}(x + r)-\mathbf{u}(x)$ is a velocity increment,
and $G_{\ell}(r)$
is a filter kernel with characteristic length scale $\ell$. See references for more details.

The first implementation followed [LoSSETT](https://github.com/ElliotMG/LoSSETT), which evaluates
the integral as an explicit loop over shifts. sbudget now evaluates the same lattice sum by FFT
correlation: the result is unchanged, but the cost is no longer proportional to the number of
shifts (10-23 times faster on the grids measured below), which makes large domains and many
scales affordable.

#### How $\mathcal{T}_\ell$ is computed: exact lattice sum by FFT correlation

On the grid, the integral is the sum over the lattice of horizontal shifts $\mathbf{s}$ (cell area
$\Delta A$), with the mollifier normalized on the same lattice:

$$\mathcal{T}_\ell(\mathbf{x}) = \sum_{\mathbf{s}} \sum_{i\in\{x,y\}} K_i(\mathbf{s})\,
\delta u_i \,|\delta\mathbf{u}|^2, \qquad
K_i(\mathbf{s}) = \frac{\tfrac14\, G_\ell'(|\mathbf{s}|)\,\hat{s}_i\,\Delta A}
{\sum_{\mathbf{s}'} G_\ell(|\mathbf{s}'|)\,\Delta A}.$$

Writing $\mathbf{a} = \mathbf{u}(\mathbf{x}+\mathbf{s})$ and $\mathbf{b} = \mathbf{u}(\mathbf{x})$, each
term of $(a_i - b_i)\sum_j (a_j - b_j)^2$ is a product of a field at $\mathbf{x}$ and a field at
$\mathbf{x}+\mathbf{s}$, so the sum over shifts reduces to correlations
$(K_i \star F)(\mathbf{x}) = \sum_{\mathbf{s}} K_i(\mathbf{s})F(\mathbf{x}+\mathbf{s})$:

$$\mathcal{T}_\ell = \sum_i K_i\star(u_i|\mathbf{u}|^2) -
2\sum_j b_j \sum_i K_i\star(u_i u_j) + |\mathbf{b}|^2 \sum_i K_i\star u_i -
\sum_i b_i\, K_i\star|\mathbf{u}|^2 + 2\sum_{i,j} b_i b_j\, K_i\star u_j -
|\mathbf{b}|^2 \sum_i b_i \sum_{\mathbf{s}} K_i(\mathbf{s}),$$

with $i$ over the horizontal and $j$ over all velocity components. Each plane is padded with the
boundary extension (`reflect`, `wrap`, `symmetric`, `edge`) by the largest shift, so the circular
FFT correlation of the padded plane equals the linear one at every interior point: the result is
the exact lattice sum, for any boundary treatment of that kind. Plane means are removed first
($\delta\mathbf{u}$ is unchanged) to limit cancellation; transforms are float64.

Cost per plane and scale: 12 inverse real FFTs of the padded plane (11 forward FFTs of products
of the fields per plane, kernel spectra cached per process), i.e. $O(n_\ell\, N \log N)$ instead
of $O(N_{\rm shifts}\, N)$ for a direct sum over shifts. Measured with 16 cores:
10× faster than the direct sum on a 267×267 grid (20,592 shifts, 24 scales) and 23× faster on a
267×889 grid (174,000 shifts, 66 scales). Tested against a brute-force lattice sum (agreement
better than $10^{-5}$) for periodic, reflect, mixed and edge/symmetric boundaries. A
`constant` (NaN-filled) boundary falls back to a direct sum over shift-distance bins.

#### Counterpart of the spectral transfer: $\mathcal{T}^*_\ell$ (`--divergence-correction`, `--vertical-advection`)

$\mathcal{T}_\ell$ assumes non-divergent flow advected horizontally. To compare it scale by scale
with the spectral budget in divergent flow with vertical motion (e.g. gravity waves), the
generalized transfer

$$\mathcal{T}^*_\ell = \mathcal{T}_\ell - C_\ell + V_\ell, \qquad
C_\ell = \tfrac14\,\delta\,(\mathbf{u}\cdot\bar{\mathbf{u}}) + \tfrac14\,\mathbf{u}\cdot\overline{\delta\mathbf{u}} -
\tfrac14\,|\mathbf{u}|^2\,\bar\delta - \tfrac14\,\delta\,\overline{|\mathbf{u}|^2}, \qquad
V_\ell = \tfrac12\,w\left(\bar{\mathbf{u}}\cdot\partial_z\mathbf{u} - \mathbf{u}\cdot\partial_z\bar{\mathbf{u}}\right)$$

($\delta$ the horizontal divergence, bar the filter of $\mathcal{T}_\ell$) has, in the periodic
continuum formulation, a horizontal domain mean equal to the spectral transfer weighted by the
same filter, $\sum_{\mathbf k} T(\mathbf k)\,[1-\hat G_\ell(\mathbf k)]$, with all modes retained.
Lateral transport vanishes there, so split and unsplit spectra coincide. This is not an exact
identity for arbitrary numerical operators: finite differences, sampled kernels, shell-center
weights and mode truncation can introduce discrepancies even on a periodic grid. On bounded
domains the reflected physical-space filter also differs from original-domain Fourier filtering;
keeping or removing the spectral lateral term does not alone guarantee equality.
For controlled verification, apply the sampled kernel response to each Fourier mode before
aggregation, retain all modes, and use matched derivative and boundary conventions. Analytic
or resolved Fourier derivatives help isolate kernel quadrature on smooth periodic test fields;
nonlinear products must remain sufficiently resolved to control aliasing. These verification
choices do not change the production finite-difference operators.
It is written to `energy_transfer_generalized`; `energy_transfer` is unchanged. $C _\ell$ is the
divergence part of the point-split energy balance of compressible turbulence (Galtier & Banerjee
2011; Banerjee & Galtier 2014; Eyink & Drivas 2018, Eq. 131), taken at unit density and without
the pressure terms.

```bash
sbudget compute config.yaml --mode scale_transfer --divergence-correction --vertical-advection
```

The increments contain $u, v$ by default, so $\mathcal{T} _\ell$ and $\mathcal{T}^{\ast} _\ell$ are HKE
transfers and $w$ enters only as advecting velocity; `--increment-components u,v,w` adds the
transfer of vertical kinetic energy (the counterpart of the spectral HKE + VKE transfers).

The same options are `compute:` keys in the YAML (`divergence_correction`, `vertical_advection`,
`perturbation`, `increment_components`). Unlike $\mathcal{T}_\ell$, which is Galilean invariant
(Aluie et al. 2018), the correction (like the spectral transfer) depends on the frame: a mean
wind adds wave–mean-flow exchange, which `--perturbation` removes. Closed-form and synthetic tests are in
[tests/test_synthetic_budget.py](tests/test_synthetic_budget.py).

### References:

- J. Peng, L. Zhang, and J. Guan (2015). Applications of a Moist Nonhydrostatic Formulation of the
  Spectral Energy Budget to Baroclinic Waves. J. Atmos. Sci., 70(7), 2055-2073.
  https://doi.org/10.1175/JAS-D-14-0306.1
- Wang, Y., L. Zhang, J. Peng, and S. Liu, 2018: Mesoscale Horizontal Kinetic Energy Spectra of a
  Tropical Cyclone.
  J. Atmos. Sci., 75, 3579–3596, https://doi.org/10.1175/JAS-D-17-0391.1.

- J. Duchon, and R. Robert (2000). Inertial energy dissipation for weak solutions of
  incompressible Euler and Navier-Stokes equations. Nonlinearity, 13(1), 249.
  https://doi.org/10.1088/0951-7715/13/1/312
- S. Galtier, and S. Banerjee (2011). Exact relation for correlation functions in compressible
  isothermal turbulence. Phys. Rev. Lett., 107, 134501.
  https://doi.org/10.1103/PhysRevLett.107.134501
- S. Banerjee, and S. Galtier (2014). A Kolmogorov-like exact relation for compressible
  polytropic turbulence. J. Fluid Mech., 742, 230-242. https://doi.org/10.1017/jfm.2013.657
- G. L. Eyink, and T. D. Drivas (2018). Cascades and dissipative anomalies in compressible fluid
  turbulence. Phys. Rev. X, 8, 011022. https://doi.org/10.1103/PhysRevX.8.011022
- H. Aluie, M. Hecht, and G. K. Vallis (2018). Mapping the energy cascade in the North Atlantic
  Ocean: The coarse-graining approach. J. Phys. Oceanogr., 48(2), 225-244.
  https://doi.org/10.1175/JPO-D-17-0100.1
- R. M. Errico (1985). Spectra computed from a limited area grid. Mon. Wea. Rev., 113, 1554-1562.
  https://doi.org/10.1175/1520-0493(1985)113%3C1554:SCFALA%3E2.0.CO;2
- Y. Morinishi, T. S. Lund, O. V. Vasilyev, and P. Moin (1998). Fully conservative higher order
  finite difference schemes for incompressible flow. J. Comput. Phys., 143, 90-124.
  https://doi.org/10.1006/jcph.1998.5962

### Install

```bash
# Install package directly via git
pip install git+https://github.com/deterministic-nonperiodic/sbudget.git
```

Install manually with clean environment (recommended)

```bash
# clone repository
git clone https://github.com/deterministic-nonperiodic/sbudget.git
cd sbudget

# Install clean environment
conda env create -f environment.yml
conda activate budget

# editable install
pip install -e .
```

### Examples

Quick help

```bash
  sbudget compute --help
```

Compute budget based on configuration file (`examples/config.yaml` for a lon–lat grid,
`examples/config_cartesian.yaml` for a Cartesian one; the paths in both are placeholders)

```bash  
  sbudget compute examples/config.yaml
```

Write to a different file or store type (NetCDF/Zarr)

```bash
  sbudget compute examples/config.yaml \
  --output-path ./out/budget.nc \
  --store netcdf --overwrite
```

Switch to scale transfer mode in physical space and define filter scales $\ell$ (meters). This mode
calculates inter-scale transfers across each filter scale based on third-order structure functions;
the output also carries the equivalent wavelength $\lambda_{eq} \approx 5.58\,\ell$ (half-power point
of the filter) for comparison with spectral fluxes.

```bash
  sbudget compute examples/config.yaml \
  --mode scale_transfer \
  --scales 1000,5000,10000
```

Plot a spectral budget (see *Reading the output* above)

```bash
  python examples/plot_budget.py ./out/budget.nc --layers 20e3,50e3 50e3,80e3 -o budget.png
```

Perform analysis on selected levels and scales. Note, level selection is ignored in
"spectral_budget" mode since continuous sampling is required for computing vertical gradients

```bash
  sbudget compute examples/config.yaml --mode scale_transfer \ 
  --levels 60e3 --scales 20e3,35e3
```

### Choosing a scheduler

`compute.scheduler` (or `--scheduler`) selects how Dask runs:

* `null` (default) — automatic: `distributed` under SLURM, `threads` otherwise.
* `threads` — one process; recommended on workstations.
* `distributed` — several worker processes. Needed to span nodes; recommended on HPC. Without
  SLURM or explicit `n_workers`/`threads_per_worker`, cores are grouped into workers of 4 threads.
  Under SLURM, workers and threads follow `SLURM_NTASKS` and `SLURM_CPUS_PER_TASK`.

Resources are sized automatically. Under SLURM, the allocation is used (minus a 4 GB / 10%
reserve). On a workstation, sbudget uses the physical cores and 85% of the memory available at
start-up (`threads` mode: at least 0.5 GB per thread; `distributed`: at least 4 GB per process).
`--n-workers` and `--threads-per-worker` override the core count.

Measured on a workstation (i7-14650HX, 16 physical / 24 logical cores, 62 GB), 267×267
lon–lat grid, 12 levels × 8 times, 24 scales (wall time incl. start-up and I/O, peak memory of
all processes; identical results in every configuration):

| `scale_transfer` | 8 threads | 12 threads | **16 threads (default)** | 24 threads | `distributed` 6×4 |
|---|---|---|---|---|---|
| wall time | 19.3 s | 17.0 s | **17.0 s** | 18.3 s | 20.7 s |
| peak memory | 1.8 GB | 2.4 GB | **3.0 GB** | 4.3 GB | 4.9 GB |

Larger runs with the defaults: 50 levels × 8 times (400 planes) 71 s and 4.6 GB; the 267×889
nest with 66 scales, 2 levels × 8 times, 48 s and 11.7 GB. `spectral_budget` (50 levels, before
the automatic sizing; 14 threads/workers): `threads` 87 s / 6.9 GB, `distributed` 14×1 59 s /
14.0 GB, 4×4 75 s / 10.4 GB.

In `scale_transfer` mode each block needs whole horizontal planes (shifts span the plane), so the
planner splits only time and levels into blocks of one plane each (at least one block per
thread), and stops with a `MemoryError` if a single plane does not fit in the memory available
per thread; reduce the number of scales or the threads per worker in that case. Memory per block
is about `(12 × n_scales + 320 × pad_factor)` bytes per grid point and plane, where `pad_factor`
is the area growth from padding the plane by the largest shift (≈ 3–4 for the default scales);
each process also caches the kernel spectra (≤ 2 GB). Peak memory is therefore about the number
of threads times one plane's working set, independent of the number of times and levels, and
run time is linear in the number of planes.

### Filter-scale validation

Explicit physical filter scales are preserved exactly. Invalid values, scales below the
coarser grid spacing, or requests whose radius `2*ell` exceeds the available separation
range now raise `ValueError`; they are not clipped, silently omitted, or replaced by
a radial-bin center. Radial filtering must retain every nonzero lattice shift inside
the kernel support. Omit `scales` to generate supported scales automatically. Periodic
Cartesian extents include the closing grid cell.

### Horizontal derivatives

`compute.horizontal_derivative` (`--horizontal-derivative`) selects the horizontal first
derivative of the spectral and physical-space calculations: `compact6` (default), the Lele
sixth-order compact scheme, or `fd2`, centred second-order differences. The direct physical
API takes `horizontal_derivative=`; low-level spectral functions use the scheme marked on the
coordinates by `mark_horizontal_derivative(ds, scheme)`, and coordinates without a mark are
differenced with `fd2`.

Compact6 requires uniform horizontal axes with at least seven points. Periodic axes use a
cyclic tridiagonal solve, which is antisymmetric like the periodic FD2 stencil, so that the
conservative transfers sum to zero over wavenumbers and the lateral fluxes vanish. Bounded
axes use sixth-order seven-point explicit closures at their first and last two nodes and the
compact interior solve; the operator is not claimed to satisfy summation by parts, but the
interior transfers still sum to zero and interior plus lateral transfer equals the full
transfer at every wavenumber, as with FD2 (both follow from Parseval's relation, not from the
stencil). Near the grid scale compact6 is far closer to the exact derivative: it retains 99.5%
of the energy of an x-directed five-grid-spacing wave where FD2 retains 57.3%, and the spurious
lateral import that FD2's one-sided ends produce on a field that is periodic but treated as
bounded is 50 to 200 times smaller in the synthetic tests. Vertical and Lorenz-staggered operators are unchanged;
geographic metric factors still apply after coordinate differentiation. Each solve needs a
full line, so Dask temporarily rechunks the differentiated axis and restores its chunk layout;
the cached LAPACK band factorization handles many lines together.

With compact6, horizontal divergence and vorticity are recomputed from the wind; stored model
derivatives are used only with `fd2`. The physical API rejects an explicitly supplied
divergence with compact6. Results record `horizontal_derivative` in their metadata. Select
`fd2` to reproduce results computed before compact6 became the default.


### Rotational and divergent energy

`energy_split` (`--energy-split`) sets how `rke` and `dke` are formed:

- `helmholtz` (default): each Fourier mode of the wind is split into its projection on the
  wavenumber vector (divergent part, `|k·û|²/2k²`) and the rest (rotational part,
  `|k×û|²/2k²`), from the spectra and co-spectrum of u and v. No derivative is taken, and
  RKE + DKE = HKE in every mode with k > 0. This is the Helmholtz decomposition of a periodic
  field; on bounded axes it applies to the fields of `spectra_extension` below, which are
  periodic by construction.
- `proxy`: the spectra of physical-space vorticity and divergence divided by `2 k^2`. On a
  uniform unwindowed periodic grid with derivative symbols `i q_x`, `i q_y` their sum is
  `(q_x^2 + q_y^2)/k^2` times HKE: FD2 retains 57.3% for an x-directed five-grid-spacing
  wave, compact FD6 99.5%, and both lose sensitivity near Nyquist.

In both, the undefined zero mode is zero; mean-flow kinetic energy belongs to HKE. Stored
vorticity and divergence are not used for the split: a model's divergence, computed on its own
grid and interpolated to the output grid, generally has a different response near the grid
scale than the derivative of the interpolated wind, and the parts would no longer add up to
HKE. The choice is recorded in the attribute `energy_split`.


### Reference divergence

The advective and pressure terms split exactly into flux divergences, reference-profile terms
(`j_*`) and compressibility terms (`div_*`) for any reference divergence; the choice decides
which part goes where. `reference_divergence` (`--reference-divergence`) sets it:

- `anelastic` (default): $D = \bar\rho^{-1}\nabla\cdot(\bar\rho\mathbf{v})$, with
  $J_X = F_X\partial_z\ln\bar\rho$ ($J_A = F_A\partial_z\ln(\bar\rho/\gamma)$) and
  $J_p = F_p\partial_z\ln(\bar\rho/\bar\theta)$. The density-weighted layer integral of the
  vertical pressure work, $\int\bar\theta\,\partial_z(\bar\rho F_p/\bar\theta)\,dz$, is not a
  difference of boundary fluxes.
- `pseudo_incompressible`: the pseudo-incompressible divergence
  $D^* = (\bar\rho\bar\theta)^{-1}\nabla\cdot(\bar\rho\bar\theta\mathbf{v}) = D + w\,\partial_z\ln\bar\theta$
  (Durran 1989). Then
  $\tfrac12(X, XD)_k = \tfrac12(X, XD^*)_k + S_X$ with the stratification term
  $S_X = F_X\partial_z\ln\bar\theta$ (`strat_hke`, `strat_vke`, `strat_ape`; for HKE
  $F_h N^2/g$), and
  $c_p\bar\theta(\pi', D)_k = c_p\bar\theta(\pi', D^*)_k + F_p\partial_z\ln\bar\theta$, whose last
  term moves into $J_p = F_p\partial_z\ln\bar\rho$. The vertical pressure work then integrates
  to the boundary fluxes $\bar\rho F_p \approx -(w, p')_k$, the vertical energy flux of gravity
  waves, as the HKE flux does.

Every sum is the same in both: `div_X` (anelastic) = `div_X + strat_X`, and `j_pres + div_pres`
is unchanged; all other terms are identical. The term that separates the two pressure
groupings, $-\bar\rho F_p\partial_z\ln\bar\theta = c_p\bar\rho\,(w, \pi')_k\,d\bar\theta/dz$, is
the energy source that the anelastic continuity equation adds to the energy equation of linear
gravity waves (Durran 1989, Section 5). Gravity waves, hydrostatic or not, are consistent with the
pseudo-incompressible equations for any stratification, and with the anelastic equations only
where it is weak (Durran 1989; Achatz et al. 2010), so `div_*` with $D^*$ are the smaller
compressibility terms where the stratification is strong. The
stratification terms are not flux divergences: they remain as terms of their own.

The regrouping uses the same fluxes $F$ as the `j_*` terms. On collocated grids the new `div_*`
are the co-spectra with $D^*$ to round-off; on Lorenz-staggered grids, where the fluxes are formed
at half levels, they differ from those by the vertical discretization. The choice is recorded
in the attribute `reference_divergence`, and the long names of the affected terms say which
divergence they use.

Durran, D. R., 1989: Improving the anelastic approximation. *J. Atmos. Sci.*, **46**, 1453–1461.
Achatz, U., R. Klein, and F. Senf, 2010: Gravity waves, scale asymptotics and the
pseudo-incompressible equations. *J. Fluid Mech.*, **663**, 120–147.

On a bounded axis the FFT treats the domain as periodic, and the jump between its two ends
leaks into every wavenumber of HKE, VKE and APE, which keep a flat tail near the grid scale.
`spectra_extension` (`--spectra-extension`) sets how the energy spectra `hke`, `rke`, `dke`,
`vke`, `ape` treat bounded axes:

- `taper` (default): the fields are tapered along the bounded axes (the window of the spectral
  configuration, DPSS by default, rescaled to keep the mean square; the mean, weighted with the
  squared window, is kept). The tapered fields are periodic, so the tail is gone and the
  Helmholtz split of the tapered wind is exact. The window spreads each mode over the width of
  its transform, a few of the lowest shells, and weights the centre of the domain.
- `none`: the fields as they are.

Only the energy spectra are tapered: the budget terms are not, so that their sums over k remain
the domain integrals of the original fields. The choice and the axes are recorded in the
attributes `energy_spectra_extension` and `energy_spectra_treated_axes`.
