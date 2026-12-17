from dataclasses import dataclass

import yaml


@dataclass
class IOConfig:
    path: str
    dims: list[str]  # [z, lat, lon] or [z, y, x]
    engine: str | None = None  # optional: h5netcdf, netcdf4, or scipy for .nc files


@dataclass
class OutputConfig:
    path: str
    store: str = "netcdf"  # or "netcdf"
    overwrite: bool = False


@dataclass
class ComputeConfig:
    mode: str | None = "spectral"  # or "physical"
    scales: list[float] | None = None  # list of scales for physical-space mode
    levels: list[float] | None = None  # list of levels for scale_transfer mode
    norm: str | None = None  # None or "ortho"
    dx: float | None = None
    dy: float | None = None
    # "conservative" (skew-symmetric: sums to zero over wavenumbers) or "flux"
    transfer_form: str | None = "conservative"
    # horizontal axes on which the data are periodic: None/"auto" = detected from the data (seam
    # test, see budget.resolve_periodic_axes), or a list ("x", "y"; [] = none); a global
    # longitude always is
    periodic_axes: list[str] | str | None = None
    # points of a periodic axis that make up one period: "auto" (the last point is dropped if the
    # seam test finds that it repeats the first), "drop" (the last point closes the period) or "keep"
    end_point: str = "auto"
    # horizontal derivatives: "compact6" (default; uniform horizontal axes with >= 7 points) or "fd2"
    horizontal_derivative: str = "compact6"
    shape_parameter: float = 1.0  # Shape parameter p for the mollifier filter
    # scale_transfer: generalized transfer D*_ell = D_ell - C_ell + V_ell, the counterpart of the
    # flux-form spectral transfer (see inter_scale_transfers.transfer_correction)
    divergence_correction: bool = False  # subtract the dilatational exchange C_ell
    vertical_advection: bool = False  # add the vertical exchange V_ell (needs w)
    # form of V_ell: "symmetric" (pair-symmetric, zero for horizontally uniform w) or "pointwise"
    vertical_exchange: str = "symmetric"
    perturbation: bool = False  # remove the level-mean horizontal wind first
    increment_components: list[str] | None = None  # None = ["u", "v"] (HKE); w adds VKE
    cumulative: bool = True  # Aggregate scale transfers cumulatively up to each scale
    # spectral_budget isotropic binning: stop at the Nyquist wavenumber of the coarser axis
    # (False: bins extend to the grid corner, so sums include every mode), and add a k = 0 bin
    nyquist_cutoff: bool = True
    include_k0: bool = False
    # spectral_budget energy spectra (hke, rke, dke, vke, ape) on bounded axes: "taper" = of the
    # fields tapered (DPSS), "none" = as they are
    spectra_extension: str = "taper"
    # rke and dke: "helmholtz" = Fourier projection of the wind (RKE + DKE = HKE in every mode),
    # "proxy" = spectra of vorticity and divergence over 2 k² (carry the derivative's response)
    energy_split: str = "helmholtz"
    # spectral_budget compressibility terms relative to the anelastic divergence
    # chi_a = rho^-1 div(rho v) ("anelastic") or the pseudo-incompressible chi = (rho theta)^-1
    # div(rho theta v) ("pseudo_incompressible": J_p = F_p d/dz ln rho, and strat_* terms)
    reference_divergence: str = "anelastic"
    # floating-point type of the fields: "float64" (default; the budget closes to double-precision
    # round-off) or "float32" (half the memory; closure to ~1e-8)
    precision: str = "float64"
    rechunk_spatial: bool = False  # ensure (y,x) are single chunks before FFTs
    # Dask scheduler: "threads", "distributed", or None = automatic ("distributed" under SLURM,
    # "threads" otherwise). See README "Choosing a scheduler" for the measurements behind this.
    scheduler: str | None = None
    client: bool | None = True  # Run with dask client or local threads
    chunk_size: float | None = None  # approximate chunk size in MiB for non-spatial dimensions
    n_workers: int | None = None
    threads_per_worker: int | None = None


@dataclass
class Config:
    input: IOConfig
    output: OutputConfig
    compute: ComputeConfig
    variables: dict  # mapping: logical name -> dataset var name

    def __repr__(self) -> str:
        return f"Config(input={self.input.path}, out={self.output.path})"


def load_config(path) -> Config:
    raw = yaml.safe_load(open(path))
    return Config(
        input=IOConfig(**raw["input"]),
        output=OutputConfig(**raw["output"]),
        compute=ComputeConfig(**raw.get("compute", {})),
        variables=raw.get("variables", {}),
    )


def _to_float_list(xs):
    if xs is None:
        return None
    out = []
    for x in xs:
        try:
            out.append(float(x))
        except Exception:
            pass
    return out


def _set_nested(obj, path, value):
    """Set obj['a']['b'] or obj.a.b to value; works for dicts or attribute objects."""
    if value is None:
        return
    cur = obj
    for key in path[:-1]:
        if isinstance(cur, dict):
            cur = cur.setdefault(key, {})
        else:
            cur = getattr(cur, key)
    last = path[-1]
    if isinstance(cur, dict):
        cur[last] = value
    else:
        setattr(cur, last, value)


def _get(args, name, default=None):
    return getattr(args, name, default)


def apply_overrides(cfg, args):
    """Apply argparse overrides into cfg (yaml dict or object). Missing args are ignored."""
    norm_cli = _get(args, "norm", None)
    norm = None if norm_cli in (None, "none") else norm_cli

    # input
    _set_nested(cfg, ["input", "path"], _get(args, "input_path"))

    dims = _get(args, "dims")
    if dims:
        _set_nested(cfg, ["input", "dims"], dims)

    _set_nested(cfg, ["input", "engine"], _get(args, "engine"))

    # output
    _set_nested(cfg, ["output", "path"], _get(args, "output_path"))
    _set_nested(cfg, ["output", "store"], _get(args, "store"))
    ow = _get(args, "overwrite")
    if ow is not None:
        _set_nested(cfg, ["output", "overwrite"], bool(ow))

    # compute
    _set_nested(cfg, ["compute", "mode"], _get(args, "mode"))
    scales = _get(args, "scales")
    if scales:
        _set_nested(cfg, ["compute", "scales"], _to_float_list(scales))

    levels = _get(args, "levels")
    if levels:
        _set_nested(cfg, ["compute", "levels"], _to_float_list(levels))

    if norm is not None or norm_cli == "none":
        _set_nested(cfg, ["compute", "norm"], norm)

    dx = _get(args, "dx")
    dy = _get(args, "dy")
    if dx is not None:
        _set_nested(cfg, ["compute", "dx"], float(dx))
    if dy is not None:
        _set_nested(cfg, ["compute", "dy"], float(dy))

    cum = _get(args, "cumulative")
    if cum is not None:
        _set_nested(cfg, ["compute", "cumulative"], bool(cum))

    _set_nested(cfg, ["compute", "transfer_form"], _get(args, "transfer_form"))

    _set_nested(cfg, ["compute", "horizontal_derivative"], _get(args, "horizontal_derivative"))

    pa = _get(args, "periodic_axes")
    if pa:
        _set_nested(cfg, ["compute", "periodic_axes"], [str(a) for a in pa])

    _set_nested(cfg, ["compute", "end_point"], _get(args, "end_point"))

    sp = _get(args, "shape_parameter")
    if sp is not None:
        _set_nested(cfg, ["compute", "shape_parameter"], float(sp))

    dc = _get(args, "divergence_correction")
    if dc is not None:
        _set_nested(cfg, ["compute", "divergence_correction"], bool(dc))

    pt = _get(args, "perturbation")
    if pt is not None:
        _set_nested(cfg, ["compute", "perturbation"], bool(pt))

    va = _get(args, "vertical_advection")
    if va is not None:
        _set_nested(cfg, ["compute", "vertical_advection"], bool(va))

    _set_nested(cfg, ["compute", "vertical_exchange"], _get(args, "vertical_exchange"))

    ic = _get(args, "increment_components")
    if ic:
        _set_nested(cfg, ["compute", "increment_components"], [str(c) for c in ic])

    for key in ("nyquist_cutoff", "include_k0"):
        val = _get(args, key)
        if val is not None:
            _set_nested(cfg, ["compute", key], bool(val))

    se = _get(args, "spectra_extension")
    if se is not None:
        _set_nested(cfg, ["compute", "spectra_extension"], str(se))

    es = _get(args, "energy_split")
    if es is not None:
        _set_nested(cfg, ["compute", "energy_split"], str(es))

    rd = _get(args, "reference_divergence")
    if rd is not None:
        _set_nested(cfg, ["compute", "reference_divergence"], str(rd))

    pr = _get(args, "precision")
    if pr is not None:
        _set_nested(cfg, ["compute", "precision"], str(pr))

    rs = _get(args, "rechunk_spatial")
    if rs is not None:
        _set_nested(cfg, ["compute", "rechunk_spatial"], bool(rs))

    cl = _get(args, "client")
    if cl is not None:
        _set_nested(cfg, ["compute", "client"], bool(cl))

    chs = _get(args, "chunk_size")
    if chs is not None:
        _set_nested(cfg, ["compute", "chunk_size"], float(chs))

    _set_nested(cfg, ["compute", "scheduler"], _get(args, "scheduler"))

    nw = _get(args, "n_workers")
    if nw is not None:
        _set_nested(cfg, ["compute", "n_workers"], int(nw))

    tpw = _get(args, "threads_per_worker")
    if tpw is not None:
        _set_nested(cfg, ["compute", "threads_per_worker"], int(tpw))

    # variables
    _set_nested(cfg, ["variables", "u"], _get(args, "var_u"))
    _set_nested(cfg, ["variables", "v"], _get(args, "var_v"))
    _set_nested(cfg, ["variables", "w"], _get(args, "var_w"))
    _set_nested(cfg, ["variables", "theta"], _get(args, "var_theta"))
    _set_nested(cfg, ["variables", "pressure"], _get(args, "var_pressure"))
    _set_nested(cfg, ["variables", "temperature"], _get(args, "var_temperature"))
    _set_nested(cfg, ["variables", "density"], _get(args, "var_density"))
    _set_nested(cfg, ["variables", "divergence"], _get(args, "var_divergence"))
    _set_nested(cfg, ["variables", "vorticity"], _get(args, "var_vorticity"))

    return cfg
