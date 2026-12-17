import argparse
import asyncio
import os
import resource
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import dask
import psutil
from dask.distributed import Client, LocalCluster, get_client

from .budget import compute_budget
from .cf_coords import get_spatial_dims
from .config import load_config, apply_overrides
from .inter_scale_transfers import inter_scale_kinetic_energy_transfer
from .io_utils import open_dataset, write_dataset

# Suppress Dask warnings about large graphs
warnings.filterwarnings(
    "ignore",
    message=r"Sending large graph of size .* MiB\.",
    category=UserWarning,
    module=r'distributed\.client'
)

# New constant for maximum file descriptors
_MAX_FILE_DESCRIPTORS = 8192
_MIN_WORKER_MEM_GB = 4.0  # Minimum memory per worker in GiB
_DEFAULT_THREADS_PER_WORKER = 4  # distributed mode without SLURM/explicit settings
_MIN_THREAD_MEM_GB = 0.5  # threads mode: memory floor per thread
_WORKSTATION_MEMORY_FRACTION = 0.85  # share of currently available memory used without SLURM


# --- Helper function definitions (omitted for brevity) ---
def _increase_fd_limit():
    """Attempts to increase the file descriptor limit for the current process."""
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft < _MAX_FILE_DESCRIPTORS:
            new_soft = min(hard, _MAX_FILE_DESCRIPTORS)
            resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, hard))
            print(f"[FD] Increased file descriptor limit from {soft} to {new_soft}.")
    except Exception as e:
        print(f"[FD] Warning: Could not increase FD limit: {e}")


def _detect_resources(cfg: Optional[Any] = None) -> Dict[str, Union[int, float, bool]]:
    """Detects allocated resources, prioritizing SLURM environment variables."""
    from .memory_manager import get_current_worker_count, _parse_slurm_memory

    # Thread/Worker Allocation
    # Use centralized logic from memory_manager (SLURM tasks, active client, else CPUs)
    n_workers = get_current_worker_count(verbose=False, total=False)

    # Workstation without client or SLURM: physical cores. Hyperthreads add memory but no
    # speed for the FFT-bound scale transfer (12-level benchmark, i7-14650HX:
    # 16 physical cores 17.0 s / 3.0 GB, 24 logical 18.3 s / 4.3 GB).
    if "SLURM_JOB_ID" not in os.environ:
        try:
            get_client()
        except ValueError:
            n_workers = psutil.cpu_count(logical=False) or n_workers

    # Determine threads per worker
    if "SLURM_CPUS_PER_TASK" in os.environ:
        n_threads = int(os.environ["SLURM_CPUS_PER_TASK"])
    else:
        # Default to 1 thread per worker for GIL-bound workloads
        n_threads = 1

    # Override with config if provided
    if cfg is not None:
        if getattr(cfg.compute, "n_workers", None) is not None:
            n_workers = cfg.compute.n_workers
        if getattr(cfg.compute, "threads_per_worker", None) is not None:
            n_threads = cfg.compute.threads_per_worker

    # Total Memory Allocation (in GiB)
    # Use centralized logic from memory_manager
    slurm_mem = _parse_slurm_memory()
    vm = psutil.virtual_memory()
    if slurm_mem is not None:
        total_mem_gb = slurm_mem
    else:
        # Fallback to system memory
        total_mem_gb = vm.total / (1024 ** 3)

    return {"n_workers": n_workers, "threads_per_worker": n_threads, "total_mem_gb": total_mem_gb,
            "available_mem_gb": vm.available / (1024 ** 3), "slurm_mem": slurm_mem is not None}


def auto_configure_dask(cfg: Optional[Any] = None) -> Tuple[int, int]:
    """HPC-aware configuration of Dask global settings and cluster parameters."""
    resources = _detect_resources(cfg)

    # --- Chunk Size Configuration ---
    # Only override Dask's default chunk size (usually 128MiB) if explicitly requested.
    # The previous heuristic (512MB/2048MB) was often too aggressive for 'auto' chunking.
    chunk_mb = getattr(cfg.compute, "chunk_size", None)

    dask_config = {
        "array.slicing.split_large_chunks": False,

        # Worker spilling ENABLED for stability
        "distributed.worker.memory.target": 0.65,  # Start garbage collection
        "distributed.worker.memory.spill": 0.85,  # Spilling to disk
        "distributed.worker.memory.pause": 0.95,  # Pause worker
        "distributed.worker.memory.terminate": 0.98,  # Kill worker

        # DAG fusion optimizations
        "optimization.fuse.ave-width": 24,
        "optimization.fuse.max-width": 256,
    }

    # Rechunk with plain tasks, not the distributed P2P shuffle: with 32 worker processes
    # the P2P rechunk in the scale-transfer graph hung indefinitely (> 20 min, idle workers);
    # with "tasks" the same run finishes in 53 s. An explicit environment setting wins.
    if "DASK_ARRAY__RECHUNK__METHOD" not in os.environ:
        dask_config["array.rechunk.method"] = "tasks"

    if chunk_mb:
        dask_config["array.chunk-size"] = f"{chunk_mb}MB"

    # --- Configure Dask Global Settings (Memory Discipline) ---
    dask.config.set(dask_config)

    return int(resources["n_workers"]), int(resources["threads_per_worker"])


def init_dask_client(cfg: Any, scheduler_address: Optional[str] = None) -> Client:
    """
    Create and return a Dask client with adaptive memory configuration.
    """
    # Set glibc memory trimming threshold to release memory back to OS more aggressively
    os.environ["MALLOC_TRIM_THRESHOLD_"] = "65536"

    # Ensure sufficient file descriptor limit
    _increase_fd_limit()

    # Scheduler type. None = automatic: "distributed" under SLURM (scales across nodes),
    # "threads" otherwise (single process: lowest memory, see README "Choosing a scheduler").
    scheduler = getattr(cfg.compute, "scheduler", None)
    if scheduler is None:
        scheduler = "distributed" if "SLURM_JOB_ID" in os.environ else "threads"

    if scheduler not in {"distributed", "threads"}:
        raise ValueError(f"Unknown scheduler type: {scheduler}. Use 'threads' or 'distributed'.")

    # Get initial SLURM/Local core count and total memory pool
    # Note: auto_configure_dask now handles config overrides via cfg
    num_workers_detected, threads_per_worker_detected = auto_configure_dask(cfg)

    # Set threading environment variables to avoid oversubscription
    # This is critical when using numpy/scipy with Dask
    for env_var in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
        os.environ[env_var] = str(threads_per_worker_detected)

    resources = _detect_resources(cfg)

    # Memory pool for the cluster.
    #  - SLURM: the allocation minus a reserve (4 GB or 10%) for the OS and scheduler.
    #  - Workstation: a large fraction of the memory that is *available now*, so that other
    #    applications are respected and swapping/OOM cannot be triggered by sbudget.
    if resources["slurm_mem"]:
        total_mem_gb = resources["total_mem_gb"]
        available_mem_gb = max(0.0, total_mem_gb - max(4.0, total_mem_gb * 0.10))
    else:
        available_mem_gb = resources["available_mem_gb"] * _WORKSTATION_MEMORY_FRACTION

    # Total threads requested (cores, or SLURM tasks x cpus-per-task, or config overrides)
    total_threads = max(1, num_workers_detected * threads_per_worker_detected)

    if scheduler == "distributed":
        # Distributed mode: several processes; each needs its own memory floor
        threads_per_worker = threads_per_worker_detected
        num_workers = num_workers_detected
        processes = True

        # Without SLURM or explicit settings, group the cores into workers of 4 threads:
        # measured fastest for scale_transfer and ~25% less memory than 1-thread workers.
        explicit = (getattr(cfg.compute, "n_workers", None) is not None
                    or getattr(cfg.compute, "threads_per_worker", None) is not None)
        if "SLURM_CPUS_PER_TASK" not in os.environ and not explicit:
            threads_per_worker = _DEFAULT_THREADS_PER_WORKER
            num_workers = max(1, -(-total_threads // threads_per_worker))

        num_workers = min(num_workers, int(available_mem_gb // _MIN_WORKER_MEM_GB))
    else:
        # Threads mode: one process using every core; memory is shared, so only a small
        # per-thread floor applies (the scale transfer needs ~0.1-0.5 GB per thread)
        threads_per_worker = min(total_threads, int(available_mem_gb // _MIN_THREAD_MEM_GB))
        num_workers = 1
        processes = False

    if num_workers < 1 or threads_per_worker < 1:
        raise MemoryError(f"Insufficient memory ({available_mem_gb:.2f} GB available) to start "
                          f"a worker ({_MIN_WORKER_MEM_GB} GB per process, "
                          f"{_MIN_THREAD_MEM_GB} GB per thread).")

    # Calculate the Actual Worker Memory Limit. Distributing the *available* memory among workers
    actual_worker_mem_gb = available_mem_gb / num_workers

    # Override Dask config with the calculated actual limit
    dask.config.set({"distributed.worker.memory.limit": f'{actual_worker_mem_gb:.2f}GB'})

    print(f"[budget] Auto-Dask → processes={num_workers}, threads={threads_per_worker}")
    print(f"[budget] Available Memory Pool: {available_mem_gb:.2f} GiB")
    print(f"[budget] Actual Worker Limit: {actual_worker_mem_gb:.2f} GiB (Maximized)")

    # Configure cluster and return the Dask client
    if scheduler == "distributed" and scheduler_address:
        return Client(scheduler_address)

    cluster = LocalCluster(
        n_workers=num_workers,
        threads_per_worker=threads_per_worker,
        processes=processes,
        memory_limit=f'{actual_worker_mem_gb:.2f}GB',
        dashboard_address=":8787"  # Always enable dashboard
    )
    client = Client(cluster)

    if processes:
        # Wait for all workers to be ready to avoid race conditions in resource detection
        print(f"[budget] Waiting for {num_workers} workers to register...")
        client.wait_for_workers(n_workers=num_workers)

    print(f"[budget] Dask cluster: workers={num_workers}, threads/worker={threads_per_worker}")

    return client


def _cmd_compute(args) -> None:
    cfg = load_config(args.config)
    cfg = apply_overrides(cfg, args)

    # ==============================================
    # INITIALIZE DASK CLIENT
    # ==============================================
    use_client = not (getattr(args, 'client') is False)

    if use_client:
        client = init_dask_client(cfg, scheduler_address=None)
        print(f"[sbudget] Dask Dashboard: {client.dashboard_link}")
        print(f"[sbudget] Using client: {client}")
    else:
        client = None
        print(f"[sbudget] Running without Dask client (local threads).")

    # -------------------------------------------------------------------
    # Open dataset with normalized variable/dimension names
    ds = open_dataset(cfg, verbose=False)

    # Normalize/alias modes (backward compatibility)
    _MODE_ALIASES = {"spectral": "spectral_budget", "physical": "scale_transfer"}

    mode_in = str(cfg.compute.mode).strip()
    mode = _MODE_ALIASES.get(mode_in, mode_in)
    if mode_in in _MODE_ALIASES:
        print(f"[sbudget] NOTE: mode '{mode_in}' is deprecated; use '{mode}'")

    print(f"[sbudget] RUNNING MODE: {mode}")

    # store start time for profiling
    start_time = time.monotonic()

    try:
        if mode == "spectral_budget":
            print("[sbudget] Starting spectral budget calculation...")
            out = compute_budget(ds, cfg)
            print("[sbudget] Constructed dask graph for spectral budget calculation")
        elif mode == "scale_transfer":
            print("[sbudget] Starting inter-scale transfer calculation...")

            # Extract kwargs for scale_increments and scale_transfer
            kwargs = {
                "scales": getattr(cfg.compute, "scales", None),
                "verbose": True,
                "p": getattr(cfg.compute, "shape_parameter", 1),
                "divergence_correction": bool(getattr(cfg.compute, "divergence_correction",
                                                      False)),
                "vertical_advection": bool(getattr(cfg.compute, "vertical_advection", False)),
                "vertical_exchange": getattr(cfg.compute, "vertical_exchange", None) or "symmetric",
                "increment_components": getattr(cfg.compute, "increment_components", None),
                "horizontal_derivative": getattr(cfg.compute, "horizontal_derivative", None) or "compact6",
                # the reader has already removed the level mean (see io_utils.open_dataset)
                "perturbation": False,
            }
            end_point = getattr(cfg.compute, "end_point", None) or "auto"
            resolved = ds.attrs.pop("sbudget_periodic_dims", None)
            if resolved is None:            # periodic axes not resolved by the reader
                kwargs.update(periodic_axes=getattr(cfg.compute, "periodic_axes", None),
                              end_point=end_point)
            else:                           # one period already, as the reader resolved it
                y_dim, x_dim = get_spatial_dims(ds)
                periodic = resolved.split(",") if resolved else []
                kwargs.update(
                    x_coord_boundary="periodic" if x_dim in periodic else "reflect",
                    y_coord_boundary="periodic" if y_dim in periodic else "reflect")
            # Compute scale-transfers
            out = inter_scale_kinetic_energy_transfer(ds, **kwargs)
            out.attrs["periodic_end_point"] = end_point
        else:
            raise ValueError(f"Unknown compute.mode='{cfg.compute.mode}'. "
                             f"Use 'spectral_budget' or 'scale_transfer'.")

        # Testing dry run: skip computation and I/O
        if getattr(args, 'dry_run', False):
            print("\n[budget] DRY RUN COMPLETE: Skipping Dask computation and I/O.")
            print(f"[budget] Graph for mode '{mode}' created successfully.")

            # Clean up the local cluster if created
            if client: client.close()
            return

        # Write output to disk. Up to here, computations are lazy
        write_dataset(out, cfg, client=client)

    except Exception:
        raise
    finally:
        # Clean up the local cluster if created
        if client:
            try:
                cluster = getattr(client, 'cluster', None)
                client.close()

                if cluster:
                    cluster.close()
            except (asyncio.CancelledError, Exception):
                pass  # Suppress shutdown noise

    # --- End Main Computation Block and Profiling ---
    end_time = time.monotonic()
    duration = end_time - start_time
    # Print the profiling information
    print(f"\n[sbudget] PROFILE: Total time elapsed: {duration:.2f} seconds")


def _add_bool_pair(p, name, dest, help_true, help_false):
    """Utility to create mutually exclusive tri-state boolean flags (True, False, None)."""
    g = p.add_mutually_exclusive_group()
    g.add_argument(f'--{name}', dest=dest, action='store_true', help=help_true)
    g.add_argument(f'--no-{name}', dest=dest, action='store_false', help=help_false)
    p.set_defaults(**{dest: None})


def _csv_or_list(s):
    # Accept "a,b,c" or space-separated "a b c"
    if s is None:
        return None
    if isinstance(s, (list, tuple)):
        return list(s)
    if "," in s:
        return [x.strip() for x in s.split(",") if x.strip()]
    return s.split()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="budget",
                                     description="Non-hydrostatic spectral energy budget")
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- compute ----
    p_compute = sub.add_parser(
        "compute",
        help="Compute spectral energy budget or scale-to-scale energy transfers"
    )
    p_compute.add_argument("config", type=Path, help="Path to YAML configuration file.")

    # Input
    p_compute.add_argument("--input-path", help="Path to input dataset (overrides YAML).")
    p_compute.add_argument("--dims", type=_csv_or_list,
                           help="Comma- or space-separated list of dimensions, e.g. 'z,lat,lon'.")
    p_compute.add_argument("--engine", choices=["h5netcdf", "netcdf4", "scipy"],
                           help="NetCDF engine to use when reading files.")

    # Output
    p_compute.add_argument("--output-path", help="Output file path (overrides YAML).")
    p_compute.add_argument("--store", choices=["netcdf", "zarr"],
                           help="Output format for results.")
    _add_bool_pair(p_compute, "overwrite", "overwrite",
                   "Overwrite existing output file.", "Do not overwrite existing output.")

    # Compute
    p_compute.add_argument("--mode", choices=["spectral_budget", "scale_transfer"],
                           help="Select computation mode: 'spectral_budget' or 'scale_transfer'.")
    p_compute.add_argument("--scales", type=_csv_or_list,
                           help="Target horizontal wavelengths in meters, e.g. '1000,5000,10000'.")
    p_compute.add_argument("--levels", type=_csv_or_list,
                           help="Vertical levels in dataset units, e.g. '1000,5000,10000'.")

    p_compute.add_argument("--norm", choices=["ortho", "none"],
                           help="FFT normalization (use 'none' to disable normalization).")
    p_compute.add_argument("--dx", type=float, help="Grid spacing in x-direction (meters).")
    p_compute.add_argument("--dy", type=float, help="Grid spacing in y-direction (meters).")
    p_compute.add_argument("--transfer-form", choices=["conservative", "flux"],
                           help="Formulation of the nonlinear spectral transfers: "
                                "'conservative' (default; skew-symmetric: sums to zero over "
                                "wavenumbers) or 'flux'.")
    p_compute.add_argument("--periodic-axes", type=_csv_or_list,
                           help="Horizontal axes on which the data are periodic: 'auto' "
                                "(default; detected from the jump between the last and first "
                                "points), 'x', 'x,y' or 'none'. Along them derivatives wrap "
                                "around and spectra are not detrended; repeated end points are "
                                "dropped (a global longitude always is periodic).")
    p_compute.add_argument("--end-point", choices=["auto", "drop", "keep"],
                           help="Points of a periodic axis that make up one period: 'auto' "
                                "(default; the last point is dropped if the seam test finds that "
                                "it repeats the first), 'drop' (the last point closes the period "
                                "and is dropped) or 'keep' (no point is dropped).")

    p_compute.add_argument("--shape-parameter", type=float,
                           help="Shape parameter p for the mollifier filter. Default is 1.")

    # user-exposed argument:
    p_compute.add_argument(
        "--chunk-size", type=float,
        help="Target per-chunk size in MB (approximate). Used for adaptive rechunking."
    )

    p_compute.add_argument(
        "--scheduler",
        choices=["threads", "distributed"],
        help="Execution backend for Dask computations."
    )

    p_compute.add_argument(
        "--n-workers", type=int,
        help="Number of Dask workers (overrides auto-detection)."
    )

    p_compute.add_argument(
        "--threads-per-worker", type=int,
        help="Number of threads per Dask worker (overrides auto-detection)."
    )

    _add_bool_pair(p_compute, "cumulative", "cumulative",
                   "Enable cumulative spectral sums.", "Disable cumulative spectral sums.")

    _add_bool_pair(p_compute, "nyquist-cutoff", "nyquist_cutoff",
                   "spectral_budget: isotropic bins stop at the Nyquist wavenumber of the "
                   "coarser axis (default).",
                   "spectral_budget: extend the bins to the corner of the grid, so that sums "
                   "over the output include every Fourier mode.")

    _add_bool_pair(p_compute, "include-k0", "include_k0",
                   "spectral_budget: add a first bin at wavenumber 0 (domain-mean mode); the "
                   "cumulative value there is the domain total of each term.",
                   "spectral_budget: no k = 0 bin (default; mf_* and lf0_* give the k = 0 "
                   "values of the interior and lateral terms).")

    p_compute.add_argument("--spectra-extension", choices=["taper", "none"],
                           help="spectral_budget energy spectra (hke, rke, dke, vke, ape) on "
                                "bounded axes: of the fields tapered (taper, default; DPSS) or "
                                "as they are (none). The budget terms are never tapered.")
    p_compute.add_argument("--precision", choices=["float64", "float32"],
                           help="Floating-point type of the fields: float64 (default; the budget "
                                "closes to double-precision round-off) or float32 (half the "
                                "memory).")
    p_compute.add_argument("--energy-split", choices=["helmholtz", "proxy"],
                           help="rke and dke: Fourier projection of the wind (helmholtz, "
                                "default; RKE + DKE = HKE in every mode) or spectra of "
                                "vorticity and divergence over 2 k^2 (proxy).")
    p_compute.add_argument("--reference-divergence", choices=["anelastic", "pseudo_incompressible"],
                           help="spectral_budget compressibility terms relative to the anelastic "
                                "divergence (anelastic, default) or the pseudo-incompressible "
                                "divergence (pseudo_incompressible: J_p = F_p d/dz ln rho, so "
                                "the vertical pressure work integrates to boundary fluxes, and "
                                "stratification terms strat_hke, strat_vke, strat_ape).")

    _add_bool_pair(p_compute, "rechunk-spatial", "rechunk_spatial",
                   "Force single spatial chunks for FFTs (recommended).",
                   "Skip spatial rechunking (faster, less stable for FFT).")

    p_compute.add_argument("--horizontal-derivative", choices=["fd2", "compact6"],
                           help="Horizontal derivatives: compact sixth order (compact6, default; uniform axes "
                                "with at least 7 points) or second order (fd2).")

    _add_bool_pair(p_compute, "divergence-correction", "divergence_correction",
                   "scale_transfer: subtract the dilatational exchange C_ell of horizontally "
                   "divergent flow (output energy_transfer_generalized).",
                   "scale_transfer: no divergence correction (default).")

    _add_bool_pair(p_compute, "vertical-advection", "vertical_advection",
                   "scale_transfer: add the vertical exchange V_ell of vertical advection "
                   "(output energy_transfer_generalized; needs w).",
                   "scale_transfer: no vertical-advection term (default).")

    p_compute.add_argument("--vertical-exchange", choices=["symmetric", "pointwise"],
                           help="scale_transfer: form of V_ell, pair-symmetric (symmetric, "
                                "default; zero for horizontally uniform w) or pointwise.")

    _add_bool_pair(p_compute, "perturbation", "perturbation",
                   "scale_transfer: remove the level-mean horizontal wind before computing "
                   "(transfer among perturbations; D_ell is unchanged, its corrections are not).",
                   "scale_transfer: use the full wind (default).")

    p_compute.add_argument("--increment-components", type=_csv_or_list,
                           help="scale_transfer: velocity components in the increments "
                                "(default 'u,v': HKE transfer; 'u,v,w' adds the VKE transfer).")

    _add_bool_pair(p_compute, "client", "client",
                   "Execute local cluster with active dask client (default).",
                   "Execute with local threads.")

    p_compute.add_argument("--dry-run", action="store_true",
                           help="Build Dask graph but skip final computation and I/O.")

    # Variable name overrides — added help for clarity
    var_help = "Override variable name in input dataset."
    p_compute.add_argument("--var-u", help=f"Zonal wind component. {var_help}")
    p_compute.add_argument("--var-v", help=f"Meridional wind component. {var_help}")
    p_compute.add_argument("--var-w", help=f"Vertical wind component. {var_help}")
    p_compute.add_argument("--var-theta", help=f"Potential temperature. {var_help}")
    p_compute.add_argument("--var-pressure", help=f"Atmospheric pressure. {var_help}")
    p_compute.add_argument("--var-density", help=f"Density of air. {var_help}")
    p_compute.add_argument("--var-temperature", help=f"Temperature of air. {var_help}")
    p_compute.add_argument("--var-divergence", help=f"horizontal divergence. {var_help}")
    p_compute.add_argument("--var-vorticity", help=f"Vertical component of "
                                                   f"relative vorticity. {var_help}")

    p_compute.set_defaults(func=_cmd_compute)

    args = parser.parse_args(argv)

    # optional echo of scheduler if present
    if hasattr(args, "scheduler") and args.scheduler:
        print(f"[sbudget] scheduler={args.scheduler}")

    args.func(args)


if __name__ == "__main__":
    main()
