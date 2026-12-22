"""
Downscale a GCM's monthly mean precipitation over Greenland to the 2.5 km
CARRA2 grid with a model trained on carra2_prepare.py --target pr.

    AWS_PROFILE=pism-cloud python carra2_downscale_gcm.py \\
        --model checkpoints/carra2_pr_cesm2.pt --data data/carra2_pr_cesm2.zarr \\
        --gcm s3://pism-cloud-data/kitp/kitp_forcing_raw/CESM2 --out-dir outputs/CESM2

writes one NetCDF file per experiment (each subfolder of --gcm with a pr_*.nc),
with 12 calendar months, January first:

    pr               mean of --samples downscaled fields, mm/day
    pr_sd            their standard deviation, a measure of the downscaling's spread
    pr_coarse_input  the coarse field the model was given
    pr_gcm           the GCM's own precipitation, interpolated bilinearly
    pr_carra2        CARRA2's own monthly climatology over the store's years, for reference

on (y, x) in CARRA2's polar stereographic projection, with a CF grid mapping,
so QGIS and GDAL put Greenland in place, north up.

Coarse input (--mode):

    delta  (default) CARRA2's coarse climatology for the month times the GCM's
           ratio experiment / --control, so the model sees CARRA2-like fields
           changed as the GCM changes them. The control itself gives CARRA2.
    raw    the GCM's own precipitation, biases and all.

Month order: these files' time labels and bounds are not to be trusted (CESM2's
begin in November, not December or January as they say), so each experiment's
months are read from its own 2 m temperature (gcm_grid.calendar_months) and
written to the output. A pr file without a tas file beside it falls back to its
time bounds, with a warning.

All experiments use the same noise, so differences between them come from the
GCM, not from the draw.

GPUs: every GPU the job can see is used (sbatch carra2_downscale_gcm.slurm asks
for a whole L40S node). Batches of --batch tiles are spread over them; the noise
is drawn on the CPU, so the result is the same for any number of GPUs.
"""

import argparse
import contextlib
import copy
import math
import queue
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import xarray as xr
import zarr
from tqdm import tqdm

import gcm_grid
from carra2_prepare import GREENLAND, latlon_window
from carra2_train import build_model, generate

MONTHS = np.arange(1, 13)


def read_gcm(folder, experiment, log=print):
    """(12, lat, lon) precipitation in mm/day, January first, the grid, and where the months came from."""
    pr_path = gcm_grid.glob(f"{folder}/{experiment}/pr_*.nc")
    if len(pr_path) != 1:
        raise SystemExit(f"expected one pr_*.nc in {folder}/{experiment}, found {len(pr_path)}")
    tas_path = gcm_grid.glob(f"{folder}/{experiment}/tas_*.nc")
    pr_ds = gcm_grid.open_nc(pr_path[0])
    tas_ds = gcm_grid.open_nc(tas_path[0]) if tas_path else None
    log(f"  {experiment}: {Path(pr_path[0]).name}")
    months, source = gcm_grid.calendar_months(pr_ds, tas_ds, log=lambda m: log(m))
    if sorted(months) != list(MONTHS):
        raise SystemExit(f"{experiment}: months {months} are not each calendar month once")
    pr = gcm_grid.to_mm_per_day(pr_ds["pr"]).transpose("time", "lat", "lon").values
    if pr_ds["lat"].values[0] > pr_ds["lat"].values[-1]:
        raise SystemExit(f"{experiment}: latitudes run north to south; flip them first")
    order = np.argsort(months)  # January first
    return pr[order].astype("float32"), gcm_grid.Grid(pr_ds), source, pr_path[0]


def tiles(n, tile, overlap):
    """Tile starts along one axis, the last flush with the end."""
    if n < tile:
        raise SystemExit(f"window of {n} cells is smaller than a tile of {tile}")
    starts = list(range(0, n - tile + 1, tile - overlap))
    if starts[-1] + tile < n:
        starts.append(n - tile)
    return starts


def taper(tile, overlap):
    """Blending weights for one tile: 1 inside, falling linearly towards its edges over the overlap."""
    ramp = np.minimum(np.arange(tile) + 1, np.arange(tile)[::-1] + 1) / (overlap + 1)
    w = np.minimum(ramp, 1).astype("float32")
    return np.outer(w, w)


class Devices:
    """One copy of the model per device, and threads that run tile batches on whichever is free.

    The ODE solver spends its time in GPU kernels, which release Python's GIL, so
    one thread per GPU keeps every GPU busy without separate processes.
    """

    def __init__(self, model, devices):
        self.free = queue.Queue()
        for d in devices:
            self.free.put(model if next(model.parameters()).device == d else copy.deepcopy(model).to(d))
        self.pool = ThreadPoolExecutor(max_workers=len(devices))

    def submit(self, fn, *args):
        """Run fn(model, *args) on the next free device."""
        def task():
            model = self.free.get()
            try:
                device = next(model.parameters()).device
                with torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext():
                    return fn(model, *args)
            finally:
                self.free.put(model)
        return self.pool.submit(task)


# CARRA2's grid, from the spatial_ref of the store carra2_prepare.py reads: polar
# stereographic on a sphere, true at the pole, 30 W pointing down from it. The
# store's x and y (carried into ours) are in this projection, false easting and
# northing included.
CARRA2_CRS = {
    "grid_mapping_name": "polar_stereographic",
    "latitude_of_projection_origin": 90.0,
    "standard_parallel": 90.0,
    "straight_vertical_longitude_from_pole": -30.0,
    "false_easting": 172840.374543307,
    "false_northing": 645049.059394855,
    "semi_major_axis": 6371229.0,
    "semi_minor_axis": 6371229.0,
    "longitude_of_prime_meridian": 0.0,
}


def georeference(ds):
    """Put a (row, col) dataset on the map: dimensions y and x, both increasing, and a CF grid mapping.

    carra2_data._orient leaves projected x along rows and y along columns, both
    decreasing, so a GIS reading rows as y shows the field turned by 90 degrees.
    """
    ds = ds.swap_dims({"row": "x", "col": "y"})
    ds = ds.transpose(..., "y", "x").sortby("x").sortby("y")
    crs = dict(CARRA2_CRS)
    try:  # QGIS and GDAL read the CF attributes; the WKT is for tools that want it
        import pyproj
        crs["crs_wkt"] = crs["spatial_ref"] = pyproj.CRS.from_cf(CARRA2_CRS).to_wkt()
    except ImportError:
        pass
    ds["polar_stereographic"] = ((), np.int32(0), crs)
    ds["x"].attrs.update(standard_name="projection_x_coordinate", long_name="x in the CARRA2 projection", axis="X")
    ds["y"].attrs.update(standard_name="projection_y_coordinate", long_name="y in the CARRA2 projection", axis="Y")
    for k, v in ds.data_vars.items():
        if {"x", "y"} <= set(v.dims):
            v.attrs["grid_mapping"] = "polar_stereographic"
    return ds.set_coords([k for k in ("lat", "lon") if k in ds])


@torch.no_grad()
def downscale(devices, hgt, coarse, samples, tile, overlap, steps, batch, seed, amp, bar=None):
    """Mean and standard deviation of `samples` downscaled fields for one month, in the model's units.

    Batches of tiles run on all of `devices` at once. Their starting noise is drawn
    on the CPU from `seed` in a fixed order, and the results are added up in that
    order, so the fields do not depend on how many GPUs there are. `bar`, a tqdm
    bar, advances by one for each batch of tiles.
    """
    h_, w_ = coarse.shape
    places = [(r, c) for r in tiles(h_, tile, overlap) for c in tiles(w_, tile, overlap)]
    groups = [places[k:k + batch] for k in range(0, len(places), batch)]
    weight = taper(tile, overlap)
    norm = np.zeros((h_, w_), "float32")
    for r, c in places:
        norm[r:r + tile, c:c + tile] += weight
    total, squares = np.zeros((h_, w_)), np.zeros((h_, w_))
    hgt_t, coarse_t = torch.from_numpy(hgt), torch.from_numpy(coarse)
    noise = torch.Generator().manual_seed(int(seed))  # seed may be a NumPy integer (the month)

    def run(model, group, x0):
        device = next(model.parameters()).device
        h = torch.stack([hgt_t[r:r + tile, c:c + tile] for r, c in group])[:, None].to(device)
        x = torch.stack([coarse_t[r:r + tile, c:c + tile] for r, c in group])[:, None].to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            return generate(model, h, x, n_steps=steps, noise=x0).float().cpu().numpy()[:, 0]

    for _ in range(samples):
        jobs = [devices.submit(run, g, torch.randn(len(g), 1, tile, tile, generator=noise)) for g in groups]
        field = np.zeros((h_, w_), "float32")
        for group, job in zip(groups, jobs):
            for (r, c), o in zip(group, job.result()):
                field[r:r + tile, c:c + tile] += o * weight
            if bar is not None:
                bar.update()
        field /= norm
        total += field
        squares += field.astype(float) ** 2
    mean = total / samples
    return mean, np.sqrt(np.maximum(squares / samples - mean ** 2, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="weights from carra2_train(_lightning).py trained on --data")
    parser.add_argument("--data", required=True, help="Zarr store from carra2_prepare.py --target pr")
    parser.add_argument("--gcm", required=True, help="GCM folder (local or s3://) with one subfolder per experiment")
    parser.add_argument("--experiments", nargs="+", help="default: every subfolder with a pr_*.nc")
    parser.add_argument("--control", default="pdSST-pdSIC", help="with --mode delta: the experiment ratios are taken to")
    parser.add_argument("--mode", choices=("delta", "raw"), default="delta")
    parser.add_argument("--months", type=int, nargs="+", default=list(MONTHS), help="calendar months to do (default: all)")
    parser.add_argument("--samples", type=int, default=8, help="downscaled fields per month")
    parser.add_argument("--steps", type=int, default=50, help="ODE steps per field")
    parser.add_argument("--tile", type=int, help="default: the tile the model was trained on")
    parser.add_argument("--overlap", type=int, help="cells shared by neighbouring tiles (default: a quarter tile)")
    parser.add_argument("--batch", type=int, default=32, help="tiles per pass on one GPU")
    parser.add_argument("--ratio-limits", type=float, nargs=2, default=(0.2, 5.0), metavar=("LOW", "HIGH"),
                        help="with --mode delta: clip experiment / control to this range")
    parser.add_argument("--floor", type=float, default=0.05, help="with --mode delta: control below this (mm/day) gives ratio 1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--amp", action="store_true", help="bfloat16 on the GPU")
    parser.add_argument("--cpu", action="store_true", help="run without a GPU (very slow; for tests)")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()
    start = time.time()
    # PyTorch falls back to the CPU when CUDA fails to start (on a Slurm node, e.g.
    # "CUDA unknown error"), and a run that takes minutes on a GPU then takes many
    # hours with no sign of trouble. Stop instead, unless the CPU is asked for.
    if not torch.cuda.is_available() and not args.cpu:
        raise SystemExit("no GPU visible to PyTorch (see any CUDA warning above); "
                         "check with nvidia-smi on the node, or pass --cpu to run without one")

    # The model and its scaling
    saved = torch.load(args.model, map_location="cpu", weights_only=True)
    if saved.get("target", "pr") != "pr":
        raise SystemExit(f"{args.model} was trained on {saved['target']}, not monthly precipitation")
    model = build_model("cpu")
    model.load_state_dict(saved["model"])
    model.eval()
    gpus = [torch.device("cuda", i) for i in range(torch.cuda.device_count())]
    devices = Devices(model, [torch.device("cpu")] if args.cpu else gpus)
    print(f"{'CPU' if args.cpu else f'{len(gpus)} GPU' + 's' * (len(gpus) != 1)}: "
          f"{'' if args.cpu else ', '.join(torch.cuda.get_device_name(g) for g in gpus)}", flush=True)
    factor, hgt_factor = saved["swe_factor"], saved["hgt_factor"]
    tile = args.tile or saved.get("tile", 64)
    overlap = args.overlap if args.overlap is not None else tile // 4

    # CARRA2: elevation, and the climatologies, on Greenland
    root = zarr.open_group(args.data, mode="r")
    if root.attrs.get("target") != "pr":
        raise SystemExit(f"{args.data} is not from carra2_prepare.py --target pr")
    lat_all, lon_all = root["lat"][:], root["lon"][:]
    r0, r1, c0, c1 = latlon_window(lat_all, lon_all, GREENLAND)
    window = np.s_[r0:r1, c0:c1]
    lat, lon, hgt = lat_all[window], lon_all[window], root["hgt"][window]
    with xr.open_zarr(args.data, consolidated=False) as ds:
        month_of = ds["month"].dt.month.values
        x, y = ds["x"].values[r0:r1], ds["y"].values[c0:c1]
    print(f"Greenland: rows {r0}-{r1}, columns {c0}-{c1} of {args.data} ({r1 - r0} x {c1 - c0} cells); "
          f"{tile}-cell tiles overlapping by {overlap}; {args.samples} samples of {args.steps} steps", flush=True)
    clim_coarse = np.stack([root["pr_coarse"].get_orthogonal_selection((np.flatnonzero(month_of == m), slice(r0, r1), slice(c0, c1))).mean(0)
                            for m in MONTHS]).astype("float32")
    clim_fine = np.stack([root["pr_month"].get_orthogonal_selection((np.flatnonzero(month_of == m), slice(r0, r1), slice(c0, c1))).mean(0)
                          for m in MONTHS]).astype("float32")

    # The GCM
    experiments = args.experiments or sorted({Path(p).parent.name for p in gcm_grid.glob(f"{args.gcm}/*/pr_*.nc")})
    print(f"{args.gcm}: {', '.join(experiments)}", flush=True)
    gcm = {e: read_gcm(args.gcm, e) for e in sorted(set(experiments) | ({args.control} if args.mode == "delta" else set()))}
    grid = next(iter(gcm.values()))[1]
    trained_on = tuple(root.attrs.get("gcm_grid_shape", ()))
    if trained_on and trained_on != grid.shape:
        print(f"WARNING: {args.data} made its coarse input on a {trained_on} grid, but the GCM's is {grid.shape}", flush=True)
    to_fine = gcm_grid.Interpolator(grid, lat, lon)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_name = Path(args.gcm.rstrip("/")).name
    months = [m for m in MONTHS if m in args.months]
    # One bar over the whole run: a step is one batch of tiles through the ODE solver.
    n_tiles = len(tiles(r1 - r0, tile, overlap)) * len(tiles(c1 - c0, tile, overlap))
    per_month = args.samples * math.ceil(n_tiles / args.batch)
    # In a Slurm log (not a terminal) redraw once a minute, not ten times a second.
    bar = tqdm(total=len(experiments) * len(months) * per_month, unit="batch", dynamic_ncols=True,
               mininterval=0.1 if sys.stderr.isatty() else 60, desc=f"{n_tiles} tiles x {args.samples} samples")
    for e in experiments:
        pr, _, month_source, path = gcm[e]
        result = {k: np.full((len(months), r1 - r0, c1 - c0), np.nan, "float32")
                  for k in ("pr", "pr_sd", "pr_coarse_input", "pr_gcm")}
        for i, m in enumerate(months):
            gcm_month = pr[m - 1]
            result["pr_gcm"][i] = to_fine(gcm_month)
            if args.mode == "delta":
                control = gcm[args.control][0][m - 1]
                ratio = np.where(control > args.floor, gcm_month / np.maximum(control, args.floor), 1.0)
                coarse = clim_coarse[m - 1] * to_fine(np.clip(ratio, *args.ratio_limits))
            else:
                coarse = result["pr_gcm"][i]
            result["pr_coarse_input"][i] = coarse
            mean, sd = downscale(devices, (hgt / hgt_factor).astype("float32"), (coarse / factor).astype("float32"),
                                 args.samples, tile, overlap, args.steps, args.batch, args.seed + m, args.amp, bar)
            result["pr"][i] = np.maximum(mean * factor, 0)
            result["pr_sd"][i] = sd * factor
            bar.write(f"  {e} month {m:2d}: GCM {np.nanmean(result['pr_gcm'][i]):.2f}, coarse input {coarse.mean():.2f}, "
                  f"downscaled {result['pr'][i].mean():.2f} +- {result['pr_sd'][i].mean():.2f}, "
                  f"CARRA2 {clim_fine[m - 1].mean():.2f} mm/day ({time.time() - start:.0f} s)")
        units = {"units": "mm day-1"}
        ds = xr.Dataset(
            {"pr": (("month", "row", "col"), result["pr"], {**units, "long_name": "downscaled monthly mean precipitation"}),
             "pr_sd": (("month", "row", "col"), result["pr_sd"], {**units, "long_name": f"standard deviation of {args.samples} downscaled samples"}),
             "pr_coarse_input": (("month", "row", "col"), result["pr_coarse_input"], {**units, "long_name": "coarse input given to the model"}),
             "pr_gcm": (("month", "row", "col"), result["pr_gcm"], {**units, "long_name": f"{model_name} precipitation, bilinear"}),
             "pr_carra2": (("month", "row", "col"), clim_fine[np.array(months) - 1], {**units, "long_name": "CARRA2 monthly climatology over the store's years"}),
             "hgt": (("row", "col"), hgt, {"units": "m"}),
             "lat": (("row", "col"), lat, {"units": "degrees_north"}),
             "lon": (("row", "col"), lon, {"units": "degrees_east"})},
            coords={"month": ("month", np.array(months), {"long_name": "calendar month"}),
                    "x": ("row", x, {"units": "m"}), "y": ("col", y, {"units": "m"})},
            attrs={"gcm": model_name, "experiment": e, "gcm_file": str(path), "months_from": month_source,
                   "mode": args.mode, **({"control": args.control, "ratio_limits": list(args.ratio_limits)} if args.mode == "delta" else {}),
                   "model": args.model, "data": args.data, "carra2_years": root.attrs.get("years", []),
                   "samples": args.samples, "steps": args.steps, "tile": tile, "overlap": overlap, "seed": args.seed,
                   "grid": "CARRA2 2.5 km, polar stereographic (see polar_stereographic)", "created_by": "carra2_downscale_gcm.py",
                   "Conventions": "CF-1.8"})
        ds = georeference(ds)
        path_out = out_dir / f"pr_{model_name}_{e}_{args.mode}.nc"
        ds.to_netcdf(path_out, encoding={**{k: {"zlib": True, "complevel": 4} for k in ds.data_vars if ds[k].ndim},
                                         **{k: {"_FillValue": None} for k in ("x", "y", "lat", "lon")}})
        bar.write(f"  wrote {path_out}")
    bar.close()


if __name__ == "__main__":
    main()
