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
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import xarray as xr
import zarr

import gcm_grid
from carra2_prepare import GREENLAND, latlon_window
from carra2_train import DEVICE, build_model, generate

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


@torch.no_grad()
def downscale(model, hgt, coarse, samples, tile, overlap, steps, batch, seed, amp):
    """Mean and standard deviation of `samples` downscaled fields for one month, in the model's units."""
    h_, w_ = coarse.shape
    places = [(r, c) for r in tiles(h_, tile, overlap) for c in tiles(w_, tile, overlap)]
    weight = taper(tile, overlap)
    norm = np.zeros((h_, w_), "float32")
    for r, c in places:
        norm[r:r + tile, c:c + tile] += weight
    total, squares = np.zeros((h_, w_)), np.zeros((h_, w_))
    hgt_t, coarse_t = torch.from_numpy(hgt), torch.from_numpy(coarse)
    torch.manual_seed(seed)
    for _ in range(samples):
        field = np.zeros((h_, w_), "float32")
        for k in range(0, len(places), batch):
            group = places[k:k + batch]
            h = torch.stack([hgt_t[r:r + tile, c:c + tile] for r, c in group])[:, None].to(DEVICE)
            x = torch.stack([coarse_t[r:r + tile, c:c + tile] for r, c in group])[:, None].to(DEVICE)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and DEVICE == "cuda"):
                out = generate(model, h, x, n_steps=steps).float().cpu().numpy()[:, 0]
            for (r, c), o in zip(group, out):
                field[r:r + tile, c:c + tile] += o * weight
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
    parser.add_argument("--batch", type=int, default=32, help="tiles per GPU pass")
    parser.add_argument("--ratio-limits", type=float, nargs=2, default=(0.2, 5.0), metavar=("LOW", "HIGH"),
                        help="with --mode delta: clip experiment / control to this range")
    parser.add_argument("--floor", type=float, default=0.05, help="with --mode delta: control below this (mm/day) gives ratio 1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--amp", action="store_true", help="bfloat16 on the GPU")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()
    start = time.time()

    # The model and its scaling
    saved = torch.load(args.model, map_location=DEVICE, weights_only=True)
    if saved.get("target", "pr") != "pr":
        raise SystemExit(f"{args.model} was trained on {saved['target']}, not monthly precipitation")
    model = build_model()
    model.load_state_dict(saved["model"])
    model.eval()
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
    for e in experiments:
        pr, _, month_source, path = gcm[e]
        months = [m for m in MONTHS if m in args.months]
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
            mean, sd = downscale(model, (hgt / hgt_factor).astype("float32"), (coarse / factor).astype("float32"),
                                 args.samples, tile, overlap, args.steps, args.batch, args.seed + m, args.amp)
            result["pr"][i] = np.maximum(mean * factor, 0)
            result["pr_sd"][i] = sd * factor
            print(f"  {e} month {m:2d}: GCM {np.nanmean(result['pr_gcm'][i]):.2f}, coarse input {coarse.mean():.2f}, "
                  f"downscaled {result['pr'][i].mean():.2f} +- {result['pr_sd'][i].mean():.2f}, "
                  f"CARRA2 {clim_fine[m - 1].mean():.2f} mm/day ({time.time() - start:.0f} s)", flush=True)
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
                   "grid": "CARRA2 2.5 km, oriented as carra2_data._orient", "created_by": "carra2_downscale_gcm.py"})
        path_out = out_dir / f"pr_{model_name}_{e}_{args.mode}.nc"
        ds.to_netcdf(path_out, encoding={k: {"zlib": True, "complevel": 4} for k in ds.data_vars})
        print(f"  wrote {path_out}", flush=True)


if __name__ == "__main__":
    main()
