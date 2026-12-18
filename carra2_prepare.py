"""
Prepare CARRA2 training data: read the daily fields from the Icechunk
repository (on S3 or local disk) and write them with elevation to a local Zarr
store, either as maxima of 3-day snowfall or as monthly mean precipitation.

    AWS_PROFILE=pism-cloud python carra2_prepare.py data/carra2.zarr
    python carra2_prepare.py data/carra2_alaska.zarr --window alaska --years 2008 2009

Monthly mean precipitation for downscaling a GCM (--target pr), with the coarse
input made on that GCM's own grid (see gcm_grid.py and carra2_downscale_gcm.py):

    AWS_PROFILE=pism-cloud python carra2_prepare.py data/carra2_pr_cesm2.zarr --target pr \
        --repository ~/storstrommen/terra/s4f-data/carra2.icechunk \
        --gcm-grid s3://pism-cloud-data/kitp/kitp_forcing_raw/CESM2/orog_fx_CESM2_pdSST-pdSIC_r101i1p1f1_gn.nc

Snowfall is CARRA2's daily solid precipitation (``daily/titspf``), precipitation
its daily total (``daily/tp``) and elevation its orography (``static/orog``, or
``daily/orog`` where an ingest put it), all read from the repository. Until they are
there, ``--ramp`` estimates snowfall from total precipitation and 2 m
temperature, and ``--orography`` reads a CDS orography file instead.

The repository is read at one snapshot (the tip of main unless --snapshot is
given), which is recorded in the output, so a store always names the data it
came from.

The grid is done in square tiles of --block cells, --workers at a time. Each
tile streams through the days a stored time chunk at a time and keeps only the
running monthly maxima, so a worker needs well under 1 GB whatever the years.

The output is oriented as carra2_data._orient (over Alaska north is roughly up
and east right), chunked one month by 128 x 128 cells for random tiles:

    sx3_month (month, row, col)  --target sx3: monthly maxima of 3-day snowfall, mm w.e.
    sx3_year  (year, row, col)   --target sx3: annual maxima
    pr_month  (month, row, col)  --target pr: monthly mean precipitation, mm/day, all 12 months
    pr_coarse (month, row, col)  --target pr: pr_month as the GCM of --gcm-grid sees it
                                 (means over its cells, interpolated back bilinearly)
    hgt, lat, lon (row, col)     elevation in m, latitude, longitude
    x (row), y (col)             projected coordinates of each row and column

--window greenland is the box around Greenland (59-84 N, 75-10 W); the model
then trains on Greenland only. The whole domain gives it more to learn from.
"""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr

from carra2_data import ALASKA_ORIGIN, snow_fraction
from gcm_grid import Coarsener, Grid, Interpolator, gcm_like

REPOSITORY = "s3://pism-cloud-data/glacier/input/s4f/climate/carra2.icechunk"
REGION = "us-west-2"
SNOWFALL = "daily/titspf"
OROGRAPHY = ("static/orog", "daily/orog")  # the first one present
CHUNK = 128
# Rows and columns of the southern Alaska window, in the oriented domain; Greenland's is found from lat and lon.
WINDOWS = {"domain": None, "alaska": (ALASKA_ORIGIN[0], ALASKA_ORIGIN[0] + 548, ALASKA_ORIGIN[1], ALASKA_ORIGIN[1] + 667),
           "greenland": "greenland"}
GREENLAND = (59.0, 84.0, -75.0, -10.0)  # lat min, lat max, lon min, lon max


def latlon_window(lat, lon, box=GREENLAND):
    """Rows and columns (r0, r1, c0, c1) bounding the oriented cells inside a lat-lon box, on 128-cell lines."""
    inside = (lat >= box[0]) & (lat <= box[1]) & (lon >= box[2]) & (lon <= box[3])
    rows, cols = np.flatnonzero(inside.any(1)), np.flatnonzero(inside.any(0))
    down = lambda v: v - v % CHUNK
    up = lambda v, n: min(v + (-v) % CHUNK, n)
    return down(rows[0]), up(rows[-1] + 1, lat.shape[0]), down(cols[0]), up(cols[-1] + 1, lat.shape[1])


def open_session(repository, snapshot=None):
    """A read-only session of a repository on S3 (s3://bucket/prefix) or on local disk."""
    import icechunk

    if repository.startswith("s3://"):
        bucket, _, prefix = repository[5:].partition("/")
        storage = icechunk.s3_storage(bucket=bucket, prefix=prefix, region=REGION, from_env=True)
    else:
        storage = icechunk.local_filesystem_storage(os.path.expanduser(repository))
    repo = icechunk.Repository.open(storage)
    return repo.readonly_session(snapshot_id=snapshot) if snapshot else repo.readonly_session("main")


def orient(a):
    """carra2_data._orient without the cast: (..., y, x) to (..., row, col) with rows along x reversed."""
    return a.swapaxes(-1, -2)[..., ::-1, ::-1]


class Source:
    """Daily snowfall (or with variable="tp", precipitation) from the repository, a block of days and cells at a time."""

    def __init__(self, session, years, ramp, variable=None):
        import zarr

        self.group = zarr.open_group(session.store, path="daily", mode="r")
        name = variable or SNOWFALL.split("/")[1]
        self.names = ["tp", "t2m"] if ramp and not variable else [name]
        if self.names == [name] and name not in self.group:
            raise SystemExit(f"no daily/{name} in the repository yet; ingest it"
                             + ("" if variable else ", or estimate snowfall with --ramp"))
        have = sorted(set.intersection(*[set(self.group[n].attrs.get("years", [])) for n in self.names]))
        self.years = sorted(years or have)
        missing = sorted(set(self.years) - set(have))
        if missing:
            raise SystemExit(f"years {missing} are not in the repository's {self.names} (it has {have})")
        self.have, self.ramp = have, ramp
        self.source = (f"daily/{variable}" if variable else
                       f"tp * ramp(t2m), all snow below {ramp[0]} C and all rain above {ramp[1]} C" if ramp
                       else SNOWFALL)
        units = self.group["time"].attrs["units"]
        start = np.datetime64(pd.Timestamp(units.split("since", 1)[1].strip()).date())
        self.days = start + self.group["time"][:].astype("timedelta64[D]")
        self.size = self.group[self.names[0]].shape[-1]
        self.time_chunk = self.group[self.names[0]].chunks[0]
        # Days to read, from two days before the first year, split where the stored time chunks split.
        first = max(int(np.searchsorted(self.days, np.datetime64(f"{self.years[0]}-01-01"))) - 2, 0)
        last = int(np.searchsorted(self.days, np.datetime64(f"{self.years[-1] + 1}-01-01")))
        cuts = range(first - first % self.time_chunk + self.time_chunk, last, self.time_chunk)
        bounds = [first, *cuts, last]
        self.spans = list(zip(bounds[:-1], bounds[1:]))

    def read(self, t0, t1, ys, xs):
        """Snowfall in mm w.e. for days t0:t1 on rows ys and columns xs, NaN on days of years not ingested."""
        if self.ramp and len(self.names) == 2:
            tp, t2m = (self.group[n][t0:t1, ys, xs] for n in self.names)
            snow = tp * snow_fraction(t2m - 273.15, *self.ramp)
        else:
            snow = self.group[self.names[0]][t0:t1, ys, xs]
        absent = ~np.isin(self.days[t0:t1].astype("datetime64[Y]").astype(int) + 1970, self.have)
        snow[absent] = np.nan
        return snow.astype("float32")


def monthly_maxima(source, months, ys, xs):
    """Monthly maxima of 3-day snowfall on one block, as (month, y, x); NaN where no complete window fell."""
    out = np.full((len(months), ys.stop - ys.start, xs.stop - xs.start), np.nan, "float32")
    index = {m: i for i, m in enumerate(months)}
    tail_days, tail = None, None
    for t0, t1 in source.spans:
        days, snow = source.days[t0:t1], source.read(t0, t1, ys, xs)
        if tail is not None:
            days, snow = np.concatenate([tail_days, days]), np.concatenate([tail, snow])
        sum3 = snow[2:] + snow[1:-1] + snow[:-2]  # NaN wherever a window touches a missing day
        ok = (days[2:] - days[:-2]) == np.timedelta64(2, "D")
        for m in np.unique(days[2:].astype("datetime64[M]")[ok]):
            if m in index:
                pick = ok & (days[2:].astype("datetime64[M]") == m)
                out[index[m]] = np.fmax(out[index[m]], np.fmax.reduce(sum3[pick], axis=0))  # fmax skips NaN
        tail_days, tail = days[-2:], snow[-2:]
    return out


def monthly_means(source, months, ys, xs):
    """Monthly mean of the daily values on one block, as (month, y, x), in units per day; NaN where no day fell."""
    index = {m: i for i, m in enumerate(months)}
    total = np.zeros((len(months), ys.stop - ys.start, xs.stop - xs.start))
    count = np.zeros_like(total)
    for t0, t1 in source.spans:
        days, values = source.days[t0:t1], source.read(t0, t1, ys, xs)
        month_of = days.astype("datetime64[M]")
        for m in np.unique(month_of):
            if m in index:
                v = values[month_of == m]
                ok = np.isfinite(v)
                total[index[m]] += np.where(ok, v, 0).sum(0)
                count[index[m]] += ok.sum(0)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan).astype("float32")


def static_fields(session, orography):
    """Orography, latitude and longitude as (y, x) arrays, projected x and y, and where the orography came from."""
    import zarr

    daily = zarr.open_group(session.store, path="daily", mode="r")
    lat, lon = daily["latitude"][:], (daily["longitude"][:] + 180) % 360 - 180
    if orography:
        with xr.open_dataset(orography) as ds:
            hgt = ds.orog.squeeze(drop=True).values
    else:
        root = zarr.open_group(session.store, mode="r")
        found = [p for p in OROGRAPHY if p.split("/")[0] in root and p.split("/")[1] in root[p.split("/")[0]]]
        if not found:
            raise SystemExit(f"no {' or '.join(OROGRAPHY)} in the repository yet; add it, or read a CDS file with --orography")
        group_name, name = found[0].split("/")
        hgt = root[group_name][name][:]
        orography = found[0]
    xy = daily["x"][:], daily["y"][:]
    return hgt, lat, lon, xy, orography


def prepare(out, repository=REPOSITORY, snapshot=None, years=None, window="domain", ramp=None, orography=None,
            workers=8, block=512, target="sx3", gcm_grid=None):
    import dask.array as da
    import zarr

    start = time.time()
    session = open_session(repository, snapshot)
    source = Source(session, years, ramp, variable="tp" if target == "pr" else None)
    years = source.years
    months = [m for y in years for m in np.arange(f"{y}-01", f"{y + 1}-01", dtype="datetime64[M]")]
    hgt, lat, lon, (x, y), orography = static_fields(session, orography)
    n = source.size
    if WINDOWS[window] == "greenland":
        r0, r1, c0, c1 = latlon_window(orient(lat), orient(lon))
    else:
        r0, r1, c0, c1 = WINDOWS[window] or (0, n, 0, n)
    rows, cols = r1 - r0, c1 - c0

    # Layout: metadata, coordinates and the static fields first; the fields are filled block by block.
    empty = lambda *shape: da.full(shape, np.nan, dtype="float32", chunks=(1, CHUNK, CHUNK))
    crop = lambda a: orient(a)[r0:r1, c0:c1].astype("float32")
    if target == "pr":
        grid = Grid.from_file(gcm_grid)
        variables = {
            "pr_month": (("month", "row", "col"), empty(len(months), rows, cols),
                         {"units": "mm day-1", "long_name": "monthly mean precipitation"}),
            "pr_coarse": (("month", "row", "col"), empty(len(months), rows, cols),
                          {"units": "mm day-1", "long_name": "pr_month averaged over GCM cells, interpolated back",
                           "gcm_grid": str(gcm_grid), "gcm_grid_shape": list(grid.shape)})}
    else:
        variables = {
            "sx3_month": (("month", "row", "col"), empty(len(months), rows, cols),
                          {"units": "kg m-2", "long_name": "monthly maximum of 3-day snowfall"}),
            "sx3_year": (("year", "row", "col"), empty(len(years), rows, cols),
                         {"units": "kg m-2", "long_name": "annual maximum of 3-day snowfall"})}
    fields = xr.Dataset(
        {**variables,
         "hgt": (("row", "col"), crop(hgt), {"units": "m", "long_name": "orography"}),
         "lat": (("row", "col"), crop(lat), {"units": "degrees_north"}),
         "lon": (("row", "col"), crop(lon), {"units": "degrees_east"})},
        coords={"month": np.array(months, "datetime64[ns]"),
                **({} if target == "pr" else {"year": np.array([f"{y}-01-01" for y in years], "datetime64[ns]")}),
                "x": ("row", x[::-1][r0:r1]), "y": ("col", y[::-1][c0:c1])},
        attrs={"source_repository": str(repository), "source_snapshot": session.snapshot_id,
               "target": target, ("precipitation" if target == "pr" else "snowfall"): source.source,
               "orography": str(orography), "years": [int(v) for v in years], "window": window,
               "window_rows_cols": [int(r0), int(r1), int(c0), int(c1)],
               **({"gcm_grid": str(gcm_grid), "gcm_grid_shape": list(grid.shape)} if target == "pr" else {}),
               "alaska_origin": list(ALASKA_ORIGIN) if window == "domain" else [0, 0],
               "orientation": "carra2_data._orient: rows run along x reversed, columns along y reversed",
               "created_by": "carra2_prepare.py"})
    for name in ("hgt", "lat", "lon"):
        fields[name] = fields[name].chunk({"row": CHUNK, "col": CHUNK})
    fields.to_zarr(out, mode="w", consolidated=False, zarr_format=3, compute=False)
    fields[["hgt", "lat", "lon"]].to_zarr(out, mode="r+", consolidated=False, zarr_format=3)
    store = zarr.open_group(out, mode="r+")

    # Blocks start on multiples of the output chunk, so no two workers write the same chunk.
    blocks = [(a, min(a + block, rows), b, min(b + block, cols))
              for a in range(0, rows, block) for b in range(0, cols, block)]

    def work(bounds):
        a, a1, b, b1 = bounds
        # Oriented rows r0+a .. r0+a1 are file columns (x) n-(r0+a1) .. n-(r0+a); columns likewise in y.
        xs, ys = slice(n - (r0 + a1), n - (r0 + a)), slice(n - (c0 + b1), n - (c0 + b))
        if target == "pr":
            store["pr_month"][:, a:a1, b:b1] = orient(monthly_means(source, months, ys, xs))
            return
        monthly = orient(monthly_maxima(source, months, ys, xs))
        store["sx3_month"][:, a:a1, b:b1] = monthly
        store["sx3_year"][:, a:a1, b:b1] = np.fmax.reduce(monthly.reshape(len(years), 12, *monthly.shape[1:]), axis=1)

    with ThreadPoolExecutor(workers) as pool:
        for done, _ in enumerate(pool.map(work, blocks), 1):
            if done % max(1, len(blocks) // 20) == 0 or done == len(blocks):
                print(f"  {done}/{len(blocks)} blocks, {time.time() - start:.0f} s", flush=True)

    if target == "pr":
        # The GCM's view of each month needs the whole window at once: a GCM cell spans blocks.
        clat, clon = crop(lat), crop(lon)
        coarsen, back = Coarsener(grid, clat, clon), Interpolator(grid, clat, clon)
        print(f"  coarse input on the {grid.describe()} grid of {gcm_grid}", flush=True)

        def coarse(i):
            store["pr_coarse"][i] = gcm_like(store["pr_month"][i], coarsen, back)

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(coarse, range(len(months))))
    print(f"{out}: {len(months)} months, {len(years)} years, {rows} x {cols} cells, "
          f"snapshot {session.snapshot_id}, {time.time() - start:.0f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", help="local Zarr store to write, e.g. data/carra2.zarr")
    parser.add_argument("--repository", default=REPOSITORY, help="s3://bucket/prefix or a local folder")
    parser.add_argument("--snapshot", help="snapshot id (default: the tip of main)")
    parser.add_argument("--years", type=int, nargs="+", help="default: every year in the repository")
    parser.add_argument("--window", choices=WINDOWS, default="domain")
    parser.add_argument("--ramp", type=float, nargs=2, metavar=("T_SNOW", "T_RAIN"),
                        help="estimate snowfall from tp and t2m, e.g. -2.5 4.5, instead of reading it")
    parser.add_argument("--orography", help="CDS orography file, instead of the repository's")
    parser.add_argument("--workers", type=int, default=8, help="blocks done at once")
    parser.add_argument("--block", type=int, default=512, help="block side in cells, a multiple of 128")
    parser.add_argument("--target", choices=("sx3", "pr"), default="sx3",
                        help="sx3: maxima of 3-day snowfall; pr: monthly mean precipitation (needs --gcm-grid)")
    parser.add_argument("--gcm-grid", help="with --target pr: any file on the GCM's lat-lon grid, local or s3://")
    args = parser.parse_args()
    if args.block % CHUNK:
        parser.error(f"--block must be a multiple of {CHUNK}")
    if args.target == "pr" and not args.gcm_grid:
        parser.error("--target pr needs --gcm-grid")
    prepare(args.out, args.repository, args.snapshot, args.years, args.window, args.ramp, args.orography,
            args.workers, args.block, args.target, args.gcm_grid)


if __name__ == "__main__":
    main()
