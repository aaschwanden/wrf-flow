"""
Prepare CARRA2 snowfall maxima for training: read the daily fields from the
Icechunk repository on S3, take monthly and annual maxima of 3-day snowfall,
and write them with elevation to a local Zarr store.

    AWS_PROFILE=pism-cloud python carra2_prepare.py data/carra2.zarr
    python carra2_prepare.py data/carra2_alaska.zarr --window alaska --years 2008 2009

Snowfall is CARRA2's daily solid precipitation (``daily/titspf``) and elevation
its orography (``static/orog``), both read from the repository. Until they are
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

    sx3_month (month, row, col)  monthly maxima of 3-day snowfall, mm w.e.
    sx3_year  (year, row, col)   annual maxima
    hgt, lat, lon (row, col)     elevation in m, latitude, longitude
    x (row), y (col)             projected coordinates of each row and column
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr

from carra2_data import ALASKA_ORIGIN, snow_fraction

REPOSITORY = "s3://pism-cloud-data/glacier/input/s4f/climate/carra2.icechunk"
REGION = "us-west-2"
SNOWFALL = "daily/titspf"
OROGRAPHY = "static/orog"
CHUNK = 128
# Rows and columns of the southern Alaska window, in the oriented domain.
WINDOWS = {"domain": None, "alaska": (ALASKA_ORIGIN[0], ALASKA_ORIGIN[0] + 548, ALASKA_ORIGIN[1], ALASKA_ORIGIN[1] + 667)}


def open_session(repository, snapshot=None):
    """A read-only session of a repository on S3 (s3://bucket/prefix) or on local disk."""
    import icechunk

    if repository.startswith("s3://"):
        bucket, _, prefix = repository[5:].partition("/")
        storage = icechunk.s3_storage(bucket=bucket, prefix=prefix, region=REGION, from_env=True)
    else:
        storage = icechunk.local_filesystem_storage(repository)
    repo = icechunk.Repository.open(storage)
    return repo.readonly_session(snapshot_id=snapshot) if snapshot else repo.readonly_session("main")


def orient(a):
    """carra2_data._orient without the cast: (..., y, x) to (..., row, col) with rows along x reversed."""
    return a.swapaxes(-1, -2)[..., ::-1, ::-1]


class Source:
    """Daily snowfall from the repository, read a block of days and cells at a time."""

    def __init__(self, session, years, ramp):
        import zarr

        self.group = zarr.open_group(session.store, path="daily", mode="r")
        name = SNOWFALL.split("/")[1]
        self.names = ["tp", "t2m"] if ramp else [name]
        if not ramp and name not in self.group:
            raise SystemExit(f"no {SNOWFALL} in the repository yet; ingest it, or estimate snowfall with --ramp")
        have = sorted(set.intersection(*[set(self.group[n].attrs.get("years", [])) for n in self.names]))
        self.years = sorted(years or have)
        missing = sorted(set(self.years) - set(have))
        if missing:
            raise SystemExit(f"years {missing} are not in the repository's {self.names} (it has {have})")
        self.have, self.ramp = have, ramp
        self.source = (f"tp * ramp(t2m), all snow below {ramp[0]} C and all rain above {ramp[1]} C" if ramp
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
        if self.ramp:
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


def static_fields(session, orography):
    """Orography, latitude and longitude as (y, x) arrays."""
    import zarr

    daily = zarr.open_group(session.store, path="daily", mode="r")
    lat, lon = daily["latitude"][:], (daily["longitude"][:] + 180) % 360 - 180
    if orography:
        with xr.open_dataset(orography) as ds:
            hgt = ds.orog.squeeze(drop=True).values
    else:
        group_name, name = OROGRAPHY.split("/")
        root = zarr.open_group(session.store, mode="r")
        if group_name not in root or name not in root[group_name]:
            raise SystemExit(f"no {OROGRAPHY} in the repository yet; add it, or read a CDS file with --orography")
        hgt = root[group_name][name][:]
    xy = daily["x"][:], daily["y"][:]
    return hgt, lat, lon, xy


def prepare(out, repository=REPOSITORY, snapshot=None, years=None, window="domain", ramp=None, orography=None,
            workers=8, block=512):
    import dask.array as da
    import zarr

    start = time.time()
    session = open_session(repository, snapshot)
    source = Source(session, years, ramp)
    years = source.years
    months = [m for y in years for m in np.arange(f"{y}-01", f"{y + 1}-01", dtype="datetime64[M]")]
    hgt, lat, lon, (x, y) = static_fields(session, orography)
    n = source.size
    r0, r1, c0, c1 = WINDOWS[window] or (0, n, 0, n)
    rows, cols = r1 - r0, c1 - c0

    # Layout: metadata, coordinates and the static fields first; the maxima are filled block by block.
    empty = lambda *shape: da.full(shape, np.nan, dtype="float32", chunks=(1, CHUNK, CHUNK))
    crop = lambda a: orient(a)[r0:r1, c0:c1].astype("float32")
    fields = xr.Dataset(
        {"sx3_month": (("month", "row", "col"), empty(len(months), rows, cols),
                       {"units": "kg m-2", "long_name": "monthly maximum of 3-day snowfall"}),
         "sx3_year": (("year", "row", "col"), empty(len(years), rows, cols),
                      {"units": "kg m-2", "long_name": "annual maximum of 3-day snowfall"}),
         "hgt": (("row", "col"), crop(hgt), {"units": "m", "long_name": "orography"}),
         "lat": (("row", "col"), crop(lat), {"units": "degrees_north"}),
         "lon": (("row", "col"), crop(lon), {"units": "degrees_east"})},
        coords={"month": np.array(months, "datetime64[ns]"),
                "year": np.array([f"{y}-01-01" for y in years], "datetime64[ns]"),
                "x": ("row", x[::-1][r0:r1]), "y": ("col", y[::-1][c0:c1])},
        attrs={"source_repository": repository, "source_snapshot": session.snapshot_id, "snowfall": source.source,
               "orography": orography or OROGRAPHY, "years": [int(v) for v in years], "window": window,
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
        monthly = orient(monthly_maxima(source, months, ys, xs))
        store["sx3_month"][:, a:a1, b:b1] = monthly
        store["sx3_year"][:, a:a1, b:b1] = np.fmax.reduce(monthly.reshape(len(years), 12, *monthly.shape[1:]), axis=1)

    with ThreadPoolExecutor(workers) as pool:
        for done, _ in enumerate(pool.map(work, blocks), 1):
            if done % max(1, len(blocks) // 20) == 0 or done == len(blocks):
                print(f"  {done}/{len(blocks)} blocks, {time.time() - start:.0f} s", flush=True)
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
    args = parser.parse_args()
    if args.block % CHUNK:
        parser.error(f"--block must be a multiple of {CHUNK}")
    prepare(args.out, args.repository, args.snapshot, args.years, args.window, args.ramp, args.orography,
            args.workers, args.block)


if __name__ == "__main__":
    main()
